"""Live hardware replay and explicitly separated software verification."""
import argparse
from outputs import save
from activity import schedule
import json
import time
import sys
from pathlib import Path
from datetime import datetime
import numpy as np

from replay import BASE, LABELS, Recording, discover
from reference import Frozen, ARCHIVE
from device import Device
from control import Controller, Hybrid, POSES, LIMITS
from hand import Hand, DT
from dashboard import Dashboard, AsyncDisplay


def trial_metrics(rows):
    """Last available hold decision; first correct command since cue onset."""
    groups={}
    for row in rows:
        if row['phase']=='hold' and row['cue'] in LABELS:
            groups.setdefault((row['period'],row['file'],row['trial']),[]).append(row)
    for seq in groups.values():
        end=seq[-1]
        if not end.get('finished_hold',True):
            continue
        out={k:end[k] for k in ('period','file','trial','cue','raw','command')}
        for key in ('raw','command'):
            first=next((s for s in seq if s[key]==s['cue']),None)
            out[key+'_ms']=first['cue_ms'] if first else None
        out['executed']=int(end['command']==end['cue'] and end['reached'])
        out['wrong_changes']=sum(s['changed'] and s['command']!=s['cue'] for s in seq)
        out['wrong_raw_changes']=sum(s['raw_changed'] and s['raw']!=s['cue'] for s in seq)
        yield out


def simulate(args,r,period,hand,board,model,dash,rows,status=None):
    windows=list(r.windows(args.mode))
    if args.seconds:
        windows=[w for w in windows if w.end<args.seconds*500]
    if not windows:
        raise ValueError('Recording too short')
    # Run the optional reference outside the timed loop. HIL never consumes these labels for actuation.
    hybrid=args.mode=='hybrid'
    triggered=args.mode=='triggered' or hybrid
    states=list(schedule(r.raw, args.wait_ticks))[:len(windows)] if triggered else ['infer']*len(windows)
    if hybrid:
        states=['infer' if s=='held' else s for s in states]
    pending=[w for w,state in zip(windows,states,strict=True) if state=='infer']
    verify=not board or args.verify
    predictions=iter(list(model.stream(pending))) if verify else None
    latched='rest'
    ctl=Controller(1 if args.mode in ('centered','triggered') else args.confirm,args.timeout)
    if hybrid:
        ctl=Hybrid(args.confirm,args.timeout)
    hand.reset()
    if args.object:
        hand.load(args.object)
    prev_raw=prev_cmd='open'
    hits=total=0
    start=time.perf_counter()
    link='ESP32-S3  /  '+board.port if board else 'SOFTWARE REPLAY  /  USB OFF'
    previous=-1
    try:
        for i,w in enumerate(windows):
            due=(w.end+1)/500
            dash.poll(hand)
            if not args.fast:
                while (remaining:=start+due-time.perf_counter())>0:
                    dash.poll(hand)
                    time.sleep(min(remaining,.015))
            state=states[i]
            expected=next(predictions) if verify and state=='infer' else ''
            if state!='infer':
                if state!='held':
                    latched='rest'
                raw,stats=latched,{}
            elif board:
                for attempt in range(3):
                    try:
                        raw,stats=board.predict(w)
                        break
                    except IOError as exc:
                        if not (args.fast and args.headless and args.recover and attempt<2):
                            raise
                        status['failed_transactions']+=1
                        print('Safe open and restart frame',i,str(exc),flush=True)
                        ctl.safe()
                        hand.advance(POSES['open'],1)
                        prev_cmd=prev_raw='open'
                        board.reconnect()
            else:
                raw,stats=expected,{}
            received=time.perf_counter()
            delay=stats.get('rtt_ms',0)/1000 if args.fast else max(0.,received-start-due)
            now=due+delay
            if args.mode=='centered':
                # Independent actuation probe, not continuous temporal voting.
                hand.reset()
                if args.object:
                    hand.load(args.object)
                    hand.advance(POSES['open'],.25)
                ctl.safe()
                prev_cmd=prev_raw='open'
            elif previous>=0 and now-previous>=args.timeout:
                ctl.safe()
                hand.advance(POSES['open'],.6)
                if triggered and state!='infer':
                    raw='open'
            latched=raw
            previous=now
            command=ctl.update(raw,now,state=="infer") if hybrid else ctl.receive(raw,now)
            target=np.repeat(POSES[command],3)
            before=hand.state()
            change=command!=prev_cmd
            motion=None
            span=.8 if args.mode=='centered' else .1
            if change:
                for step in range(round(span/DT)):
                    q=hand.advance(POSES[command],DT)
                    if np.max(abs(q-before))>=.02:
                        motion=(step+1)*DT*1000
                        hand.advance(POSES[command],span-motion/1000)
                        break
            else:
                hand.advance(POSES[command],span)
            # All metadata used below this point is for scoring and display only.
            trial=int(r.ids[w.end])
            onset,hold_end,_,cue=r.trials[trial]
            phase=r.phase[w.end]
            row=dict(period=period,file=r.path.stem,trial=trial,mode=args.mode,phase=phase,
                     time_s=due,timestamp_us=int(r.stamp[w.end]),sample=w.end,cue=cue,
                     raw=raw,command=command,changed=change,raw_changed=raw!=prev_raw,
                     finished_hold=args.mode=='centered' or w.end+50>hold_end,
                     cue_ms=round((now-onset/500)*1000,3),motion_ms=motion,
                     reached=bool(np.max(abs(hand.state()/LIMITS-target))<.10),
                     reference=expected,locked=getattr(ctl,"locked",False),gate=state,**stats)
            prev_cmd,prev_raw=command,raw
            rows.append(row)
            if phase=='hold' and cue in LABELS:
                total+=1
                hits+=int(raw==cue)
            if dash.gui or dash.writer:
                dash.show(hand,r,w,row,f'{hits/total:.1%}' if total else '—',link)
            work=time.perf_counter()-received
            row['deadline_miss']=int(delay+work>.1) if not args.fast and args.mode!='centered' else None
        return ctl
    finally:
        ctl.stop()
        hand.advance(POSES['open'],1.0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend',choices=['hil','software'],default='hil')
    p.add_argument('--session',choices=['recent','older','both'],default='both')
    p.add_argument('--csv',type=Path,help='one local recording instead of the default files')
    p.add_argument('--model',type=Path,default=ARCHIVE)
    p.add_argument('--mode',choices=['centered','rolling','continuous','triggered','hybrid'],default='rolling')
    p.add_argument('--wait-ticks',type=int,help='Trigger delay in 100 ms steps')
    p.add_argument('--confirm',type=int,default=3)
    p.add_argument('--timeout',type=float,default=.45)
    p.add_argument('--speed',type=float,default=4.,help='joint target rate, radians/s')
    p.add_argument('--object',choices=['box','ball','cube','cylinder'])
    p.add_argument('--port',default='auto')
    p.add_argument('--fast',action='store_true')
    p.add_argument('--verify',action='store_true')
    p.add_argument('--recover',action='store_true',help='Only fast headless runs: reopen USB and repeat a failed full packet up to twice')
    p.add_argument('--video',action='store_true')
    p.add_argument('--headless',action='store_true')
    p.add_argument('--async-display',action='store_true',help='Render in a separate process with a bounded queue')
    p.add_argument('--seconds',type=float)
    args=p.parse_args()
    if args.wait_ticks is None:
        args.wait_ticks=14 if args.mode=='hybrid' else 19
    if args.async_display and (args.video or args.headless):
        p.error('--async-display is for the live GUI without video')
    if args.confirm<1 or args.speed<=0 or args.timeout<=0:
        p.error('Use positive speed, confirmation count and timeout')
    model=Frozen(args.model)
    out=BASE/'runs'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True)
    rows=[]
    status=dict(backend=args.backend,mode=args.mode,confirm=1 if args.mode in ('centered','triggered') else args.confirm,
                wait_ticks=args.wait_ticks,fast=args.fast,port=None,failed_transactions=None,complete=False,loaded_object=args.object,
                speed=args.speed,timeout=args.timeout,files=[])
    print(out,flush=True)
    hand=board=dash=None
    try:
        if args.backend=='hil':
            board=Device(args.port,args.timeout)
            status.update(port=board.port,sketch_bytes=board.sketch,failed_transactions=0)
        hand=Hand(args.speed)
        dash=AsyncDisplay(args.object) if args.async_display else Dashboard(not args.headless,out/'local-demo.mp4' if args.video else None,args.fast)
        status.update(async_display=args.async_display,video=args.video,headless=args.headless)
        for period,paths in ({'custom':[args.csv]} if args.csv else discover()).items():
            if not args.csv and args.session not in ('both',period):
                continue
            for file in paths:
                r=Recording(file)
                status['files'].append(dict(name=file.stem,samples=len(r.raw),trials=len(r.trials),
                    measured_hz=round((len(r.raw)-1)*1e6/float(r.stamp[-1]-r.stamp[0]),3)))
                print(period,file.name,len(r.raw),'samples',len(r.trials),'trials',flush=True)
                simulate(args,r,period,hand,board,model,dash,rows,status)
        status['complete']=True
    except (KeyboardInterrupt,Exception) as e:
        status['error']=type(e).__name__+': '+str(e)
        if board and isinstance(e,IOError):
            status['failed_transactions']+=1
        print('STOP',status['error'],file=sys.stderr)
    finally:
        if board:
            board.close()
        if hand:
            hand.close()
        if dash:
            status['skipped_display_frames']=getattr(dash,'skipped',0)
            dash.close()
        save(out/'updates.csv',rows)
        trials=list(trial_metrics(rows))
        save(out/'trials.csv',trials)
        (out/'status.json').write_text(json.dumps(status,indent=2))
        if rows:
            from evaluate import summarize,probe
            summarize(rows,trials,out,status)
            if status['complete'] and trials:
                save(out/'retention.csv',list(probe([t['command'] for t in trials],args.speed)))
    if not status['complete']:
        sys.exit(1)


if __name__=='__main__':
    main()
