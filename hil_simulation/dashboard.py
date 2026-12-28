"""Local-only display. Waveform frames never go into tracked results."""
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache

@lru_cache(None)
def font(size):
    from matplotlib.font_manager import findfont
    return ImageFont.truetype(findfont('DejaVu Sans'),size)


def explain(row):
    """Describe the logged state without feeding prompts back into control."""
    phase=row['phase']
    if phase=='prepare':
        return 'Next gesture','Preparing for the next hold. Predictions continue but are unscored.'
    if phase=='relax':
        return 'Previous gesture','Relaxation is unscored. The hand still follows confirmed predictions.'
    if row['cue']=='wrist_extension':
        return 'Outside model','Wrist extension is outside the five trained gestures. Unscored.'
    if row['raw']!=row['cue']:
        return 'Hold target','Prediction differs from target. '+('Command still matches target.' if row['command']==row['cue'] else 'Command also differs from target.')
    if row['command']!=row['raw']:
        return 'Hold target','Correct prediction. Waiting for confirmation before changing command.'
    reached=row['reached'] in (True,'True')
    return 'Hold target','Prediction and command match. '+('Pose reached.' if reached else 'Hand moving toward target.')


class Dashboard:
    def __init__(self,gui,video,fast):
        self.gui=gui
        self.fast=fast
        self.frames=0
        self.writer=None
        self.keys=[]
        if gui or video:
            for size in (14,15,16,17,20,22):
                font(size)
        if video:
            import imageio_ffmpeg
            self.writer=imageio_ffmpeg.write_frames(str(video),(960,544),fps=10,codec='libx264',quality=7)
            self.writer.send(None)
        if gui:
            import tkinter as tk
            self.root=tk.Tk()
            self.root.title('sEMG  /  Replay lab')
            self.panel=tk.Label(self.root)
            self.panel.pack()
            self.root.bind('<Key>',lambda e:self.keys.append(e.keysym))
            self.root.protocol('WM_DELETE_WINDOW',lambda:self.keys.append('Escape'))
            self.root.update()

    def poll(self,hand):
        if not self.gui:
            return
        self.root.update()
        for k in self.keys:
            if k in ['Escape','space']:
                raise KeyboardInterrupt
            if k in ['Right','Left']:
                hand.camera[0]+=10 if k=='Right' else -10
            if k in ['Up','Down']:
                hand.camera[1]=np.clip(hand.camera[1]+(5 if k=='Up' else -5),-89,-5)
            if k in ['minus','plus','equal']:
                hand.camera[2]=np.clip(hand.camera[2]+(.03 if k=='minus' else -.03),.24,.75)
        self.keys.clear()

    def show(self,hand,r,w,row,accuracy,connection):
        img=Image.new('RGB',(960,544),'#0e1a2a')
        # Keep the control clock independent of display refresh on small CPUs.
        if not self.fast and not self.writer and row['mode']!='centered':
            self.frames+=1
            if self.frames%2==0:
                return
        render=hand.render(480,420) if self.fast else hand.render(240,210)
        img.paste(Image.fromarray(render).resize((480,420),Image.Resampling.BILINEAR),(18,66))
        draw=ImageDraw.Draw(img)
        def put(x,y,txt,size=16,color='#f5f8fa'):
            draw.text((x,y),str(txt),font=font(size),fill=color)
        put(20,16,'sEMG    /    FIVE-COMMAND REPLAY',22)
        put(532,20,connection,17,'#57d6ca')
        put(523,71,f"{row['period'].upper()}   {r.path.stem}   {row['time_s']:.1f} s",15)
        put(523,100,f"Trial {row['trial']} / {len(r.trials)}    {row['phase'].upper()}    {row['mode']}",15)
        label,note=explain(row)
        source={'idle':'Idle default','settling':'Settling','held':'Last prediction','infer':'Prediction'}[row.get('gate','infer')]
        for i,key in enumerate(['cue','raw','command']):
            y=143+42*i
            put(523,y,[label,source,'Command'][i],17,'#acbed6')
            put(719,y,row[key].replace('_',' ').upper(),20,'#ffb64f' if i==2 else '#69ded0')
        put(523,275,'Hold updates correct     '+accuracy)
        put(523,305,'ESP compute    '+(f"{row['compute_us']/1000:.2f} ms" if 'compute_us' in row else 'n/a'))
        put(523,332,'Serial round trip    '+(f"{row['rtt_ms']:.2f} ms" if 'rtt_ms' in row else 'n/a'))
        a=r.raw[w.end-999:w.end+1].astype(float)
        peak=max(100,a.max())
        put(523,371,f'ADC counts   /   last 2 s   /   scale 0 to {int(peak)}',14,'#acbed6')
        draw.rectangle((524,400,938,485),fill='#142940')
        draw.line(list(zip(np.linspace(524,938,len(a)),483-80*a/peak)),fill='#59ddbe',width=2)
        if row.get('locked'):
            note='Command locked until relaxation. New predictions are monitored.'
        if row.get('gate','infer')!='infer':
            note=source+'   /   No new inference. '
            if row['phase']=='hold' and row['cue']!='wrist_extension':
                note+='Command matches target.' if row['command']==row['cue'] else 'Command differs from target.'
            else:
                note+='Unscored.'
        put(20,494,note,16)
        put(20,519,'PyBullet   /   running       Arrows rotate     +/- zoom     Esc or Space stops',14,'#acbed6')
        if self.writer:
            self.writer.send(img.tobytes())
        if self.gui:
            from PIL import ImageTk
            self.photo=ImageTk.PhotoImage(img)
            self.panel.configure(image=self.photo)
            self.poll(hand)

    def close(self):
        if self.writer:
            self.writer.close()
        if self.gui:
            self.root.destroy()


def _display_loop(queue,stop,ready,kind):
    """Render snapshots in a separate process. Never advance the control simulation."""
    from types import SimpleNamespace
    from queue import Empty
    from hand import Hand,p
    hand=Hand()
    if kind:
        hand.load(kind)
    ui=Dashboard(True,None,True)
    try:
        ready.set()
        while not stop.is_set():
            ui.poll(hand)
            try:
                angle,obj,signal,name,count,row,accuracy,connection=queue.get(timeout=.02)
            except Empty:
                continue
            for joint,value in enumerate(angle):
                p.resetJointState(hand.hand,joint,value,physicsClientId=hand.id)
            if obj is not None:
                p.resetBasePositionAndOrientation(hand.obj,*obj,physicsClientId=hand.id)
            snap=SimpleNamespace(raw=signal,path=SimpleNamespace(stem=name),trials=range(count))
            ui.show(hand,snap,SimpleNamespace(end=len(signal)-1),row,accuracy,connection)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        ui.close()
        hand.close()


class AsyncDisplay:
    """Bounded display queue. Only visual refreshes may be dropped."""
    gui=True
    writer=None

    def __init__(self,kind):
        from multiprocessing import get_context
        ctx=get_context('spawn')
        self.queue=ctx.Queue(maxsize=1)
        self.queue.cancel_join_thread()
        self.stop=ctx.Event()
        ready=ctx.Event()
        self.process=ctx.Process(target=_display_loop,args=(self.queue,self.stop,ready,kind),daemon=True)
        self.process.start()
        if not ready.wait(30):
            self.close()
            raise RuntimeError('Display process did not start')
        self.skipped=0

    def poll(self,hand):
        if self.stop.is_set() or not self.process.is_alive():
            raise KeyboardInterrupt

    def show(self,hand,r,w,row,accuracy,connection):
        from queue import Full
        from hand import p
        obj=None if hand.obj is None else p.getBasePositionAndOrientation(hand.obj,physicsClientId=hand.id)
        try:
            self.queue.put_nowait((hand.state(),obj,r.raw[w.end-999:w.end+1].copy(),r.path.stem,
                                   len(r.trials),row.copy(),accuracy,connection))
        except Full:
            self.skipped+=1

    def close(self):
        self.stop.set()
        self.process.join(3)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()
        self.queue.close()
