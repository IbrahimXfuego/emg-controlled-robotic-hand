"""Publish aggregate metrics only. Run on the three complete private study runs."""
import argparse
import csv
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw
from dashboard import font
from hand import Hand
from outputs import save
from control import POSES
from replay import ROOT,BASE,LABELS


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def gallery(folder,commands):
    hand=Hand()
    try:
        images=[]
        for cmd in commands:
            for j in range(8):
                hand.advance(POSES[cmd],.1)
                img=Image.fromarray(hand.render(400,336))
                draw=ImageDraw.Draw(img)
                draw.rectangle((0,0,400,38),fill='#112437')
                draw.text((12,8),'SIMULATED   /   '+cmd.replace('_',' ').upper(),font=font(16))
                images.append(img)
        images[0].save(folder/'poses.gif',save_all=True,append_images=images[1:],duration=100,loop=0)
    finally:
        hand.close()


def run(center,instant,stable):
    out=BASE/'results'
    out.mkdir(exist_ok=True)
    metrics=[]
    frozen,=(ROOT/'research_ninapro/results/prospective/live').glob('*/drift/targeted_20261225_211530/screen/frozen_600ms')
    logs=read(frozen/'replay.csv')
    probes=read(stable/'retention.csv')
    assert len(probes)==10
    save(out/'retention.csv',probes)
    for directory,name in [(center,'centered'),(instant,'instant'),(stable,'confirmed')]:
        status=json.loads((directory/'status.json').read_text())
        assert status['complete'] and status['backend']=='software' and status['fast']
        assert status['confirm']==(3 if name=='confirmed' else 1)
        assert status['mode']==dict(centered='centered',instant='continuous',confirmed='rolling')[name]
        rows=read(directory/'updates.csv')
        trials=read(directory/'trials.csv')
        assert len(trials)==100
        if name=='instant':
            control=[(r['file'],r['sample'],r['raw']) for r in rows]
        if name=='confirmed':
            assert control==[(r['file'],r['sample'],r['raw']) for r in rows]
            gallery(out,list(dict.fromkeys(r['command'] for r in trials if r['period']=='recent')))
        for row in read(directory/'summary.csv'):
            period=row['period']
            s=[t for t in trials if t['period']==period]
            assert all(sum(t['cue']==c for t in s)==10 for c in LABELS)
            old=period=='older'
            archive=('archive' if old else 'recent')+('_centered' if name=='centered' else '_rolling')
            ref={(t['file'],t['trial']):t for t in read(frozen/(archive+'.csv'))}
            matches=sum(t['raw']==ref[t['file'],t['trial']].get('pred',ref[t['file'],t['trial']].get('final')) for t in s)
            hist=''
            if not old and name=='centered':
                historical={t['trial']:t['esp'] for t in logs}
                hist=sum(t['raw']==historical[t['trial']] for t in s)
            wrong=sum(1 for u in rows if u['period']==period and u['phase']=='hold'
                      and u['cue'] in LABELS and u['command']!=u['cue'] and u['motion_ms'])
            paired=[float(t['command_ms'])-float(t['raw_ms']) for t in s if t['command_ms'] and t['raw_ms']]
            close=[t for t in s if t['cue']=='close']
            keep={(p['command'],p['object']):int(p['retained']) for p in probes}
            rec=dict(policy=name,period=period,updates=row['updates'],end_correct=row['command_hits'],
                     executed=row['executed'],hold_pct=row['command_hold_pct'],wrong_changes=row['wrong_cmd'],
                     wrong_motion=wrong,first_ms=row['command_first_ms'],ever=row['command_ever'],
                     paired_delay_ms=np.median(paired),paired_n=len(paired),motion_ms=row['motion_ms'],
                     reference_matches=matches,archived_esp_matches=hist,
                     **{k+'_close_retained':sum(keep[t['command'],k] for t in close) for k in ['box','ball']})
            metrics.append(rec)
            print(rec)
        for ext in ['csv','png']:
            shutil.copyfile(directory/('confusion.'+ext),out/(name+'_confusion.'+ext))
    save(out/'metrics.csv',metrics)
    fig,axes=plt.subplots(1,3,figsize=(11,3.6),layout='constrained')
    for ax,key,title in zip(axes,['wrong_motion','first_ms','executed'],
                           ['Wrong motion events','First matching command (ms)','Pose reached and correct / 50']):
        for i,(label,color) in enumerate([('Instant','#15536e'),('Confirmed','#d47736')]):
            vals=[float(r[key]) for r in metrics if r['policy']==label.lower()]
            bars=ax.bar(np.arange(2)+i*.35-.175,vals,.32,label=label,color=color)
            ax.bar_label(bars,fmt='%g',padding=2)
        ax.set_xticks(range(2),['Older','Recent'])
        ax.set_title(title,fontsize=11)
        ax.set_ylim(0,ax.get_ylim()[1]*1.18)
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(loc='upper left',fontsize=8)
    fig.suptitle('Recorded sEMG   /   software replay and PyBullet',weight='bold')
    fig.savefig(out/'control.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('center','instant','stable'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    run(**vars(args))
