"""Stress-test logged controller outputs in independent PyBullet fixtures."""
import argparse
from collections import Counter
from pathlib import Path
import json
from compare_activity import read
from outputs import save
from control import POSES
from hand import Hand

KINDS=('cylinder','cube','ball')


def cycle(hand,kind,x,grab,release,frame=None):
    hand.reset()
    hand.load(kind,x)
    lost=False
    for tick in range(140):
        stage='Settle' if tick<5 else 'Grasp' if tick<20 else 'Hold' if tick<120 else 'Release'
        command='open' if tick<5 else grab if tick<120 else release
        hand.advance(POSES[command],.05,pull=20<=tick<130)
        contacts,distance=hand.retention()
        secure=contacts>=2 and distance<=.035
        if tick==19:
            acquired=secure
        if 20<=tick<120 and distance>.035:
            lost=True
        if tick==119:
            held=acquired and not lost and secure
        if tick==129:
            released=held and contacts==0 and distance>.06
        if frame:
            frame(hand,kind,tick,stage,command,contacts,distance)
    return dict(acquired=int(acquired),lost=int(acquired and lost),held=int(held),
                released=int(released),correct_cycle=int(released and grab=='close' and release=='open'))


def pairs(trials):
    # Labels select the evaluation tasks only. Both actuator inputs come from the log.
    for file in dict.fromkeys(t['file'] for t in trials):
        def commands(cue):
            return [t['command'] for t in trials if t['file']==file and t['cue']==cue]
        period=next(t['period'] for t in trials if t['file']==file)
        for i,(grab,release) in enumerate(zip(commands('close'),commands('open'),strict=True)):
            yield period,i,grab,release


def run(folder):
    status=json.loads((folder/'status.json').read_text())
    if not status['complete'] or status['backend']!='hil':
        raise ValueError('Require completed hardware log')
    tasks=list(pairs(read(folder/'trials.csv')))
    assert len(tasks)==20
    rows=[]
    hand=Hand()
    try:
        for kind in KINDS:
            for period in ('older','recent'):
                counts=Counter()
                for group,i,grab,release in tasks:
                    if group!=period:
                        continue
                    x=(i%5-2)*.003
                    counts.update(cycle(hand,kind,x,grab,release))
                    counts['cycles']+=1
                assert counts['cycles']==10
                rows.append(dict(object=kind,period=period,**counts))
                print(rows[-1],flush=True)
        save(Path('results/grasp.csv'),rows)
    finally:
        hand.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    run(parser.parse_args().folder)
