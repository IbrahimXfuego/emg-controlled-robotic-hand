"""Recording readers and exact W packet scheduling. Metadata never enters inference."""
import csv
from dataclasses import dataclass
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
LABELS = ('close','open','point','rest','thumbs_up')


def discover():
    old = ROOT/'one-channel-baseline/data/collections/one-channel-01-v_sign'
    return {'older':[old/f'block-{b:02d}.csv' for b in (4,6)],
            'recent':[ROOT/'research_ninapro/data/evaluation/gpio6/evaluation_20261225_204000.csv']}


@dataclass
class Window:
    end: int
    offset: float
    shift: int
    raw: np.ndarray


class Recording:
    def __init__(self,path):
        self.path=Path(path)
        raw,stamp,ids,phases,cues=[],[],[],[],[]
        with self.path.open(encoding='utf-8-sig',newline='') as f:
            prev=None
            for r in csv.DictReader(f):
                i=int(r.get('sample') or r['sample_index'])
                if prev is not None and i!=prev+1:
                    raise ValueError(f'ADC discontinuity at {i}')
                prev=i
                raw.append(int(r.get('adc') or r['ch1_adc']))
                stamp.append(int(r['timestamp_us']))
                ids.append(int(r.get('trial') or r['trial_id']))
                phases.append(r['phase'])
                cues.append(r.get('cue') or r['gesture'])
        if len(raw)<1610 or min(raw)<0 or max(raw)>4095 or min(np.diff(stamp))<=0:
            raise ValueError('Invalid ADC or sample clock')
        self.raw=np.asarray(raw,dtype='<u2')
        self.stamp=np.array(stamp)
        self.ids=np.array(ids)
        self.phase=np.asarray(phases)
        self.cue=np.asarray(cues)
        self.trials={}
        boundaries=np.r_[0,np.flatnonzero(np.diff(self.ids))+1,len(raw)]
        for a,b in zip(boundaries,boundaries[1:]):
            trial=ids[a]
            h=np.flatnonzero(self.phase[a:b]=='hold')+a
            prep=np.flatnonzero(self.phase[a:b]=='prepare')+a
            if (trial in self.trials or len(h)<1120 or len(prep)<500 or
                h[-1]-h[0]+1!=len(h) or prep[-1]>=h[0] or len(set(self.cue[h]))!=1):
                raise ValueError(f'Invalid phases at trial {trial}')
            self.trials[trial]=(h[0],h[-1],prep[0],self.cue[h[0]])

    def windows(self,mode):
        if mode=='centered':
            for start,end,p,_ in self.trials.values():
                size=end-start+1
                left=start+size//2-555
                shift=start+(((size+4)//5)//2-100)*5-50-left
                yield Window(left+1109,float(np.median(self.raw[p:p+500])),shift,self.raw[left:left+1110])
        else:
            offset=float(np.median(self.raw[:500]))
            for end in range(1609,len(self.raw),50):
                yield Window(end,offset,5,self.raw[end-1109:end+1])
