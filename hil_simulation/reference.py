"""Read-only reconstruction from published float constants. No pickle, fit or cue input."""
import hashlib
import re
import zipfile
import numpy as np
from replay import ROOT,LABELS

ARCHIVE=ROOT/'esp32-vote600-inference-v1.zip'
HASHES={'bin':'e56b255f779e0dc10c5cf86d6586ca9e8cd06ff2757b99ac37c0516b689573b9',
        'hpp':'2386439568f16560c26a7db1b4724784d71d6eba31c89afbece0b901829c3401'}


def softmax(x):
    y=np.exp(x-x.max(-1,keepdims=True))
    return y/y.sum(-1,keepdims=True)


class Frozen:
    def __init__(self,archive=ARCHIVE):
        with zipfile.ZipFile(archive) as z:
            files={k:z.read('model_exports/vote600.'+k) for k in HASHES}
        for k,d in files.items():
            if hashlib.sha256(d).hexdigest()!=HASHES[k]:
                raise ValueError('Unexpected v1.0.0 '+k)
        text=files['hpp'].decode()
        if tuple(re.findall(r'"(\w+)"',text))!=LABELS:
            raise ValueError('Class mapping changed')
        for key,shape,values in re.findall(r'(?:float|uint32_t) (\w+)([\[\]0-9]+) = (.*?);',text):
            a=np.fromstring(re.sub('[{}f]','',values),sep=',',dtype=np.int32 if key=='roots' else np.float32)
            setattr(self,key,a.reshape(tuple(map(int,re.findall(r'\d+',shape)))))
        nodes=np.frombuffer(files['bin'],dtype=[('t','<f4'),('r','<u2'),('f','u1'),('l','u1')])
        self.threshold,self.right,self.feature,self.leaf=[nodes[k] for k in 'trfl']
        if len(self.roots)!=120:
            raise ValueError('Unexpected forest')

    def predict(self,batch):
        # Bounded batch size keeps the 8 GB target well below memory limits.
        raw=np.stack([w.raw for w in batch]).astype(np.float32)
        raw-=np.array([w.offset for w in batch],np.float32)[:,None]
        x=np.maximum(raw[:,55:1055],0)
        band=np.log1p((abs(np.fft.rfft(x)[:,1:])**2).reshape(len(x),10,50).mean(2))
        spectral=softmax((band-self.bandMu)/self.bandSigma@self.lda.T+self.ldaBias)
        sig=np.stack([np.convolve(r,self.fir,'valid')[w.shift:w.shift+1000:5]
                      for r,w in zip(raw,batch)])
        v=np.lib.stride_tricks.sliding_window_view(sig,60,axis=1)[:,::10].reshape(-1,60)
        f=np.stack([v.mean(1),np.sqrt((v*v).mean(1)),v.std(1),np.percentile(v,90,axis=1),
                    v.max(1),abs(np.diff(v)).mean(1)*100,(v.sum(1)-2*v[:,:30].sum(1))/9],1)
        f=(f.astype(np.float32)-self.mu)/self.sigma
        neural=softmax(np.maximum(f@self.first+self.bias,0)@self.head.T+self.headBias)
        ids=np.tile(self.roots,(len(f),1))
        while True:
            row,col=np.nonzero(self.feature[ids]!=255)
            if not len(row):
                break
            n=ids[row,col]
            ids[row,col]+=np.where(f[row,self.feature[n]]<=self.threshold[n],1,self.right[n])
        votes=self.leaf[ids].reshape(len(batch),-1)
        forest=np.stack([(votes==i).mean(1) for i in range(5)],1)
        score=forest+spectral+neural.reshape(-1,15,5).mean(1)
        return [LABELS[i] for i in score.argmax(1)]

    def stream(self,windows):
        for start in range(0,len(windows),32):
            yield from self.predict(windows[start:start+32])
