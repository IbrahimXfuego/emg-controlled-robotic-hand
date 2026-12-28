"""Validate and summarize completed USB sessions without publishing trial identifiers."""
import argparse
from pathlib import Path
import json
import numpy as np
from outputs import save
from replay import BASE
from study import read
from replay import LABELS


def stats(name,path):
    meta=json.loads((path/'status.json').read_text())
    if not (meta['complete'] and meta['backend']=='hil' and meta['port'] and meta['sketch_bytes']):
        raise ValueError('Require completed HIL run')
    rows=read(path/'updates.csv')
    if not rows or any(r['reference'] not in LABELS for r in rows):
        raise ValueError('Require --verify')
    for r in rows:
        if sum(int(r[k+'_us']) for k in ('filter','features','forest','head','spectral'))!=int(r['compute_us']):
            raise ValueError('Stage time mismatch')
    trials=read(path/'trials.csv')
    for period in ['older','recent','all']:
        u=[r for r in rows if period=='all' or r['period']==period]
        t=[r for r in trials if period=='all' or r['period']==period]
        if not u:
            continue
        if meta['fast'] and period!='all':
            assert all(sum(r['cue']==c for r in t)==10 for c in LABELS)
            assert len(u)==(60 if name=='centered' else {'older':5341,'recent':5407}[period])
        record=dict(run=name,period=period,packets=len(u),agree=sum(r['raw']==r['reference'] for r in u),
                    trials=len(t),raw=sum(r['raw']==r['cue'] for r in t),
                    confirmed=sum(r['command']==r['cue'] for r in t),
                    executed=sum(int(r['executed']) for r in t),
                    missed='' if meta['fast'] else sum(int(r['deadline_miss']) for r in u),
                    failed=meta['failed_transactions'] if period=='all' else '')
        for key in ['compute_us','rtt_ms','transport_ms']:
            values=np.array([float(r[key]) for r in u])/(1000 if key.endswith('_us') else 1)
            for pct in [50,95,100]:
                record[key.split('_')[0]+f'_p{pct}_ms']=round(float(np.percentile(values,pct)),3)
        yield record


def main():
    parser=argparse.ArgumentParser()
    for arg in ['centered','rolling','video','display','headless','asynchronous']:
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    result=BASE/'results'
    records=[]
    for name,path in vars(args).items():
        records.extend(stats(name,path))
        if name=='rolling':
            import shutil
            for ext in ['png','csv']:
                shutil.copyfile(path/('confusion.'+ext),result/('hardware_confusion.'+ext))
            shutil.copyfile(path/'summary.csv',result/'hardware_rolling.csv')
    save(result/'hardware.csv',records)
    plot(records,result)
    print((result/'hardware.csv').read_text())


def plot(records,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    full=next(r for r in records if r['period']=='all' and r['run']=='rolling')
    x=np.arange(3)
    for i,(key,color) in enumerate([('p50','#145979'),('p95','#c65a27')]):
        bars=axes[0].bar(x+.36*(i-.5),[full[k+'_'+key+'_ms'] for k in ['compute','transport','rtt']],
                         width=.36,color=color,label=key.upper())
        axes[0].bar_label(bars,fmt='%.1f',padding=2)
    axes[0].set_xticks(x,['Inference','USB + host','Round trip'])
    axes[0].set_ylabel('Milliseconds')
    axes[0].legend(frameon=False,loc='upper left')
    axes[0].set_title('Rolling replay / all packets')
    paced=[r for r in records if r['period']=='all' and r['run'] in ('headless','display','video','asynchronous')]
    bars=axes[1].bar(range(4),[r['missed'] for r in paced],color=['#c65a27','#145979','#417c71','#4a689a'])
    axes[1].bar_label(bars,labels=[f"{r['missed']}/{r['packets']}" for r in paced],padding=2)
    axes[1].set_xticks(range(4),['GUI + video','GUI only','Headless','Async GUI'],fontsize=9)
    axes[1].set_title('Paced replay / late updates')
    axes[1].set_ylabel('Updates over 100 ms')
    for ax in axes:
        ax.set_ylim(0,ax.get_ylim()[1]*1.18)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('ESP32-S3   /   Hardware-in-the-loop timing',weight='bold')
    fig.savefig(result/'hardware_timing.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    main()
