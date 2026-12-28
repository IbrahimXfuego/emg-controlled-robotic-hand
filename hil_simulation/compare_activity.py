"""Compare archived physical runs, exporting aggregates only."""
import csv
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from outputs import save
from replay import LABELS


def read(file):
    with file.open(newline='') as f:
        return list(csv.DictReader(f))


def compare(paths):
    records=[]
    subset=[]
    for path in paths:
        status=json.loads((path/'status.json').read_text())
        assert status['complete'] and status['backend']=='hil'
        trials=read(path/'trials.csv')
        keys={(t['period'],t['file'],t['trial'],t['cue']) for t in trials}
        if not records:
            base=keys
        assert base==keys and len(keys)==len(trials)==100
        name={'centered':'Centered','rolling':'Continuous','triggered':'Trigger','hybrid':'Hybrid'}.get(status['mode'])
        if name=='Trigger':
            name+=f" {status['wait_ticks']/10:.1f} s"
        for row in read(path/'summary.csv'):
            group=[t for t in trials if t['period']==row['period']]
            calls=int(row.get('inferences',row['updates']))
            assert len(group)==50 and calls==int(row['agreement'])
            four=[t for t in group if t['cue']!='thumbs_up']
            assert len(four)==40
            subset.append(dict(method=name,period=row['period'],n=len(four),
                raw=sum(t['raw']==t['cue'] for t in four),
                correct=sum(t['command']==t['cue'] for t in four),
                executed=sum(int(t['executed']) for t in four),
                wrong_changes=sum(int(t['wrong_changes']) for t in four),
                false_thumbs=sum(t['command']=='thumbs_up' for t in four),
                **{k:sum(t['command']==k==t['cue'] for t in four) for k in LABELS if k!='thumbs_up'}))
            records.append(dict(method=name,period=row['period'],packets=calls,
                correct=int(row['command_hits']),executed=int(row['executed']),
                wrong_changes=int(row['wrong_cmd']),first_ms=float(row['command_first_ms']),
                **{k:sum(t['command']==k==t['cue'] for t in group) for k in LABELS}))
    save(Path('results/four.csv'),subset)
    save(Path('results/activity.csv'),records)
    fig,axes=plt.subplots(2,2,figsize=(11,6.6),layout='constrained')
    for ax,key,title in zip(axes.flat,['correct','executed','wrong_changes','first_ms'],
            ['Correct final commands / 50','Simulated poses reached / 50',
             'Wrong command changes during holds','Median first matching command (ms)']):
        for i,period in enumerate(['older','recent']):
            group=[r for r in records if r['period']==period]
            bars=ax.barh([j+.36*i for j in range(len(group))],[r[key] for r in group],
                         .34,color=['#355184','#008678'][i],label=period.title())
            ax.bar_label(bars,fmt='%.0f',padding=4)
        ax.set_yticks([j+.18 for j in range(len(group))],[r['method'] for r in group])
        ax.invert_yaxis()
        ax.margins(x=.22)
        ax.set_title(title,loc='left')
        ax.spines[['top','right','left']].set_visible(False)
    fig.legend(*axes[1,0].get_legend_handles_labels(),loc='lower center',ncol=2,bbox_to_anchor=(.5,-.06))
    fig.suptitle('ESP32-S3 replay   /   Centered uses known timing and independent pose probes',fontsize=14)
    fig.savefig('results/activity.png',dpi=140,bbox_inches='tight')


if __name__=='__main__':
    compare(list(map(Path,sys.argv[1:])))
