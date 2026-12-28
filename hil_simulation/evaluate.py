"""Trial endpoints, continuous behavior, aggregate plots and isolated retention probes."""
import numpy as np
from replay import LABELS
from hand import Hand
from control import POSES


def median(rows,key):
    data=[r[key] for r in rows if r.get(key) is not None]
    return round(float(np.median(data)),3) if data else ''


def summarize(rows,trials,out,status):
    from outputs import save
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    periods=sorted(set(r['period'] for r in rows))
    summary=[]
    matrices=[]
    fig,axes=plt.subplots(len(periods),2,figsize=(9,4*len(periods)),squeeze=False,layout='constrained')
    for i,period in enumerate(periods):
        u=[r for r in rows if r['period']==period]
        t=[r for r in trials if r['period']==period]
        h=[r for r in u if r['phase']=='hold' and r['cue'] in LABELS]
        if not h:
            continue
        rec=dict(period=period,updates=len(u),trials=len(t),executed=sum(r['executed'] for r in t),
                 wrong_raw=sum(r['wrong_raw_changes'] for r in t),wrong_cmd=sum(r['wrong_changes'] for r in t),
                 motion_ms=median(u,'motion_ms'),rtt_ms=median(u,'rtt_ms'),
                 compute_us=median(u,'compute_us'),transport_ms=median(u,'transport_ms'),
                 deadline_misses=sum(r['deadline_miss'] or 0 for r in u) if u[0].get('deadline_miss') is not None else '',
                 inferences=sum(r.get('gate','infer')=='infer' for r in u),
                 agreement=sum(r['reference']==r['raw'] for r in u if r['reference']) if status['port'] and any(r['reference'] for r in u) else '')
        for j,key in enumerate(['raw','command']):
            mat=np.zeros((5,5),int)
            for r in t:
                mat[LABELS.index(r['cue']),LABELS.index(r[key])]+=1
            rec[key+'_hits']=int(mat.trace())
            rec[key+'_hold_pct']=round(100*sum(r[key]==r['cue'] for r in h)/len(h),2)
            rec[key+'_first_ms']=median(t,key+'_ms')
            rec[key+'_ever']=sum(r[key+'_ms'] is not None for r in t)
            for k,label in enumerate(LABELS):
                matrices.append(dict(period=period,policy=key,cue=label,**dict(zip(LABELS,mat[k]))))
            a=axes[i,j]
            a.imshow(mat,cmap='Blues',vmin=0,vmax=max(10,mat.max()))
            for (y,x),v in np.ndenumerate(mat):
                a.text(x,y,v,ha='center',va='center',color='white' if v>5 else '#243650')
            a.set(xticks=range(5),yticks=range(5),yticklabels=LABELS,
                  title=f'{period.title()} / {key}    {mat.trace()}/{len(t)}',ylabel='Cued gesture')
            a.set_xticklabels(LABELS,rotation=25,ha='right')
        summary.append(rec)
        print(rec,flush=True)
    fig.suptitle(f"{status['backend'].upper()}   |   {status['mode']}   |   confirmation {status['confirm']}")
    fig.savefig(out/'confusion.png',dpi=135)
    plt.close(fig)
    save(out/'summary.csv',summary)
    save(out/'confusion.csv',matrices)


def probe(predictions, speed=4.):
    # Reuse only actual returned decisions. Run independently of ground truth.
    hand=Hand(speed)
    try:
        for kind in ['box','ball']:
            for label in sorted(set(predictions)):
                hand.reset()
                hand.load(kind)
                hand.advance(POSES['open'],.25)
                hand.advance(POSES[label],.75)
                hand.advance(POSES[label],.2,True)
                fingers,distance=hand.retention()
                yield dict(object=kind,command=label,contacts=fingers,displacement_mm=round(distance*1000,2),
                           retained=int(fingers>=2 and distance<=.035))
    finally:
        hand.close()
