"""Generate public pose and grasp plates from returned commands, without signal traces."""
from PIL import Image,ImageDraw
from hand import Hand
from control import POSES
from dashboard import font
from replay import BASE
from study import read


def plate(h,labels,kinds,title,name):
    width=320*len(labels)+32
    sheet=Image.new('RGB',(width,84+len(kinds)*338),'#101f30')
    d=ImageDraw.Draw(sheet)
    d.text((24,18),title,font=font(26),fill='#fbfcff')
    for i,kind in enumerate(kinds):
        for j,cmd in enumerate(labels):
            h.reset()
            h.camera=[-20,-54,.415]
            if kind:
                h.load(kind)
                h.advance(POSES['open'],.25)
            h.advance(POSES[cmd],.75)
            note=cmd.replace('_',' ').title()
            if kind:
                h.advance(POSES[cmd],.2,True)
                digits,dist=h.retention()
                note+=f'   /   {kind}   /   '+('held' if digits>=2 and dist<=.035 else 'lost')
            x,y=20+320*j,70+338*i
            sheet.paste(Image.fromarray(h.render(608,560)).resize((304,280)),(x,y))
            d.text((x+5,y+291),note,font=font(18),fill='#64e1cf')
    sheet.save(BASE/'results'/name)


if __name__=='__main__':
    hand=Hand()
    try:
        returned={r['command'] for r in read(BASE/'results/retention.csv')}
        poses=['rest','open','close','point','thumbs_up']
        assert set(poses)==returned
        plate(hand,poses,[None],'Simulated postures   /   15 revolute joints','postures.png')
        plate(hand,['open','close','point'],['box','ball'],'Object retention   /   0.60 N upward pull for 200 ms','grasp.png')
    finally:
        hand.close()
