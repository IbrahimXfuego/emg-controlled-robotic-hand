"""Render a successful and a failed logged pair without private waveforms."""
import sys
from pathlib import Path
import imageio_ffmpeg
from PIL import Image,ImageDraw
from dashboard import font
from grasp import cycle,Hand,KINDS,pairs,read


def demo(folder):
    tasks=list(pairs(read(folder/'trials.csv')))
    examples=[next(t for t in tasks if t[0]=='recent' and t[1]==2),
              next(t for t in tasks if t[2]=='open' and t[3]=='close')]
    video=imageio_ffmpeg.write_frames('runs/grasp-demo.mp4',(1152,608),fps=20,codec='libx264',quality=8)
    video.send(None)
    hand=Hand()
    try:
        for period,i,grab,release in examples:
            frames=[Image.new('RGB',(1152,608),'#0c1929') for _ in range(140)]
            accent='#62e5c4' if period=='recent' else '#ffad61'
            def render(h,kind,tick,stage,command,contacts,distance):
                img=frames[tick]
                draw=ImageDraw.Draw(img)
                def text(x,y,value,size,color='#e7f2fa'):
                    draw.text((x,y),value,font=font(size),fill=color)
                if kind==KINDS[0]:
                    text(24,17,'GRASP + RELEASE    /    PyBullet',26)
                    text(750,23,period.upper()+'   /   ESP32 command replay',19,accent)
                    text(24,62,f'{stage.upper()}    /    {command.upper()} command',22,accent)
                    text(1000,63,f'{(tick+1)*.05:4.2f} s',21)
                    draw.rectangle((24,105,1127,110),fill='#254058')
                    draw.rectangle((24,105,24+1103*(tick+1)/140,110),fill=accent)
                    text(24,532,'Logged pair    '+grab.upper()+'   /   '+release.upper(),20,accent)
                    text(24,568,'Simulated 5 s hold   /   0.60 N upward pull   /   45 g objects   /   No physical servos',17)
                x=24+372*KINDS.index(kind)
                text(x,129,kind.upper(),19)
                h.camera=[-32,-36,.38]
                img.paste(Image.fromarray(h.render(360,318)),(x,162))
                text(x,490,f'{contacts} fingers in contact',17)
            for kind in KINDS:
                cycle(hand,kind,(i%5-2)*.003,grab,release,render)
            frames[70].save('results/grasp-'+period+'.png')
            for frame in frames:
                video.send(frame.tobytes())
    finally:
        video.close()
        hand.close()


if __name__=='__main__':
    demo(Path(sys.argv[1]))
