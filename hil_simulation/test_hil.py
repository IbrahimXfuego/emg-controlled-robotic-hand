import csv
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from replay import LABELS, Recording, Window
from device import Device, packet, result
from control import Controller, POSES, LIMITS
from hand import Hand
from evaluate import probe
from reference import Frozen, ARCHIVE


class USB:
    timeout=.12
    def __init__(self,*args,**kw):
        self.writes=[]
        self.lines=iter([b'PRED,0,rest,0,0\n',b'V600,35000,1252621\n',b'RESULT,2,1,2,3,4,5,15\n'])
    def write(self,data):
        self.writes.append(data)
        return len(data)
    def readline(self):
        return next(self.lines)
    def read(self,count):
        return b'+'
    def reset_input_buffer(self):
        pass
    def close(self):
        pass


class Tests(unittest.TestCase):
    def test_hardware_path_uses_result_even_when_reference_disagrees(self):
        from app import simulate
        from types import SimpleNamespace
        from dashboard import Dashboard
        w=Window(1609,0,5,np.zeros(1110))
        recording=SimpleNamespace(windows=lambda mode:[w],ids={1609:1},
            trials={1:(1000,1610,0,'close')},phase={1609:'hold'},
            path=Path('mock.csv'),stamp={1609:3218000})
        args=SimpleNamespace(mode='continuous',seconds=None,confirm=1,timeout=.45,
                             fast=True,verify=True,object=None)
        model=SimpleNamespace(stream=lambda windows:['rest'])
        rows=[]
        hand=Hand()
        try:
            with patch('device.serial.Serial',USB),patch('device.time.sleep'):
                board=Device('mock')
                simulate(args,recording,'mock',hand,board,model,Dashboard(False,None,True),rows)
            self.assertEqual(rows[0]['command'],'point')
            self.assertEqual(rows[0]['reference'],'rest')
            self.assertEqual(rows[0]['cue'],'close')
            args.headless=args.recover=True
            status={'failed_transactions':0}
            with patch.object(board,'predict',side_effect=[IOError('missing ack'),('open',{'rtt_ms':28})]),patch.object(board,'reconnect') as reconnect:
                simulate(args,recording,'mock',hand,board,model,Dashboard(False,None,True),rows,status)
            self.assertEqual(status['failed_transactions'],1)
            self.assertEqual(rows[-1]['command'],'open')
            reconnect.assert_called_once()
        finally:
            hand.close()

    def test_packets(self):
        with patch('device.serial.Serial',USB),patch('device.time.sleep'):
            d=Device('fake')
            w=Window(0,17.5,5,np.arange(1110))
            label,stats=d.predict(w)
            self.assertEqual(label,'point')
            self.assertEqual(stats['compute_us'],15)
            self.assertEqual(d.io.writes[:2],[b'B',b'W'])
            chunks=d.io.writes[2:]
            self.assertEqual(list(map(len,chunks)),[128]*17+[49])
            self.assertEqual(b''.join(chunks),struct.pack('<fB1110H',17.5,5,*range(1110)))
            replies=iter([b'',b'']+[b'+']*18)
            d.io.read=lambda n:next(replies)
            d.io.lines=iter([b'RESULT,2,1,2,3,4,5,15\n'])
            self.assertEqual(d.predict(w)[0],'point')
            self.assertEqual(d.io.writes[21:],chunks)
            d.io.read=lambda n:b'?'
            with self.assertRaises(IOError):
                d.predict(w)
            d.close()

    def test_protocol_errors(self):
        for line in (b'ERROR',b'RESULT,5,1,1,1,1,1,5',b'RESULT,2,1,1,1,1,1,2'):
            with self.assertRaises(IOError):
                result(line)
        with patch('device.comports',return_value=[]):
            with self.assertRaises(RuntimeError):
                Device()

    def test_control(self):
        c=Controller()
        seq=['close','rest','close','close','close']
        self.assertEqual([c.receive(v,i/10) for i,v in enumerate(seq)],['open']*4+['close'])
        self.assertEqual(c.tick(.9),'open')
        c.stop()
        for i in range(6):
            self.assertEqual(c.receive('close',i),'open')

    def test_replay_and_label_independence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'x.csv'
            with path.open('w',newline='') as f:
                writer=csv.writer(f)
                writer.writerow(['trial','phase','gesture','adc','sample','timestamp_us'])
                for i in range(4500):
                    writer.writerow([1,'prepare' if i<1000 else 'hold' if i<2500 else 'relax',
                                     'close',i%2000,i,i*2000])
            r=Recording(path)
            w=next(r.windows('centered'))
            self.assertEqual((w.end,w.offset,w.shift),(2304,249.5,5))
            a=list(r.windows('rolling'))
            self.assertEqual((a[0].end,a[1].end),(1609,1659))
            r.cue[:]='point'
            self.assertEqual(packet(a[1]),packet(list(r.windows('continuous'))[1]))
            path.write_text(path.read_text().replace(',2,4000',',3,4000'))
            with self.assertRaises(ValueError):
                Recording(path)

    def test_actuator(self):
        h=Hand()
        try:
            for pose in POSES.values():
                h.reset()
                q=h.advance(pose,.75)
                self.assertLess(max(abs(q/LIMITS-np.repeat(pose,3))),.01)
            h.advance([2,-1,2,-1,2],.9)
            self.assertTrue(np.all((h.target>=0)&(h.target<=LIMITS)))
        finally:
            h.close()

    def test_grasp_control(self):
        rows=list(probe(['open','close']))
        self.assertTrue(all(not r['retained'] for r in rows if r['command']=='open'))
        self.assertTrue(any(r['retained'] for r in rows if r['command']=='close'))

    @unittest.skipUnless(ARCHIVE.exists(),'download v1.0.0 for asset test')
    def test_reference(self):
        net=Frozen()
        w=Window(0,0.,5,np.zeros(1110))
        self.assertIn(net.predict([w])[0],LABELS)


class TriggerTests(unittest.TestCase):
    def test_single_latch_release_and_rearm(self):
        from activity import schedule
        x=np.zeros(6000,dtype=int)
        x[1610:3610]=50
        x[4010:]=40
        states=list(schedule(x))
        self.assertEqual(len(states),len(range(1609,len(x),50)))
        self.assertEqual([i for i,s in enumerate(states) if s=='infer'],[20,68])
        self.assertEqual(states[44:46],['held','idle'])
        self.assertEqual(list(schedule(x[:3000])),states[:len(range(1609,3000,50))])

    def test_noise_and_short_artifact(self):
        from activity import schedule
        x=np.full(4000,75)
        x[2000:2100]=200
        self.assertNotIn('infer',list(schedule(x)))


class HybridTests(unittest.TestCase):
    def test_lock_release_and_timeout(self):
        from control import Hybrid
        h=Hybrid()
        h.update('rest',0,False)
        self.assertEqual([h.update('close',i/10,True) for i in (1,2,3)],['rest','rest','close'])
        self.assertEqual(h.update('point',.4,True),'close')
        self.assertEqual(h.update('rest',.5,False),'rest')
        self.assertFalse(h.locked)
        self.assertEqual(h.tick(1.),'open')
        h.stop()
        self.assertEqual(h.update('point',1.1,True),'open')


class GraspTests(unittest.TestCase):
    def test_predictions_drive_pairs(self):
        from grasp import pairs
        rows=[dict(period='older',file='a',cue=k,command=v)
              for k,v in [('open','close'),('close','point')]]
        self.assertEqual(list(pairs(rows)),[('older',0,'point','close')])

    def test_retention_and_negative_control(self):
        from grasp import cycle
        hand=Hand()
        try:
            self.assertEqual(cycle(hand,'cylinder',0,'close','open')['correct_cycle'],1)
            self.assertEqual(cycle(hand,'cube',0,'open','open')['acquired'],0)
        finally:
            hand.close()


if __name__=='__main__':
    unittest.main()
