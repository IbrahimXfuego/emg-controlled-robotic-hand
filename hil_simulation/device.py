"""ESP32-S3 v1.0.0 benchmark protocol. No automatic flash or fallback."""
import struct
import time
import serial
from serial.tools.list_ports import comports
from replay import LABELS

def detect(port):
    candidates=[p.device for p in comports() if p.vid==0x303a]
    if port!='auto':
        return port
    if len(candidates)!=1:
        raise RuntimeError(f'Expected one Espressif USB port, found {candidates}. Check --port.')
    return candidates[0]


def packet(w):
    if w.raw.shape!=(1110,) or not 0<=w.shift<=9 or not 0<=w.offset<=4095:
        raise ValueError('Invalid replay packet')
    return struct.pack('<fB',w.offset,w.shift)+w.raw.astype('<u2',copy=False).tobytes()


def result(line):
    fields=line.strip().split(b',')
    if len(fields)!=8 or fields[0]!=b'RESULT' or not all(x.isdigit() for x in fields[1:]):
        raise IOError(f'Invalid RESULT: {line[:80]!r}')
    idx,*us=map(int,fields[1:])
    if idx>=5 or sum(us[:-1])!=us[-1]:
        raise IOError('Invalid label or timing sum')
    return LABELS[idx],dict(zip(('filter_us','features_us','forest_us','head_us','spectral_us','compute_us'),us))


class Device:
    def __init__(self,port='auto',timeout=.45):
        self.timeout=timeout
        self.port=detect(port)
        self.io=serial.Serial(self.port,460800,timeout=.12,write_timeout=.15)
        try:
            time.sleep(1.6)
            self.io.reset_input_buffer()
            deadline=time.monotonic()+3
            retry=0
            while time.monotonic()<deadline:
                if time.monotonic()>=retry:
                    self.io.write(b'B')
                    retry=time.monotonic()+1
                line=self.io.readline().strip().split(b',')
                if len(line)==3 and line[0]==b'V600' and all(v.isdigit() for v in line[1:]):
                    self.sketch=int(line[2])
                    time.sleep(.25)
                    self.io.reset_input_buffer()
                    return
            raise IOError('No V600 handshake. No inference attempted.')
        except BaseException:
            self.io.close()
            raise

    def predict(self,w):
        data=packet(w)
        start=time.perf_counter()
        self.io.write(b'W')
        for pos in range(0,2225,128):
            chunk=data[pos:pos+128]
            if self.io.write(chunk)!=len(chunk):
                raise IOError(f'Incomplete write at {pos}')
            ack=self.io.read(1)
            # A delayed host read must not trigger a duplicate byte in the W payload.
            while not ack and time.perf_counter()-start+self.io.timeout<self.timeout:
                ack=self.io.read(1)
            if ack!=b'+':
                raise IOError(f'Invalid or missing acknowledgement at {pos}: {ack!r}')
            if time.perf_counter()-start>self.timeout:
                raise TimeoutError('Packet expired')
        label,stats=result(self.io.readline())
        elapsed=time.perf_counter()-start
        if elapsed>self.timeout:
            raise TimeoutError('Stale result')
        return label,dict(stats,rtt_ms=elapsed*1000,transport_ms=elapsed*1000-stats['compute_us']/1000)

    def reconnect(self):
        self.close()
        time.sleep(2)
        new=Device(self.port,self.timeout)
        if new.sketch!=self.sketch:
            new.close()
            raise RuntimeError('Sketch size changed during recovery')
        self.io=new.io

    def close(self):
        # Close without sending commands into a possibly incomplete binary frame.
        self.io.close()
