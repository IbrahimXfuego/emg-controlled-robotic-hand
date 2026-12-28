"""Prediction-only control. Replace the Actuator backend to change hardware."""
from typing import Protocol
import numpy as np

# thumb, index, middle, ring, little
POSES={'open':(0,0,0,0,0),'close':(1,1,1,1,1),'point':(.85,0,1,1,1),
       'thumbs_up':(0,1,1,1,1),'rest':(.22,.16,.2,.24,.29)}
LIMITS=np.radians([46,60,70]+[80,100,68]*4)


class Actuator(Protocol):
    def advance(self, fingers, seconds): ...


class Controller:
    def __init__(self,confirm=3,timeout=.45):
        if confirm<1 or timeout<=0:
            raise ValueError('Invalid controller parameters')
        self.confirm=confirm
        self.timeout=timeout
        self.stopped=False
        self.safe()

    def safe(self):
        self.count=0
        self.candidate=None
        self.command='open'
        self.last=None

    def stop(self):
        self.stopped=True
        self.safe()

    def tick(self,t):
        if self.last is not None and t-self.last>=self.timeout:
            self.safe()
        return self.command

    def receive(self,label,t):
        self.tick(t)
        if self.stopped or label not in POSES:
            self.safe()
            return self.command
        self.last=t
        self.count=self.count+1 if label==self.candidate else 1
        self.candidate=label
        if self.count>=self.confirm:
            self.command=label
        return self.command


class Hybrid(Controller):
    """Require a stable non-rest vote after the minimum acquisition time."""
    def safe(self):
        super().safe()
        self.locked=False

    def update(self,label,t,active):
        self.tick(t)
        if self.stopped or label not in POSES:
            self.safe()
        elif not active:
            self.safe()
            self.command='rest'
        elif not self.locked:
            self.receive(label,t)
            self.locked=self.command!='rest' and self.count>=self.confirm
        self.last=t
        return self.command
