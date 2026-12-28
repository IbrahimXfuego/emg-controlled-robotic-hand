"""Original 15-joint palm-up research hand. SI units, local PyBullet world."""
import math
import numpy as np
import pybullet as p
from control import LIMITS

DT=1/240
BASE_Z=.105
INK=(.085,.155,.24,1)
SHELL=(.78,.87,.92,1)
TEAL=(.06,.64,.62,1)
AMBER=(.98,.47,.12,1)


class Hand:
    def __init__(self,speed=4.0):
        if speed<=0:
            raise ValueError('Speed must be positive')
        self.id=p.connect(p.DIRECT)
        self.speed=speed
        self.joints=list(range(15))
        self.camera=[-18,-55,.37]
        self.reset()

    def reset(self):
        p.resetSimulation(physicsClientId=self.id)
        p.setTimeStep(DT,physicsClientId=self.id)
        p.setGravity(0,0,-9.81,physicsClientId=self.id)
        p.setPhysicsEngineParameter(numSolverIterations=32,physicsClientId=self.id)
        self.time=0.
        self.target=np.zeros(15)
        self.obj=None
        self.box((.32,.30,.014),(0,.03,-.014),(.24,.32,.4,1))
        self.box((.035,.032,.046),(0,-.025,.046),INK)
        self.box((.034,.042,.012),(0,-.081,.066),TEAL)
        self.box((.018,.018,.018),(.115,-.07,.02),AMBER,.045)
        self.ball((-.116,-.05,.024),.023,.04)
        c,v=self.shape((.047,.045,.012),INK)
        cols,vis,loc,rot,parent=[],[],[],[],[]
        for i,(x,y,length) in enumerate([(-.019,-.048,.079),(-.032,.045,.094),
                (-.010,.046,.101),(.012,.044,.094),(.034,.039,.078)]):
            previous=0
            for j,fraction in enumerate((.45,.32,.23)):
                size=length*fraction
                cs,vs=self.shape((.009 if i!=4 else .008,size/2-.0005,.008),
                                 TEAL if j==2 else SHELL,(0,size/2,0))
                cols.append(cs)
                vis.append(vs)
                loc.append((x,y,.002) if not j else (0,previous,0))
                rot.append(p.getQuaternionFromEuler((0,0,-2.15 if i==j==0 else 0)))
                parent.append(i*3+j if j else 0)
                previous=size
        zeros=[(0,0,0)]*15
        unit=[(0,0,0,1)]*15
        self.hand=p.createMultiBody(0,c,v,(0,0,BASE_Z),linkMasses=[.014]*15,
            linkCollisionShapeIndices=cols,linkVisualShapeIndices=vis,linkPositions=loc,
            linkOrientations=rot,linkInertialFramePositions=zeros,linkInertialFrameOrientations=unit,
            linkParentIndices=parent,linkJointTypes=[p.JOINT_REVOLUTE]*15,
            linkJointAxis=[(1,0,0)]*15,physicsClientId=self.id)
        for i in self.joints:
            p.changeDynamics(self.hand,i,jointLowerLimit=0,jointUpperLimit=LIMITS[i],
                             lateralFriction=1.2,physicsClientId=self.id)

    def shape(self,half,color,offset=(0,0,0)):
        return (p.createCollisionShape(p.GEOM_BOX,halfExtents=half,collisionFramePosition=offset,physicsClientId=self.id),
                p.createVisualShape(p.GEOM_BOX,halfExtents=half,rgbaColor=color,visualFramePosition=offset,physicsClientId=self.id))

    def box(self,half,pos,color,mass=0):
        return p.createMultiBody(mass,*self.shape(half,color),pos,physicsClientId=self.id)

    def ball(self,pos,radius,mass):
        c=p.createCollisionShape(p.GEOM_SPHERE,radius=radius,physicsClientId=self.id)
        v=p.createVisualShape(p.GEOM_SPHERE,radius=radius,rgbaColor=AMBER,physicsClientId=self.id)
        return p.createMultiBody(mass,c,v,pos,physicsClientId=self.id)

    def load(self,kind,x=0.):
        pos=(x,.0,BASE_Z+.043)
        if kind=='ball':
            self.obj=self.ball(pos,.034,.045)
        elif kind=='cylinder':
            c=p.createCollisionShape(p.GEOM_CYLINDER,radius=.03,height=.062,physicsClientId=self.id)
            v=p.createVisualShape(p.GEOM_CYLINDER,radius=.03,length=.062,rgbaColor=AMBER,physicsClientId=self.id)
            self.obj=p.createMultiBody(.045,c,v,pos,physicsClientId=self.id)
        elif kind in ('box','cube'):
            half=(.03,)*3 if kind=='cube' else (.035,.029,.030)
            self.obj=self.box(half,pos,AMBER,.045)
        else:
            raise ValueError(kind)
        p.changeDynamics(self.obj,-1,lateralFriction=1.1,physicsClientId=self.id)

    def state(self):
        return np.array([s[0] for s in p.getJointStates(self.hand,self.joints,physicsClientId=self.id)])

    def advance(self,fingers,seconds,pull=False):
        goal=np.repeat(np.clip(fingers,0,1),3)*LIMITS
        for _ in range(round(seconds/DT)):
            self.target+=np.clip(goal-self.target,-self.speed*DT,self.speed*DT)
            p.setJointMotorControlArray(self.hand,self.joints,p.POSITION_CONTROL,
                targetPositions=self.target,forces=[.028]*15,positionGains=[.25]*15,physicsClientId=self.id)
            if pull and self.obj is not None:
                pos=p.getBasePositionAndOrientation(self.obj,physicsClientId=self.id)[0]
                p.applyExternalForce(self.obj,-1,(0,0,.60),pos,p.WORLD_FRAME,physicsClientId=self.id)
            p.stepSimulation(physicsClientId=self.id)
            self.time+=DT
        return self.state()

    def retention(self):
        pos=p.getBasePositionAndOrientation(self.obj,physicsClientId=self.id)[0]
        contacts=p.getContactPoints(self.hand,self.obj,physicsClientId=self.id)
        groups={c[3]//3 for c in contacts if c[3]>=0 and c[9]>0}
        return len(groups),math.dist(pos,(0,.0,BASE_Z+.043))

    def render(self,width=480,height=420):
        yaw,pitch,distance=self.camera
        v=p.computeViewMatrixFromYawPitchRoll((0,.025,.125),distance,yaw,pitch,0,2)
        proj=p.computeProjectionMatrixFOV(44,width/height,.02,2)
        img=p.getCameraImage(width,height,v,proj,renderer=p.ER_TINY_RENDERER,physicsClientId=self.id)
        return np.asarray(img[2],dtype=np.uint8).reshape(height,width,4)[:,:,:3]

    def close(self):
        p.disconnect(physicsClientId=self.id)
