"""Fixed-lag replay of actual onboard heading fixes using OpenCV's Kalman filter."""
from __future__ import annotations
from collections import Counter
import cv2
import numpy as np
from hardware_v3.stop.log import check
from .fit import wrap

# Commissioning priors for comparison, not factory specifications.
MAX_FIX_AGE=.250
GATE=3.5


class Heading:
    """Planar states yaw and residual gyro bias. Inputs and covariances in degrees."""
    def __init__(self,t,rate,seed,noise=.12):
        self.filter=cv2.KalmanFilter(2,1,1,cv2.CV_64F)
        self.filter.measurementMatrix=np.array([[1.,0.]])
        self.noise=max(.04,float(noise))
        self.time=[t]
        self.rates=[rate]
        self.states=[np.array([[seed],[0.]],float)]
        self.cov=[np.diag([.35**2,.12**2])]
        self.counts=Counter()
        self.last_fix=-np.inf
        self.last_tick=0

    def _advance(self,i):
        f=self.filter
        f.statePost=self.states[i-1].copy()
        f.errorCovPost=self.cov[i-1].copy()
        dt=self.time[i]-self.time[i-1]
        f.transitionMatrix=np.array([[1.,-dt],[0.,1.]],float)
        f.controlMatrix=np.array([[dt],[0.]],float)
        f.processNoiseCov=np.diag([(self.noise*dt)**2+.006**2*dt,.018**2*dt])
        rate=(self.rates[i-1]+self.rates[i])*.5
        f.predict(np.array([[rate]],float))
        self.states[i]=f.statePost.copy()
        self.cov[i]=f.errorCovPost.copy()

    def step(self,t,rate):
        check(t>self.time[-1],"IMU sample chronology")
        self.time.append(t)
        self.rates.append(rate)
        self.states.append(None)
        self.cov.append(None)
        self._advance(len(self.time)-1)

    def correct(self,sample,ready,yaw,sigma,now):
        """Corrections must be available *now*. Drop out-of-order, stale and dubious fixes."""
        check(sample<=ready<=now,"causality")
        if now-sample>MAX_FIX_AGE:return self.drop("stale")
        if sample<=self.last_fix or not self.time[0]<=sample<=self.time[-1]:
            return self.drop("order_or_unsupported")
        # No use of samples before they are received. Nearest recorded tick is
        # adjusted for sub-interval yaw with additional timing variance.
        from bisect import bisect_left
        j=bisect_left(self.time,sample)
        if j>0 and sample-self.time[j-1]<self.time[j]-sample:j-=1
        if j<=self.last_tick:return self.drop("repeated_tick")
        f=self.filter
        prior=self.states[j]
        p=self.cov[j]
        delta=self.time[j]-sample
        z=yaw+delta*(self.rates[j]-prior[1,0])
        residual=float(wrap(z-prior[0,0]))
        variance=sigma**2+(delta*max(2.,abs(self.rates[j])*0.2))**2
        if residual**2>GATE**2*(p[0,0]+variance):return self.drop("innovation")
        f.statePre=prior.copy()
        f.errorCovPre=p.copy()
        f.measurementNoiseCov=np.array([[variance]],float)
        corrected=f.correct(np.array([[prior[0,0]+residual]],float))
        self.states[j]=corrected.copy()
        self.cov[j]=f.errorCovPost.copy()
        # Later available states are replayed. Earlier outputs remain immutable.
        for k in range(j+1,len(self.time)):self._advance(k)
        self.last_fix=sample
        self.last_tick=j
        self.counts["accepted"]+=1
        return True

    def drop(self,reason):
        self.counts[reason]+=1
        return False

    @property
    def yaw(self):return float(self.states[-1][0,0])
