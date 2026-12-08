"""Hyman 1979 Fig.4 Xe 6p ionization, manually digitized configuration average; threshold scaling diagnostic."""
import numpy as np
from scipy.constants import e, electron_mass as me, pi
from scipy.integrate import trapezoid
from functools import lru_cache
PIX=np.array([[501,1058],[504,1020],[508,991],[513,972],[519,954],[526,943],[534,937],[541,933],[549,932],[558,934],[567,938],[578,946],[590,956],[603,969],[617,984],[631,1001],[645,1019],[659,1037],[673,1057],[689,1080],[705,1101]],float)
E_REF=10**((PIX[:,0]-447)/130); SIG_REF=10**((1229-PIX[:,1])/212.5)*1e-20
BREF=.1761*13.605693
IE=12.1298
def sigma(E,B):
 E=np.asarray(E); x=E*BREF/B
 v=np.interp(x,np.r_[BREF,E_REF],np.r_[0,SIG_REF],left=0,right=SIG_REF[-1]);return np.where(x>E_REF[-1],SIG_REF[-1]*E_REF[-1]/np.maximum(x,1e-30),v)
@lru_cache(None)
def rate_table():
 from .jung_kinetics import W
 T=np.linspace(.41,4.99,459); ks=[]
 for b in IE-W:
  E=np.unique(np.r_[np.linspace(b,150,5000),E_REF*b/BREF,b]); w=np.sqrt(8*e/(pi*me))*E[None,:]/T[:,None]**1.5*np.exp(-E[None,:]/T[:,None]);ks.append(trapezoid(w*sigma(E,b),E,axis=1))
 return T,np.array(ks)
def rates(T):
 t,k=rate_table();return np.array([np.interp(T,t,row) for row in k])
