"""Varoutis et al. (2008), Table I, DOI 10.1116/1.2830639. Neutral throughput into vacuum, diffuse reflection, hard spheres. Local orifice pressure as upstream reservoir proxy is diagnostic only."""
import numpy as np
from math import sqrt,pi,log1p
from scipy.constants import Boltzmann as kb
D=np.array([0,.1,.5,1,2,5,10,20,50,100,200,500,1000,2000])
L=np.array([0,.1,.5,1,5,10])
W=np.array([[1,.953,.801,.672,.311,.192],[1.014,.965,.812,.680,.312,.190],[1.069,1.018,.855,.715,.322,.194],[1.129,1.074,.902,.754,.334,.198],[1.221,1.165,.981,.819,.361,.213],[1.374,1.312,1.117,.948,.436,.258],[1.463,1.404,1.220,1.062,.543,.335],[1.512,1.462,1.302,1.168,.695,.463],[1.534,1.498,1.383,1.287,.917,.696],[1.533,1.508,1.435,1.358,1.068,.874],[1.529,1.512,1.462,1.412,1.184,1.020],[1.526,1.515,1.484,1.449,1.271,1.125],[1.523,1.515,1.494,1.456,1.282,1.143],[1.522,1.517,1.493,1.458,1.284,1.145]])
LD=np.log1p(D); LL=np.log1p(L)
def throughput(delta,aspect):
 if not 0<=delta<=2000 or not 0<=aspect<=10: raise ValueError('outside source table')
 j=min(np.searchsorted(LL,log1p(aspect)),len(LL)-1); j=max(j,1)
 t=(log1p(aspect)-LL[j-1])/(LL[j]-LL[j-1]);return float((1-t)*np.interp(log1p(delta),LD,W[:,j-1])+t*np.interp(log1p(delta),LD,W[:,j]))
def speed(p,T,R,length,mu,M):
 delta=R*p/(mu*sqrt(2*kb*T/M)); w=throughput(delta,length/R);return w*sqrt(kb*T/(2*pi*M)),delta,w
if __name__=='__main__':
 for i,d in enumerate(D):
  for j,l in enumerate(L):assert abs(throughput(d,l)-W[i,j])<1e-12
 print('84 source nodes reproduced');np.savetxt('source_table.csv',np.column_stack([D,W]),delimiter=',',header='delta,L_R_0,L_R_0.1,L_R_0.5,L_R_1,L_R_5,L_R_10',comments='')
