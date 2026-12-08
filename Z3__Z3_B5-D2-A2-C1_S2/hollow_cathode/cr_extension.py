import numpy as np
from scipy.constants import e, electron_mass as me, Boltzmann as kb, pi
from scipy.integrate import trapezoid
from functools import lru_cache
from .radiation import U,G,A,M,escape,viscosity_xe_Pa_s,xm
from .blagoev_rates import rate as blagoev_rate
from .xe_data import reaction_coefficients
# Hyman 1979 Fig.4 right panel solid 6s curve, manual log-axis digitization
PX=np.array([[527,1145],[530,1114],[535,1092],[540,1068],[546,1051],[552,1038],[560,1026],[569,1021],[578,1020],[591,1025],[605,1033],[620,1045],[635,1059],[650,1076],[666,1095],[683,1118],[698,1137],[707,1148]],float)
H_E=10**((PX[:,0]-447)/130); H_S=10**((1229-PX[:,1])/212.5)*1e-20
BREF=.2802*13.605693
@lru_cache(None)
def hyman_table():
 t=np.linspace(.41,4.99,459); rates=[]
 for u in U[:2]:
  b=xm.IE-u; E=np.unique(np.r_[np.linspace(b,100,5000),H_E*b/BREF,b]); S=np.interp(E*BREF/b,np.r_[BREF,H_E],np.r_[0,H_S],right=0)
  w=np.sqrt(8*e/(pi*me))*E[None,:]/t[:,None]**1.5*np.exp(-E[None,:]/t[:,None]);rates.append(trapezoid(w*S,E,axis=1))
 return t,np.array(rates)
UP=np.array([9.580,9.706,9.809]); GU=np.array([3.,12.,8.]) # provisional grouped weights

def atomic(T,upper,mix,hot):
 u=np.r_[U,UP] if upper else U.copy(); g=np.r_[G,GU] if upper else G.copy(); n=len(u)
 if hot:
  th=min(4.99,1.5*T);tc=max(.41,(T-.2*th)/.8); th=(T-.8*tc)/.2; comps=[(.8,tc),(.2,th)]
 else: comps=[(1.,T)]
 kx=np.zeros(n); kd=kx.copy(); ki=kx.copy(); K=np.zeros((n,n)); k0=0.
 ts,rr=xm.table(); ht,hr=hyman_table()
 for w,t in comps:
  t=float(np.clip(t,.41,4.99)); v=np.array([np.interp(t,ts,row) for row in rr[:n]]);v[0]=blagoev_rate(t)
  kx+=w*v;kd+=w*v/g*np.exp(u/t);ki[:2]+=w*np.array([np.interp(t,ht,row) for row in hr]);k0+=w*reaction_coefficients(t)['K_ion_m3_s']
  if mix:
   # Diagnostic effective collision strength Omega=1, NOT measured Xe coefficients
   for i,j in [(0,2),(1,3)]:
    z=8.629e-12/np.sqrt(t*e/kb)/g[i]*np.exp(-(u[j]-u[i])/t);K[i,j]+=w*z;K[j,i]+=w*z*g[i]/g[j]*np.exp((u[j]-u[i])/t)
 return u,g,kx,kd,ki,K,k0

def one(zone,mode,inc=None):
 ne,n,T,Tw,R,L,V,F=zone; upper=mode in ('Z3','Z3o','Z4','Z5');mix=mode!='Z1';hot=mode=='Z5'
 u,g,kx,kd,ki,K,k0=atomic(T,upper,mix,hot);N=len(u); beta,tau=escape(n,Tw,R);rad=np.r_[0.,0.,A*beta,np.zeros(N-4)]
 D=viscosity_xe_Pa_s(Tw)/(M*n);v=np.sqrt(8*kb*Tw/(pi*M));wall=1/(1/(D*(2.4048255577/R)**2)+1/(v/(2*R)));adv=F/(n*V)
 C=np.zeros((N,N));
 if upper:
  for j in range(4,N): C[j,:4]=2.5e7*G/G.sum() # diagnostic 40 ns and statistical branching
 trans=ne*K+C; decay=ne*(kd+ki)+rad+wall+adv+trans.sum(axis=1)
 mat=np.diag(decay)-trans.T+np.outer(ne*kx,np.ones(N));inc=np.zeros(N) if inc is None else inc
 pop=np.linalg.solve(mat,ne*kx+inc/(n*V));fg=1-pop.sum()
 if np.min(pop)<-1e-12 or fg<0:raise ValueError('population')
 scale=e*n*V; gen=n*V*ne*(fg*k0+pop@ki);step=n*V*ne*(pop@ki)
 qion=scale*ne*(fg*k0*xm.IE+pop@(ki*(xm.IE-u)));delta=u[None,:]-u[:,None]
 qexc=scale*ne*(u@(fg*kx-pop*kd)+np.sum(pop[:,None]*K*delta))
 qrad=scale*(u@(pop*rad)-np.sum(pop[:,None]*C*delta));qwall=scale*wall*(pop@u);qadv=e*(F*pop-inc)@u;qstep=scale*ne*(u@(pop*ki))
 return dict(gen_s=gen,step_fraction=step/gen,ion_W=qion,net_W=qexc,rad_W=qrad,wall_W=qwall,adv_W=qadv,step_store_W=qstep,energy_error_W=qexc-qrad-qwall-qadv-qstep,total_energy_error_W=qion+qexc-e*xm.IE*gen-qrad-qwall-qadv,fg=fg,excited_fraction=pop.sum(),pop_1s5=pop[0],pop_1s3=pop[1],upper_fraction=pop[4:].sum(),beta147=beta[0],beta130=beta[1],tau147=tau[0],tau130=tau[1],population=pop,flux=F*pop)

def coupled(zi,zo,mode):
 a=one(zi,mode)
 b=one(zo,mode,a['flux'] if mode in ('Z4','Z5') else None) if mode in ('Z3o','Z4','Z5') else None
 return a,b
