"""Jung et al. (2005) Tables II-IV; apparent cross sections, inverse rates approximate."""
import numpy as np
from scipy.constants import e, electron_mass as me, Boltzmann as kb, pi, c, h
from scipy.integrate import trapezoid
from scipy.special import wofz,expn
from scipy.optimize import root
from functools import lru_cache
from .cr_extension import atomic, U,G,escape,viscosity_xe_Pa_s,M,A,xm
LABELS=['2p5','2p6','2p7','2p8','2p9','2p10']
DE=np.array([1.62,1.51,1.48,1.41,1.37,1.27]); W=U[0]+DE; GW=np.array([1.,5.,3.,7.,5.,3.])
E_TAB=np.arange(2.,9.)
SIG=np.array([[.70,9.1,5.7,15,5.8,6.7],[.81,13,4.7,25,9.9,11],[.47,15,3.2,32,10,13],[.35,15,2.9,31,9.1,14],[.32,15,2.2,34,8.4,15],[.28,15,1.6,34,7.4,15],[.28,14,1.4,33,6.4,14]])*1e-20
E_HI=np.array([12,25,50,75,100,150.]); SIG_HI={1:np.array([14,10,7.1,4.9,4.3,3.6])*1e-20,3:np.array([32,25,15,13,10,7.6])*1e-20}
# Aymar & Coulombe as tabulated in thesis, Table III-15; s^-1; columns 1s5,1s3,1s4,1s2.
C_UP=1e6*np.array([[0,0,44.5,.095],[24.9,0,10.6,.022],[1.84,.0084,31.6,.0021],[39.2,0,0,0],[10.7,0,19.6,3.1e-6],[31.,.0064,2.61,5.2e-6]])
BR=np.array([.998,.700,.915,1.,.363,.917]); MAIN=[2,0,2,0,0,0]
for j,k in enumerate(MAIN):
 total=C_UP[j].sum(); other=C_UP[j].copy(); other[k]=0
 C_UP[j]=other/other.sum()*(1-BR[j])*total if other.sum()>0 else other
 C_UP[j,k]=BR[j]*total

def sigma(E,j):
 E=np.asarray(E); x=np.r_[DE[j],E_TAB,E_HI if j in SIG_HI else []]; y=np.r_[0,SIG[:,j],SIG_HI.get(j,[])]; v=np.interp(E,x,y,left=0,right=y[-1]);
 return np.where(E>x[-1],y[-1]*(x[-1]/np.maximum(E,1e-30))**(2 if j==0 else 1),v)
@lru_cache(None)
def rate_table():
 t=np.linspace(.41,4.99,459); rates=[]
 for j in range(6):
  E=np.unique(np.r_[np.linspace(DE[j],160,6000),E_TAB,E_HI,DE[j]])
  w=np.sqrt(8*e/(pi*me))*E[None,:]/t[:,None]**1.5*np.exp(-E[None,:]/t[:,None]);rates.append(trapezoid(w*sigma(E,j),E,axis=1))
 return t,np.array(rates)

def rates(T):
 t,k=rate_table();return np.array([np.interp(T,t,row) for row in k])

def one(zone,scale=1.,trapping=False,upper_ion=False,incoming=None):
 ne,n,T,Tw,R,L,V,F=zone
 u0,g0,x0,d0,i0,K0,k0=atomic(T,True,True,False)
 u=np.r_[U,W];g=np.r_[G,GW];N=len(u);kx=np.r_[x0[:4],np.zeros(6)];ki=np.r_[i0[:4],np.zeros(6)]
 if upper_ion:
  from .upper_ion import rates as ion_rates
  ki[4:]=float(upper_ion)*ion_rates(T)
 # Split existing grouped ground excitation by statistical weights; 2p5 ground excitation remains omitted.
 kx[9]=x0[4];kx[7:9]=x0[5]*GW[3:5]/sum(GW[3:5]);kx[5:7]=x0[6]*GW[1:3]/sum(GW[1:3]);kd=kx/g*np.exp(u/T)
 K=np.zeros((N,N));K[:4,:4]=K0[:4,:4];K[0,4:]=scale*rates(T);K[4:,0]=K[0,4:]*G[0]/GW*np.exp(DE/T)
 beta,tau=escape(n,Tw,R);rad=np.r_[0.,0.,A*beta,np.zeros(6)]
 D=viscosity_xe_Pa_s(Tw)/(M*n);v=np.sqrt(8*kb*Tw/(pi*M));wall=1/(1/(D*(2.4048255577/R)**2)+1/(v/(2*R)));adv=F/(n*V)
 C=np.zeros((N,N));C[4:,:4]=C_UP
 inc=np.zeros(N) if incoming is None else np.asarray(incoming)
 if np.any(inc<0):raise ValueError("negative state inflow")
 def populations(C):
  trans=ne*K+C;decay=ne*(kd+ki)+rad+wall+adv+trans.sum(axis=1)
  from .state_balance import populations as state_populations
  return state_populations(ne*kx,decay,trans,inc/(n*V))
 pop=populations(C);iterations=0;beta_ir=np.ones((6,4))
 nu=(W[:,None]-U[None,:])*e/h;lam=c/nu;dv=nu*np.sqrt(2*kb*Tw/M)/c
 optical_factor=C_UP*lam**2/(8*pi)*GW[:,None]/G[None,:]*n*2*R/dv
 def tau_from(p):return optical_factor*(p[:4][None,:]-p[4:,None]*G[None,:]/GW[:,None])
 if trapping:
  # Slab escape factor, complete redistribution, Doppler + natural linewidth only.
  # Use original radiative A for opacity even when the effective escape rate is reduced.
  ids=C_UP>0; x=np.r_[np.linspace(0,7,51),np.geomspace(7.01,1e4,55)]
  widths=(C_UP.sum(axis=1)[:,None]+np.r_[0.,0.,A][None,:])/(4*pi*dv)
  prof=wofz(x[None,:]+1j*widths[ids,None]).real/np.sqrt(pi)
  denom=trapezoid(prof,x,axis=1)
  def escape_ir(p):
   t=np.maximum(tau_from(p)[ids],0.)[:,None]*prof
   from .shared_balance import slab_escape
   b=np.ones((6,4));b[ids]=slab_escape(t,prof,x,threshold=1e-7)
   return b
  def target(p):
   C[4:,:4]=C_UP*escape_ir(p);return populations(C)
  # Solve relative population residuals to avoid cancellation across disparate state populations.
  scale_p=np.maximum(pop,1e-14)
  sol=root(lambda z:(target(z*scale_p)-z*scale_p)/scale_p,pop/scale_p,options={'xtol':1e-9,'maxfev':100})
  pop=sol.x*scale_p; iterations=sol.nfev
  if np.max(np.abs((target(pop)-pop)/np.maximum(pop,1e-14)))>1e-6 or np.min(pop)<0:raise ValueError('IR population closure')
  beta_ir=escape_ir(pop);C[4:,:4]=C_UP*beta_ir
 fg=1-pop.sum()
 if np.min(pop)<-1e-12 or fg<0:raise ValueError('population')
 sc=e*n*V;gen=n*V*ne*(fg*k0+pop@ki);step=n*V*ne*(pop@ki);delta=u[None,:]-u[:,None]
 qion=sc*ne*(fg*k0*xm.IE+pop@(ki*(xm.IE-u)));qexc=sc*ne*(u@(fg*kx-pop*kd)+np.sum(pop[:,None]*K*delta))
 qrad=sc*(u@(pop*rad)-np.sum(pop[:,None]*C*delta));qwall=sc*wall*(pop@u);qadv=e*(F*pop-inc)@u;qstep=sc*ne*(u@(pop*ki))
 gross=n*V*ne*pop[0]*K[0,4:];rev=n*V*ne*pop[4:]*K[4:,0];netW=e*((gross-rev)@DE)
 # Doppler line-center optical depth diagnostic, stimulated-emission correction; not used in closure.
 tau_ir=tau_from(pop)/np.sqrt(pi)
 audit={}
 for j,label in enumerate(['1s5','1s3','1s4','1s2']+LABELS):
  for key,val in {'fraction':pop[j], 'ion_s':n*V*ne*pop[j]*ki[j], 'wall_s':n*V*wall*pop[j], 'adv_out_s':F*pop[j], 'adv_in_s':inc[j], 'deexc_s':n*V*ne*pop[j]*kd[j], 'exc_ground_s':n*V*ne*fg*kx[j], 'transition_in_s':n*V*((ne*K+C).T@pop)[j], 'transition_out_s':n*V*pop[j]*(ne*K+C).sum(axis=1)[j], 'rad_ground_s':n*V*pop[j]*rad[j], 'lifetime_s':1/(ne*(kd[j]+ki[j])+rad[j]+wall+adv+(ne*K+C).sum(axis=1)[j])}.items():audit[label+'_'+key]=val
 return dict(**audit,ground_ion_s=n*V*ne*fg*k0,wall_Hz=wall,adv_Hz=adv,incoming_W=e*(inc@u),outgoing_W=e*F*(pop@u),upper_ion_s=n*V*ne*(pop[4:]@ki[4:]),upper_ion_fraction=n*V*ne*(pop[4:]@ki[4:])/gen,gen_s=gen,step_fraction=step/gen,ion_W=qion,net_W=qexc,rad_W=qrad,wall_W=qwall,adv_W=qadv,step_store_W=qstep,energy_error_W=qexc-qrad-qwall-qadv-qstep,total_energy_error_W=qion+qexc-e*xm.IE*gen-qrad-qwall-qadv,fg=fg,excited_fraction=pop.sum(),pop_1s5=pop[0],pop_1s3=pop[1],upper_fraction=pop[4:].sum(),beta147=beta[0],beta130=beta[1],tau147=tau[0],tau130=tau[1],population=pop,flux=F*pop,jung_gross_s=gross.sum(),jung_reverse_s=rev.sum(),jung_net_W=netW,jung_gross_W=e*(gross@DE),jung_tau_ir_max=float(tau_ir.max()),jung_tau_881=float(tau_ir[3,0]),jung_beta_881=float(beta_ir[3,0]),jung_ir_iterations=iterations)

def coupled(zi,zo,mode):
 if mode in ('ZJG2TO','ZJG2TOT'):
  a=one(zi,1.,True);return a,one(zo,1.,True,incoming=a['flux'] if mode=='ZJG2TOT' else None)
 if mode.startswith('ZJG2TI'): return one(zi,1.,True,float(mode.split(':')[1]) if ':' in mode else 1.),None
 scale={'ZJG1':0.,'ZJG2':1.,'ZJGlo':.65,'ZJGhi':1.35,'ZJG1T':0.,'ZJG2T':1.,'ZJGloT':.65,'ZJGhiT':1.35}[mode]
 return one(zi,scale,mode.endswith("T")),None
