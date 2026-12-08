"""Provisional Bi analogue of Xe Z3 and JG2T. NIST Bi I levels/lines;
van Regemorter-type optical excitation, detailed balance, common CR and escape operators.
No upper-state ionization (also absent in the selected Xe variants).
"""
import numpy as np
from scipy.constants import e, electron_mass as me, Boltzmann as kb, c, h, pi, epsilon_0, physical_constants
from scipy.integrate import trapezoid
from scipy.special import wofz
from scipy.optimize import root
from functools import lru_cache
from .metastable import A_GROUND,A_META,state_rates
from .bismuth import M_BI_ATOM,IE_BI
from ..shared_balance import slab_escape
from ..state_balance import populations
E=np.array([0,11419.039,15437.501,21660.914,32588.221,44816.841,44865.076,45915.883,47373.477,48489.869,49460.910])/8065.544005
G=np.array([4,4,6,2,2,6,4,2,2,6,4],float)
LABELS=['ground','2D3/2','2D5/2','2P1/2','7s_32588','6d_44817','7s_44865','7s_45916','8s_47373','7s_48490','7s_49461']
# NIST Handbook table 3: upper index, lower index, A/s. Lower states retained from prior model.
LINES=[(5,0,2.34e8),(5,1,1.45e7),(6,0,8.8e7),(6,1,5.4e7),(7,1,1.53e8),(8,0,5.3e7),(9,0,9.6e7),(9,2,8.6e7),(10,0,6.0e6),(10,2,1.23e8)]
A=np.zeros((11,11)); A[1:5,0]=A_GROUND; A[1:5,1:5]=A_META
# Additional measured-lifetime/branching-based transitions between existing levels.
# Luo et al. (1995), Phys. Rev. A 52, 1936, Table III, "Best" column, 10^6 s^-1:
# 340.4, 339.8, 431.0, 269.8, 278.1, 388.8 nm (rounded wavelengths).
LINES += [(5,2,1.5e6),(6,2,17.9e6),(6,3,1.6e6),(9,1,6.2e6),(8,1,18.1e6),(8,3,4.1e6)]
# Alonso-Medina et al. (2008), AIP Conf. Proc. 1058, 152–154, p.153,
# experimental A values at 262.79 and 359.61 nm (10^7 s^-1).
LINES += [(10,1,5.0e7),(10,3,2.8e7)]
for u,l,a in LINES: A[u,l]=a
GROUPS=[[0],[1],[2],[3],[4],[5,6],[7,8],[9,10]]
GRID=np.r_[np.linspace(0,8,121),np.geomspace(8.01,1e6,160)]
@lru_cache(None)
def optical_table(u,l):
    de=E[u]-E[l]; lam=h*c/(de*e)
    f=A[u,l]*epsilon_0*me*c*lam**2/(2*pi*e**2)*G[u]/G[l]
    a0=physical_constants['Bohr radius'][0]; ryd=physical_constants['Rydberg constant times hc in eV'][0]
    x=np.unique(np.r_[np.linspace(0,100,5001),de]); z=np.maximum(x/de-1,0.)
    # Neutral threshold taper from van Regemorter-type Gaunt factor; cap 0.2 is a scenario assumption.
    gb=np.minimum(.074*np.sqrt(z)*(1+z),.2)
    sig=(8*pi/np.sqrt(3))*pi*a0*a0*ryd**2*f*gb/(np.maximum(x,de)*de); sig[x<=de]=0
    T=np.linspace(.41,4.99,459)
    w=np.sqrt(8*e/(pi*me))*x[None,:]/T[:,None]**1.5*np.exp(-x[None,:]/T[:,None])
    return T,trapezoid(w*sig,x,axis=1)
def optical_rate(T,u,l):
    t,k=optical_table(u,l); return float(np.interp(T,t,k))
@lru_cache(None)
def setup(model):
    groups=GROUPS if model=='Z3' else [[j] for j in range(len(E))]
    W=np.array([G[q].sum() for q in groups]); U=np.array([G[q]@E[q]/G[q].sum() for q in groups]); m=len(groups)
    Ar=np.zeros((m,m)); allowed=np.zeros((m,m),bool)
    for i,ii in enumerate(groups):
        for j,jj in enumerate(groups):
            if i==j: continue
            Ar[i,j]=sum(G[u]*A[u,l] for u in ii for l in jj)/W[i]
            allowed[i,j]=any(A[u,l]>=1e5 for u in ii for l in jj)
    labels=['+'.join(LABELS[j] for j in q) for q in groups]; paths=[]
    for u in range(1,m):
        for l in range(u):
            if u<5 and l==0: continue
            if not allowed[u,l]: continue
            if l>0 and u>=5 and model!='JG2T':continue
            if l>0 and u<5 and (u,l)!=(4,1):continue
            paths.append((u,l,[(a,b,G[b]/W[l]) for a in groups[u] for b in groups[l] if A[a,b]>=1e5]))
    return groups,U,W,Ar,allowed,paths,labels
def atomic(T,model):
    groups,U,W,Ar,allowed,paths,labels=setup(model); m=len(U)
    ki0,kx0,_,_=state_rates(1,1.)(T); ki=np.zeros(m-1); kx=ki.copy(); ki[:4]=ki0; kx[:4]=kx0
    K=np.zeros((m-1,m-1))
    for u,l,lines in paths:
        val=sum(weight*optical_rate(T,a,b) for a,b,weight in lines)
        if l==0: kx[u-1]=val
        else: K[l-1,u-1]=val; K[u-1,l-1]=val*W[l]/W[u]*np.exp((U[u]-U[l])/T)
    # Generic constant effective collision strength, not measured Bi data.
    l,u=1,2; v=8.629e-12/(np.sqrt(T*e/kb)*W[l])*np.exp(-(U[u]-U[l])/T)
    K[l-1,u-1]=v; K[u-1,l-1]=v*W[l]/W[u]*np.exp((U[u]-U[l])/T)
    kd=kx*W[0]/W[1:]*np.exp(U[1:]/T)
    return U[1:],W,kx,kd,ki,K

def closure_extended(T,ne,n,V,k0,adv,wall,incoming,*,Tg,R,model):
    groups,Ua,W,Ar,allowed,paths,labels=setup(model); U,_,kx,kd,ki,K=atomic(T,model)
    pairs=[(u,l) for u,l in zip(*np.where(allowed)) if l==0 or model=='JG2T']
    uu=np.array([u for u,l in pairs]); ll=np.array([l for u,l in pairs]); au=Ar[uu,ll]
    nu=(Ua[uu]-Ua[ll])*e/h; lam=c/nu; dv=nu*np.sqrt(2*kb*Tg/M_BI_ATOM)/c
    width=Ar.sum(axis=1); a=(width[uu]+width[ll])/(4*pi*dv)
    prof=wofz(GRID[None,:]+1j*a[:,None]).real/np.sqrt(pi); coeff=au*lam**2/(8*pi)*2*R*n/dv
    source=np.asarray(incoming)/max(n,1e-100)
    def evaluate(p):
        pfull=np.r_[1-p.sum(),p]; tau=coeff*np.maximum(W[uu]/W[ll]*pfull[ll]-pfull[uu],0.)
        beta=slab_escape(tau[:,None]*prof,prof,GRID); rad=Ar.copy(); rad[uu,ll]=au*beta
        trans=ne*K+rad[1:,1:]; decay=ne*(kd+ki)+adv+wall+rad[1:,0]+trans.sum(axis=1)
        return populations(ne*kx,decay,trans,source),rad,beta,decay,trans
    p=np.zeros(len(U)); p,*_=evaluate(p); scale=np.maximum(p,1e-12)
    sol=root(lambda z:(evaluate(z*scale)[0]-z*scale)/scale,p/scale,options={'xtol':1e-8,'maxfev':100})
    p=sol.x*scale; pf,rad,beta,decay,trans=evaluate(p)
    if np.max(np.abs(pf-p)/np.maximum(p,1e-12))>1e-6 or p.min()<-1e-12 or p.sum()>=1: raise ValueError('Bi CR population closure')
    fg=1-p.sum(); delta=U[None,:]-U[:,None]; rate=k0*fg+p@ki; ionloss=IE_BI*k0*fg+p@(ki*(IE_BI-U))
    exloss=U@(fg*kx-p*kd)+np.sum(p[:,None]*K*delta)
    rad_per=p@(rad[1:,0]*U)-np.sum(p[:,None]*rad[1:,1:]*delta)
    exc_net=ne*exloss; step=U@(ne*p*ki); wall_store=wall*(p@U); adv_store=adv*(p@U); inc=source@U
    err=ne*fg*kx+source-(np.diag(decay)-trans.T)@p
    audit=dict(level_labels=labels[1:],level_energies_eV=U.tolist(),population=p.tolist(),rad_W=e*n*V*rad_per,wall_W=e*n*V*wall_store,adv_W=e*n*V*adv_store,incoming_W=e*n*V*inc,step_W=e*n*V*step,exc_W=e*n*V*exc_net,energy_error_W=e*n*V*(exc_net+inc-step-wall_store-adv_store-rad_per),step_fraction=float((p@ki)/rate),upper_fraction=float(p[4:].sum()),beta_306nm=float(beta[pairs.index((4,0))]),beta_472nm=float(beta[pairs.index((4,1))]) if (4,1) in pairs else 1.,optical_escape_factors=beta.tolist(),optical_lines=[(labels[u],labels[l]) for u,l in pairs],upper_state_ionization_omitted_as_in_Xe=True,estimated_excitation=True,unlisted_transitions_omitted=True)
    return rate,ionloss,exloss,p,err,audit
