"""Conditional four-state Bi I closure; NOT a validated full collisional-radiative model.
Santos & Parente 2008 Table 2 and 9; Williams et al. 1975 Table 1.
Term-level ionization data applied to resolved J levels with uncertain threshold bridges.
Included forbidden radiative transitions and the 4.04 eV resonance level; no electron-impact excited-excited transitions, resonance-state ionization or higher-state kinetics. Electron-impact
reverse excitation follows detailed balance. All supplied/recycled atoms enter ground state.
"""
import numpy as np
from scipy.integrate import trapezoid
from scipy.constants import elementary_charge as e,electron_mass as me
from .theoretical import estimated_atomic_excitation_tables
from functools import lru_cache
Esrc=[6,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40,50,60,70,80,90,100,120,140,160,180,200]
D=[.217,1.271,2.095,3.056,3.975,4.796,5.370,5.831,6.197,6.485,6.713,6.884,7.014,7.103,7.162,7.211,7.247,7.284,7.332,7.229,7.051,6.842,6.621,6.401,5.988,5.618,5.291,4.999,4.714]
Q=[7.871,10.861,13.089,14.445,15.805,16.683,17.147,17.427,17.579,17.627,17.609,17.534,17.415,17.250,17.063,16.880,16.698,16.517,15.577,14.728,13.932,13.202,12.538,11.937,10.899,10.041,9.319,8.701,8.172]
U=np.array([1.42,1.92,2.69,4.04]); g=np.array([4.,6.,2.,2.]); thresholds=np.array([5.87,5.37,4.60]);
@lru_cache(maxsize=8)
def state_rates(forbidden_power,threshold_power):
    Uloc=U; gloc=g; thloc=thresholds; valslist=[D,D,Q]
    ex=estimated_atomic_excitation_tables(forbidden_power=forbidden_power,threshold_power=threshold_power)
    E=np.unique(np.r_[np.arange(0,200.001,.02),thloc,Uloc,Esrc]); T=np.linspace(.41,4.99,459)
    w=E[None,:]/T[:,None]**2*np.exp(-E[None,:]/T[:,None])*np.sqrt(8*e*T[:,None]/(np.pi*me))
    uc=np.array([(4*U[0]+6*U[1])/10]*2+[(2*U[2]+4*(33164.805/8065.544005))/6])
    S=np.array([np.interp(E+u-c,[7.2855-c,*Esrc],[0,*[v*1e-20 for v in vals]],left=0,right=0) for u,c,vals in zip(Uloc,uc,valslist)]+[np.zeros_like(E)])
    X=np.array([np.interp(E,r['energy_eV'],r['sigma_m2'],left=0,right=0) for r in ex]);
    ki=np.array([trapezoid(w*s,E,axis=1) for s in S]); kx=np.array([trapezoid(w*s,E,axis=1) for s in X]); kd=kx*(4/gloc[:,None])*np.exp(Uloc[:,None]/T[None,:]);
    loss=np.zeros((1+len(Uloc),len(T)))
    def get(t):return tuple(np.array([np.interp(t,T,s) for s in k]) for k in (ki,kx,kd,loss))
    return get

# Garstang (1964), Table 20, M1+E2; A[from,to].
# NIST Bi I persistent lines, 3067.700 and 4722.527 angstrom (air).
# https://physics.nist.gov/PhysRefData/Handbook/Tables/bismuthtable3.htm
# Only two tabulated decay channels of the 4.04 eV level are included.
A_GROUND=np.array([31.21,8.,61.2,1.67e8])
A_META=np.array([[0.,0.,0.,0.],[.4004,0.,0.,0.],[1.71,.05,0.,0.],[9.4e6,0.,0.,0.]])
from scipy.constants import c,h,Boltzmann as kb,pi
from scipy.special import wofz
from scipy.optimize import brentq
from ..shared_balance import slab_escape
from ..state_balance import populations
from .bismuth import M_BI_ATOM

# Same Voigt, natural + Doppler and slab escape treatment as the Xe parent.
GRID=np.r_[np.linspace(0,8,121),np.geomspace(8.01,1e6,160)]
GRID_EXC=np.r_[np.linspace(0,7,51),np.geomspace(7.01,1e4,55)]

def escape_line(A,delta_U,gu,gl,Tg,R,nlower,nupper=0.,excited=False):
    nu=delta_U*e/h; lam=c/nu; dv=nu*np.sqrt(2*kb*Tg/M_BI_ATOM)/c
    # Known decay width only; unlisted branches, pressure and Stark widths omitted.
    width=(A_GROUND[3]+A_META[3].sum())/(4*pi*dv)
    grid=GRID_EXC if excited else GRID
    prof=wofz(grid+1j*width).real/np.sqrt(pi)
    scale=A*lam**2/(8*pi)*max((gu/gl)*nlower-nupper,0.)*2*R/dv
    return float(slab_escape(scale*prof,prof,grid,1e-7 if excited else 1e-8))

def closure(T,ne,n,V,k0,ex0,advout_Hz,quench_Hz,incoming_m3_s,rate,*,Tg,R,trap_excited=False):
    ki,kx,kd,extra=rate(T)
    # 4.04 eV is represented explicitly: no duplicate prompt excitation loss.
    Ag=A_GROUND.copy(); A=A_META.copy()
    beta_ground=escape_line(Ag[3],U[3],g[3],4.,Tg,R,n)
    Ag[3]*=beta_ground
    source=np.asarray(incoming_m3_s)/max(n,1e-100)
    def evaluate(beta):
        A[3,0]=A_META[3,0]*beta
        den=ne*(kd+ki)+advout_Hz+quench_Hz+Ag+A.sum(axis=1)
        f=populations(ne*kx,den,A,source)
        return f,den
    # JG2T uses self-consistent reabsorption of the supported excited-state line.
    # This is visible radiation in Bi, not an Xe 6p->6s infrared line.
    def target(beta):
        p,_=evaluate(beta)
        return escape_line(A_META[3,0],U[3]-U[0],g[3],g[0],Tg,R,n*p[0],n*p[3],True)
    beta_exc=brentq(lambda b:target(b)-b,0.,1.,xtol=1e-9) if trap_excited else 1.
    f,den=evaluate(beta_exc); fg=1-f.sum()
    if fg<0 or min(f)<-1e-12:raise ValueError('Excited-state closure outside nonnegative domain')
    M=np.diag(den)-A.T
    K=fg*k0+f@ki
    ionloss=fg*k0*(7.2855+extra[0])+f@(ki*(7.2855-U+extra[1:]))
    exloss=U@(fg*kx-f*kd)
    err=ne*fg*kx+source-M@f
    rad_per=f@(Ag*U)+np.sum(f[:,None]*A*(U[:,None]-U[None,:]))
    exc_net=U@(ne*(fg*kx-f*kd)); step_store=U@(ne*f*ki)
    wall_store=quench_Hz*(f@U); adv_store=advout_Hz*(f@U); incoming_store=source@U
    audit=dict(excited_ion_energy_W=e*n*V*ne*(fg*k0*extra[0]+f@(ki*extra[1:])),rad_W=e*n*V*rad_per,wall_W=e*n*V*wall_store,adv_W=e*n*V*adv_store,incoming_W=e*n*V*incoming_store,step_W=e*n*V*step_store,exc_W=e*n*V*exc_net,energy_error_W=e*n*V*(exc_net+incoming_store-step_store-wall_store-adv_store-rad_per),step_fraction=float((f@ki)/K),beta_306nm=beta_ground,beta_472nm=beta_exc,missing_resonance_ionization=True,missing_upper_state_kinetics=True)
    return K,ionloss,exloss,f,err,audit
