"""Xe excitation data, Maxwellian rates. Provisional stepwise rates from Fig. 1 of Zhou et al., IEPC 2024 (Zhou24b.pdf).
Excitation: Bhardwaj et al., doi:10.1098/rspa.2015.0727, Eqs. 3.3–3.5, Table 3.
Stepwise ionization: approximate visual reading of log plot, NOT original cross-section tables.
Ground ionization and momentum transfer retain Gurciullo source fits.
"""
import numpy as np
from scipy.constants import elementary_charge as e,electron_mass as me,physical_constants,c
from scipy.integrate import trapezoid
from functools import lru_cache
U=np.array([8.315,9.447]); G=np.array([5.,1.]); IE=12.13
A_GROUND=np.zeros(2); A_META=np.zeros((2,2))
# Temperature (eV), approximate log10 rates (m3/s) read from plotted curves.
T_STEP=np.array([.41,.5,.7,1.,1.5,2.,3.,4.,5.])
LOG_STEP=np.array([[-17.0,-16.2,-15.1,-14.35,-13.85,-13.60,-13.30,-13.14,-13.04],[-15.4,-14.85,-14.0,-13.46,-13.08,-12.95,-12.72,-12.57,-12.54]])
# thresholds, F, c_j, optically allowed. Separate metastables from prompt radiative channels.
LEVELS=[(8.315,53.7,2,False),(9.447,27.,2,False),(8.437,.26,0,True),(9.570,.19,0,True),(9.580,2.57,1,False),(9.706,4.89,1,False),(9.809,2.54,1,False),(9.917,.01,0,True),(10.11,20.,1,False),(10.40,.395,0,True),(10.59,.097,0,True),(11.,5.,1,False),(11.7,.689,0,True)]
@lru_cache(maxsize=1)
def table():
    E=np.unique(np.r_[np.arange(.001,200.001,.025),[r[0] for r in LEVELS]])
    T=np.linspace(.41,4.99,459)
    a0=physical_constants['Bohr radius'][0]; R=physical_constants['Rydberg constant times hc in eV'][0]
    rest=me*c*c/e; b2=1-(1+E/rest)**-2; Erel=rest*b2
    w=np.sqrt(8*e*T[:,None]/(np.pi*me))*E[None,:]/T[:,None]**2*np.exp(-E[None,:]/T[:,None])
    rates=[]
    for W,F,p,allowed in LEVELS:
        modifier=np.maximum(1-2*W/Erel,0)/Erel**p
        if allowed:
            cs=8*np.pi*a0*a0*R*R/Erel*F/W*(np.log(Erel/(1-b2)/(2*W))-b2)
        else:cs=8*np.pi*a0*a0*R/Erel*F
        cs=np.where(E>=W,np.maximum(cs,0)*modifier,0)
        rates.append(trapezoid(w*cs,E,axis=1))
    return T,np.array(rates)

def state_rates(T):
    ts,r=table(); kx=np.array([np.interp(T,ts,x) for x in r[:2]])
    kd=kx/G*np.exp(U/T)
    ki=10**np.array([np.interp(np.log(T),np.log(T_STEP),x) for x in LOG_STEP])
    return ki,kx,kd,np.zeros(3)

def prompt_loss(T):
    ts,r=table();return sum(W*np.interp(T,ts,row) for (W,*_),row in zip(LEVELS[2:],r[2:]))
