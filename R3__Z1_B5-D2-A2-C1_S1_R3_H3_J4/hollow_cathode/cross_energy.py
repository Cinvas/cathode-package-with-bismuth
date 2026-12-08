"""Diagnostic electron energy flux closure; temperature eV, current A."""
import numpy as np
from scipy.special import roots_genlaguerre
from math import log
from .xe_data import reaction_coefficients
X,W=roots_genlaguerre(48,1.5)
def lorentz(f):
    w=W/((1-f)+f*(X/1.5)**(-1.5)); w=w/w.sum()
    m=w@X; return float(m),float(w@((X-m)**2))
def moments(T,ne,nn):
    k=reaction_coefficients(T)
    nu_ei=2.9e-12*ne*(23-.5*log(1e-6*ne/T**3))/T**1.5
    nu_en=nn*k['sigma_en_m2']*k['v_e_m_s']
    f=nu_ei/(nu_ei+nu_en); a,v=lorentz(f)
    return f,a,v
def flux(mode,I,Ti,To,nei,neo,nni,nno,etai,etao,A,L,Lo):
    fi,ai,vi=moments(Ti,nei,nni);fo,ao,vo=moments(To,neo,nno)
    if mode=='H1': a=2.5; ci=co=2.5
    elif mode=='H2': a=2.5+.71*fi;ci=co=2.5
    elif mode=='H3':
        from .shared_balance import h3_flux
        return h3_flux(I,Ti,To,etai,etao,A,L,Lo,fi,fo)
    elif mode=='H0': a=2.5;ci=co=2.5
    else: raise ValueError(mode)
    Q=A*(Ti-To)/(L/(2*ci*Ti/etai)+Lo/(2*co*To/etao))
    if mode in ('H0','H2'): Q=0.
    return a*Ti*I+Q,dict(alpha=a,ei_fraction=fi,ei_fraction_o=fo,lorentz_alpha=ai,lorentz_var=vi,Qcond_W=Q,enthalpy_W=a*Ti*I)
