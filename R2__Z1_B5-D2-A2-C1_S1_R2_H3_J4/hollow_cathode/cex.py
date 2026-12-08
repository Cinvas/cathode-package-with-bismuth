"""Equal-temperature, small-relative-drift Xe+–Xe resonant exchange closure.
Miller fit in laboratory-equivalent energy; sub-eV extrapolation is diagnostic.
"""
from math import sqrt, pi, log, log10
from scipy.special import digamma
from scipy.constants import Boltzmann as kb, elementary_charge as e
SIG0=1e-18

def sigma_miller(E_lab_eV):
    return (87.3-13.6*log10(E_lab_eV))*1e-20

def weighted_sigma(T):
    return (87.3-13.6*(log(2*kb*T/e)+digamma(3))/log(10))*1e-20

def rate(T,M,mode):
    v=sqrt(kb*T/M)
    if mode=='sigma': return weighted_sigma(T)*v
    if mode=='thermal': return SIG0*16/(3*sqrt(pi))*v
    if mode=='full': return weighted_sigma(T)*16/(3*sqrt(pi))*v
    if mode=='base': return SIG0*v
    raise ValueError(mode)

# Almeida et al. (2002), Eq. 31; relative (COM) energy, not lab energy.
import numpy as np
from scipy.special import roots_genlaguerre, polygamma
from functools import lru_cache
_x,_w=roots_genlaguerre(48,2); _w=_w/2

def sigma_almeida(E_com_eV):
    return (9.2-0.6*np.log(E_com_eV))**2*1e-20

@lru_cache(maxsize=256)
def almeida_weighted(T):
    a=9.2-.6*(log(kb*T/e)+digamma(3))
    return (a*a+.36*polygamma(1,3))*1e-20

def drift_kernel(d):
    a=np.sqrt(2*_x)*d
    out=np.ones_like(a)
    q=np.abs(a)>1e-3
    out[q]=3*(a[q]*np.cosh(a[q])-np.sinh(a[q]))/a[q]**3
    out[~q]=1+a[~q]**2/10+a[~q]**4/280
    return np.exp(-d*d/2)*out

legacy_rate=rate

def rate(T,M,mode,u=0.):
    if mode not in ('almeida','miller_drift','almeida_drift'): return legacy_rate(T,M,mode)
    v=sqrt(kb*T/M); norm=16/(3*sqrt(pi))*v
    if mode=='almeida':return norm*almeida_weighted(T)
    d=u/(sqrt(2)*v)
    if d>5: raise ValueError('drift quadrature outside diagnostic range')
    sig=sigma_almeida(kb*T/e*_x) if mode=='almeida_drift' else (87.3-13.6*np.log10(2*kb*T/e*_x))*1e-20
    return norm*float(np.dot(_w,sig*drift_kernel(d)))
