"""Conditional Bi+–Bi resonant charge-exchange estimate, not experimental mobility.
Sakabe & Izawa (1992), doi:10.1103/PhysRevA.45.2086; erratum doi:10.1103/PhysRevA.46.1704.
Formula as reproduced in NASA NTRS 20170001565, Eq. 9, p. 5
(https://ntrs.nasa.gov/citations/20170001565). Velocity in cm/s, sigma in cm².
Used for bismuth in IEPC-2005-045, p. 12 (https://electricrocket.org/IEPC/045.pdf).
No primary Bi low-energy measurements; cross pairs and Bi2+ remain a viscosity proxy.
"""
from math import sqrt,log,log10
from scipy.constants import Boltzmann as kb
from scipy.special import digamma
from .bismuth import M_BI_ATOM,IE_BI
T_REF_K=1000. # fixed reference for constant-cross-section C0; assumption, not fitted

def atomic_sigma(T):
    # Same weighted-cross-section average as parent C1: x² exp(-x)/2,
    # relative speed g = sqrt(4 kBT x / m), characteristic velocity in C0/C1 unchanged.
    logv=(log(100*sqrt(4*kb*T/M_BI_ATOM))+.5*digamma(3))/log(10)
    return (1.81e-14-2.12e-15*logv)*(IE_BI/13.6)**(-1.5)*1e-4

def atomic_rate(T,mode):
    if mode not in ('C0','C1'): raise ValueError(mode)
    sig=atomic_sigma(T if mode=='C1' else T_REF_K)
    if sig<=0:raise ValueError('Nonpositive Bi resonant exchange estimate')
    return sig*sqrt(kb*T/M_BI_ATOM)
