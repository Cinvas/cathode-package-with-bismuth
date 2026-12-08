"""Species-independent closures inherited from the validated Xe parent.
Number fluxes are particles/s; ion currents may be scalar or species vectors.
No propellant-specific rate, mass, viscosity or atomic data are defined here.
"""
from math import sqrt, pi, exp
from scipy.constants import elementary_charge as e, electron_mass as me, Boltzmann as kb, epsilon_0 as eps0, Avogadro
from scipy.special import j0,j1
from scipy.optimize import brentq
from .transition import speed

def insert_pressure(po,Fio,mu,T,L,R):
    # Original Gurciullo mixed-unit correlation, retained for parent parity.
    Q=Fio/Avogadro*22413.96954*60
    torr=133.32236842105263
    return torr*sqrt((po/torr)**2+.78*Q*(10*mu)*(T/289.7)*(100*L)/(200*R)**4)

def pressure_profile(W,gamma,mode):
    if mode=='B5': return .5
    if mode=='B4':
        b=W/sqrt(2*pi*gamma)
        return (2/3)*(1+b+b*b)/(1+b)
    raise ValueError(mode)

def radial_eigenmode(R,D,cs):
    B=.606*cs*R/D
    x=brentq(lambda x:x*j1(x)-B*j0(x),0.,2.404825557695773,xtol=1e-12)
    return D*x*x/(2*R),x

def axial_factors(a,b,mode):
    if mode=='back':return (1+b/6)/(1+a/3),1.
    if mode=='both':
        det=1+(a+b)/3+a*b/12
        return (1+b/2)/det,(1+a/2)/det
    raise ValueError(mode)

def sheath_factor(phi,Te,mode,blend=1.):
    x=phi/Te; E2=2*sqrt(1+2*phi/Te)-4
    if mode=='boltzmann': target=2*(sqrt(1+2*x)-2+exp(-x))
    elif mode=='presheath':
        xs=max(0.,x-.5); target=2*exp(-.5)*(sqrt(1+2*xs)-2+exp(-xs))
    else: raise ValueError(mode)
    return (1-blend)*E2+blend*target

def double_sheath(Icross,Te,ne,A):
    return (9*Icross*Te/(7.5*A*ne*e)*sqrt(me/(2*e)))**(2/3)

def current_residual(Id,Iem,il,ip,iu,ol,eli,epi,elo):
    return (Id-(iu+Iem+il-eli+ip-epi+ol-elo))/Id

def ion_requirements(il,ip,iu,ol,oi,oe):
    return (il+ip+iu-oi)/e,(ol+oi+oe)/e

def energy_terms(PiJ,PoJ,oi,Teo,Vds,Iem,tw,phi,Ei,Xi,il,ip,Tei,eli,epi,iu,ti,H,Eo,Xo,eout,oe,to,ol,elo,ein,Quse=0.,wall_i=1.,wall_e=1.,exit_e=1.):
    # Exact parent balance order, using summed currents for multi-species gas.
    in_i=Quse+PiJ+oi*(Teo/2+Vds)+Iem*(2*tw+phi)
    out_i=Ei+Xi+wall_i*(il+ip)*(Tei/2+phi)+wall_e*(eli+epi)*2*Tei+iu*2*ti+H
    in_o=PoJ+H+ein*Vds
    out_o=Quse+Eo+Xo+eout*2.5*Teo*exit_e+oe*2*to+oi*.5*Teo+ol*(Teo/2+phi)+elo*2*Teo
    return in_i,out_i,in_o,out_o

def neutral_outlet(mean_flow,net_neutral_source,factor=1.):
    return mean_flow+factor*.5*net_neutral_source

def joule_insert(eta,R,L,I):
    return eta*R/(4/3*pi*R*L)*I**2

def h3_flux(I,Ti,To,etai,etao,A,L,Lo,fi,fo):
    from .cross_energy import lorentz
    ai,vi=lorentz(fi); ao,vo=lorentz(fo)
    Q=A*(Ti-To)/(L/(2*vi*Ti/etai)+Lo/(2*vo*To/etao))
    return ai*Ti*I+Q,dict(alpha=ai,ei_fraction=fi,ei_fraction_o=fo,lorentz_alpha=ai,lorentz_var=vi,Qcond_W=Q,enthalpy_W=ai*Ti*I)

def elastic_exchange(ne,Te,Tg,V,nu_mass_en,nu_mass_ei):
    return 3*me*ne*V*e*(Te-kb*Tg/e)*(nu_mass_en+nu_mass_ei)


def slab_escape(tau,profile,x,threshold=1e-8):
    """Uniform slab, profile-averaged escape probability (same parent kernel)."""
    import numpy as np
    from scipy.special import expn
    from scipy.integrate import trapezoid
    b=np.ones_like(tau); mask=tau>threshold
    b[mask]=(.5-expn(3,tau[mask]))/tau[mask]
    return trapezoid(profile*b,x,axis=-1)/trapezoid(profile,x,axis=-1)
