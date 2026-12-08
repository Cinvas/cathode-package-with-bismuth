"""Independent diagnostic energy closures; no fitting."""
from scipy.constants import e, electron_mass as me, Boltzmann as kb, h,c
from math import log
from .xe_data import M_XE_ATOM as M, reaction_coefficients
FINE_EV=h*c*10537.01*100/e

def elastic(ne,nn,Te,Tg,V):
    k=reaction_coefficients(Te)
    ven=nn*k['sigma_en_m2']*k['v_e_m_s']
    vei=2.9e-12*ne*(23-.5*log(1e-6*ne/Te**3))/Te**1.5
    pref=3*me/M*ne*V*e*(Te-kb*Tg/e)
    return pref*ven,pref*vei

def additions(mode,b,zone,gen,ewall,phi):
    en,ei=elastic(*zone)
    f=e*gen*FINE_EV
    return dict(elastic_en_W=en,elastic_ei_W=ei,fine_upper_W=f,wall_edge_extra_W=ewall*phi,added_W=b*{'J0':0.,'J1':en,'J2':ei,'J3':f,'J4':en+ei,'W1':ewall*phi}[mode])
