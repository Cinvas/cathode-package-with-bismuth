"""Insert-only four-state CR closure, using archived provisional Zhou rates.
No cathode-data calibration. Y0 = ground depletion/consistent volumetric energy;
Y1 = add metastable stepwise ionization; Y2 = Y1 + archived Blagoev excitation patch.
"""
import numpy as np
from scipy.constants import e, Boltzmann as kb, pi
from .radiation import U,G,A,M,escape,viscosity_xe_Pa_s,xm
from .blagoev_rates import rate as blagoev_rate

def balance(ne,n,Te,Tw,R,L,V,Fio,k0,mode):
    ts,r=xm.table(); kx=np.array([np.interp(Te,ts,row) for row in r[:4]])
    if mode=='Y2': kx[0]=blagoev_rate(Te)
    kd=kx/G*np.exp(U/Te)
    ki=np.zeros(4)
    if mode in ('Y1','Y2'): ki[:2]=xm.state_rates(Te)[0]
    beta,tau=escape(n,Tw,R); rad=np.r_[0.,0.,A*beta]
    adv=Fio/(n*V); D=viscosity_xe_Pa_s(Tw)/(M*n); v=np.sqrt(8*kb*Tw/(pi*M)); diff=D*(2.4048255577/R)**2; ballistic=v/(2*R)
    wall=1/(1/diff+1/ballistic); other=adv+wall
    decay=ne*(kd+ki)+rad+other
    ratio=ne*kx/decay; fg=1/(1+ratio.sum()); pop=fg*ratio
    scale=e*n*V
    gen=n*V*ne*(fg*k0+pop@ki); direct=n*V*ne*fg*k0; step=n*V*ne*(pop@ki)
    qion=scale*ne*(fg*k0*xm.IE+pop@(ki*(xm.IE-U)))
    qexc=scale*ne*(U@(fg*kx-pop*kd)); qrad=scale*(U@(pop*rad)); qwall=scale*wall*(pop@U); qadv=scale*adv*(pop@U); qstep=scale*ne*(U@(pop*ki))
    return dict(gen_s=gen,direct_s=direct,step_s=step,step_fraction=step/gen,ion_W=qion,net_W=qexc,rad_W=qrad,wall_W=qwall,adv_W=qadv,step_store_W=qstep,energy_error_W=qexc-qrad-qwall-qadv-qstep,total_energy_error_W=qion+qexc-e*xm.IE*gen-qrad-qwall-qadv,fg=fg,excited_fraction=pop.sum(),pop_1s5=pop[0],pop_1s3=pop[1],beta147=beta[0],beta130=beta[1],tau147=tau[0],tau130=tau[1])
