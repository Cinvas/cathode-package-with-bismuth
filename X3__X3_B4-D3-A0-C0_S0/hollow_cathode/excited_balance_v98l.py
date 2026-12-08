"""Species-independent excited state balance; generalized from metastable.py."""
import numpy as np
from scipy.constants import elementary_charge as e
def closure(T,ne,n,V,k0,ex0,advout_Hz,quench_Hz,incoming_m3_s,rate, *, levels, ionization_eV, radiative_ground, radiative_between):
    ki,kx,kd,extra=rate(T); Uloc=np.asarray(levels); den=ne*(kd+ki)+advout_Hz+quench_Hz
    A=np.asarray(radiative_between); Ag=np.asarray(radiative_ground)
    den=den+Ag+A.sum(axis=1)
    M=np.diag(den)-A.T
    source=np.asarray(incoming_m3_s)/max(n,1e-100)
    a=np.linalg.solve(M,ne*kx); b=np.linalg.solve(M,source)
    fg=(1-b.sum())/(1+a.sum()); f=a*fg+b
    if fg<0:raise ValueError('Excited-state closure outside nonnegative domain')
    # Only the electron kinetic energy deficit is charged at each collision.
    # Excitation/deexcitation and lower excited-state ionization thresholds avoid double counting.
    K=fg*k0+f@ki
    ionloss=fg*k0*(ionization_eV+extra[0])+f@(ki*(ionization_eV-Uloc+extra[1:]))
    exloss=fg*ex0+Uloc@(fg*kx-f*kd)
    # Conditional per-neutral excited-state residual, s^-1
    err=ne*fg*kx+source-M@f
    rad_per= f@(Ag*Uloc)+np.sum(f[:,None]*A*(Uloc[:,None]-Uloc[None,:]))
    exc_net=Uloc@(ne*(fg*kx-f*kd))
    step_store=Uloc@(ne*f*ki)
    wall_store=quench_Hz*(f@Uloc); adv_store=advout_Hz*(f@Uloc); incoming_store=source@Uloc
    audit=dict(excited_ion_energy_W=e*n*V*ne*(fg*k0*extra[0]+f@(ki*extra[1:])),rad_W=e*n*V*rad_per,wall_W=e*n*V*wall_store,adv_W=e*n*V*adv_store,incoming_W=e*n*V*incoming_store,step_W=e*n*V*step_store,exc_W=e*n*V*exc_net,energy_error_W=e*n*V*(exc_net+incoming_store-step_store-wall_store-adv_store-rad_per),step_fraction=float((f@ki)/K),min_collision_Hz=float(min(ne*(kd+ki))),max_rad_Hz=float(max(Ag+A.sum(axis=1))))
    return K,ionloss,exloss,f,err,audit
