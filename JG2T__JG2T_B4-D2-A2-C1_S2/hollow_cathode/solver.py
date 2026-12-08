"""Six fixed two-region Xe plasma closures (Gurciullo-derived)."""
from dataclasses import dataclass, asdict
import math
import numpy as np
from scipy.constants import elementary_charge as e, Boltzmann as k_B
from scipy.optimize import root, least_squares
from .core import system
from .temperature_inputs import TEMPERATURE_FIELDS, estimate_emitter_temperature

MODELS = {'JG2T': ('ZJG2T', 'B4', 'D2', 'A2', 'C1', 'S2', 'R3')}
CONFIG_IDS = {'JG2T': 'JG2T/B4+D2+A2+C1/S2'}

@dataclass(frozen=True)
class Inputs:
    discharge_A: float
    mass_flow_mg_s: float
    insert_diameter_m: float
    insert_length_m: float
    orifice_diameter_m: float
    orifice_length_m: float
    emitter_wall_temperature_K: float | None
    orifice_wall_temperature_K: float | None
    emitter_neutral_temperature_K: float | None
    orifice_neutral_temperature_K: float | None
    work_function_eV: float
    richardson_A_m2_K2: float
    material: str = 'BaO-W'
    gas: str = 'Xe'
    discharge_voltage_V: float | None = None
    bi_reservoir_temperature_K: float | None = 1000.
    bi2_neutral_fraction: float | None = None
    bi_viscosity_Pa_s: float | None = None
    bi_ion_neutral_rate_m3_s: float | None = None
    bi_ion_recycling_fraction: float = 1.
    bi_molecular_ion_intact_fraction: float = 1.
    bi_metastable_quench: float = 1.

    def __post_init__(self):
        if self.gas not in ('Xe','Bi'):
            raise ValueError('gas must be Xe or Bi')
        if self.material not in ('BaO-W','LaB6'):
            raise ValueError('material must be BaO-W or LaB6.')
        for k,v in asdict(self).items():
            if k.startswith('bi'): continue
            if k in ('material','gas') or (v is None and (k=='discharge_voltage_V' or k in TEMPERATURE_FIELDS)): continue
            if not isinstance(v,(int,float)) or not math.isfinite(v) or v <= 0:
                raise ValueError(f'{k} must be finite and positive')
        if self.orifice_diameter_m >= self.insert_diameter_m:
            raise ValueError('orifice diameter must be smaller than insert diameter')
        if self.emitter_wall_temperature_K is None:
            object.__setattr__(self, 'emitter_wall_temperature_K', estimate_emitter_temperature(
                self.discharge_A, self.insert_diameter_m, self.insert_length_m,
                self.work_function_eV, self.richardson_A_m2_K2))
        for name, reference in (
            ('orifice_wall_temperature_K', 'emitter_wall_temperature_K'),
            ('emitter_neutral_temperature_K', 'emitter_wall_temperature_K'),
            ('orifice_neutral_temperature_K', 'orifice_wall_temperature_K'),
        ):
            if getattr(self, name) is None:
                object.__setattr__(self, name, getattr(self, reference))
        if self.gas=='Xe' and min(self.emitter_neutral_temperature_K,self.orifice_neutral_temperature_K)<=289.7:
            raise ValueError('Xe viscosity fit requires neutral temperature > 289.7 K')


def build_model(inputs, model, *, sheath_fraction=1.0):
    """Return residual function, bounds, and initial states."""
    if model=='Gurciullo':
        return system(asdict(inputs),'A')
    kin,p,d,a,ce,sh,rad=MODELS[model]
    return system(asdict(inputs),'B',{'B4':'exit_split_viscous','B5':'exit_split_molecular'}[p],1.,radial_blend=1.,radial_mode='coupled',edge_blend=float(rad!='R2'),radiation_mode='four_wall',stepwise_mode=kin,cross_mode='H3',loss_mode='J4',cex_blend=float(ce=='C1'),axial_blend=float(a!='A0'),axial_mode='both' if a=='A2' else 'back',ds_blend=1.,ds_mode={'D2':'aperture','D3':'orifice'}[d],sheath_blend=sheath_fraction*float(sh!='S0'),sheath_mode='boltzmann' if sh=='S1' else 'presheath')


def _attempt(fun, lo, hi, seed, max_nfev):
    n=len(lo)
    def f(z):
        if not np.all(np.isfinite(z)) or np.any(z<lo) or np.any(z>hi): return np.full(n,1e3)
        try:
            with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
                y=fun(z)
            if np.all(np.isfinite(y)):return y
        except (ValueError, ArithmeticError, np.linalg.LinAlgError): pass
        return np.full(n,1e3)
    z=np.clip(np.asarray(seed,dtype=float),lo+1e-9,hi-1e-9)
    r=root(f,z,options={'maxfev':max_nfev,'xtol':1e-9})
    best=r.x; err=float(np.linalg.norm(f(best)))
    if err>=1e-7:
        q=least_squares(f,z,bounds=(lo,hi),max_nfev=max_nfev,ftol=1e-10,xtol=1e-10,gtol=1e-10)
        qerr=float(np.linalg.norm(f(q.x)))
        if qerr<err:best,err=q.x,qerr
    return best,err


def solve(inputs: Inputs, model='JG2T', *, initial_state=None, all_roots=False, max_nfev=160):
    """Find steady roots. A previous state can seed a thermal iteration.

    State: [insert ion fraction, orifice ion fraction, Te_i, Te_o, phi,
    log(reservoir pressure/reference pressure), log(interregion flow/feed flow)].
    Gurciullo uses only the first five entries.
    """
    if inputs.gas=='Bi':
        from .bi_adapter import solve_bi
        r=solve_bi(inputs,model,MODELS[model],initial_state)
        r['configuration']=CONFIG_IDS[model]
        return r
    fun,lo,hi,seeds=build_model(inputs,model)
    seeds=[np.asarray(z) for z in seeds]
    if initial_state is not None:
        z=np.asarray(initial_state,dtype=float)
        if z.shape!=(len(lo),) or not np.all(np.isfinite(z)):raise ValueError(f'initial_state must contain {len(lo)} finite numbers')
        seeds.insert(0,z)
    seeds.extend(np.array(z[:len(lo)]) for z in [(.005,.04,1.,2.,3.,1.,0.),(.03,.15,1.3,2.7,3.5,0.,0.),(.1,.3,2.2,3.8,5.,1.,0.),(.001,.01,.8,1.5,2.,2.,0.),(.2,.2,2.5,3.5,10.,-1.,0.),(.01,.1,1.2,2.5,4.,-1.,0.)])
    roots=[]; attempts=0; best=float('inf')
    def accept(z,err):
        if err>=1e-7:return False
        q=fun(z,True)
        if (model!='Gurciullo' and abs(q['mass_error'])>=1e-6) or q['neutral_exit_fraction']<=0 or q['norm']>=1e-7:return False
        if not any(np.linalg.norm(z-np.asarray(v['state']))<1e-5 for v in roots):
            roots.append(_result(inputs,q))
        return True
    for z in seeds:
        attempts+=1; x,err=_attempt(fun,lo,hi,z,max_nfev);best=min(best,err)
        if accept(x,err) and not all_roots:break
    if not roots and MODELS[model][5]!='S0':
        # Continuation changes only the numerical path, not the accepted endpoint.
        for z in seeds[:4]:
            for b in (0.,.25,.5,.75,1.):
                f,lo,hi,_=build_model(inputs,model,sheath_fraction=b)
                attempts+=1;z,err=_attempt(f,lo,hi,z,max_nfev)
                if err>=1e-7:break
            else:
                best=min(best,err)
                if accept(z,err) and not all_roots:break
    return {'model':model,'configuration':CONFIG_IDS[model],'converged':bool(roots),'attempts':attempts,'best_residual_norm':best,'roots':roots}


def _result(a,q):
    # Partial insert heat estimate, not a closed surface energy balance.
    wf_eff=a.work_function_eV-q['schottky_eV']; cooling=q['Iem']*(wf_eff+2*k_B*a.emitter_wall_temperature_K/e)
    ret_A=q['electron_bomb_insert_W']/(2*q['Te'])
    area={'insert':math.pi*a.insert_diameter_m*a.insert_length_m,
          'plate':math.pi*(a.insert_diameter_m**2-a.orifice_diameter_m**2)/4,
          'orifice':math.pi*a.orifice_diameter_m*a.orifice_length_m}
    surfaces=[]
    for key in area:
        ion=q[f'ion_bomb_{key}_W']; electron=q[f'electron_bomb_{key}_W']; gross=ion+electron
        surfaces.append({'surface':key,'area_m2':area[key],'ion_kinetic_W':ion,'electron_kinetic_W':electron,'gross_kinetic_W':gross,'gross_kinetic_flux_W_m2':gross/area[key],
                         'thermionic_cooling_estimate_W':cooling if key=='insert' else 0.,
                         'return_electron_work_function_estimate_W':ret_A*wf_eff if key=='insert' else None,
                         'partial_insert_heat_estimate_W':gross+ret_A*wf_eff-cooling if key=='insert' else None,
                         'validated_net_heat_W':None})
    gross=sum(s['gross_kinetic_W'] for s in surfaces)
    terminal=None if a.discharge_voltage_V is None else a.discharge_A*a.discharge_voltage_V
    return {'state':[float(v) for v in q['state']],
        'Te_insert_eV':q['Te'],'Te_orifice_eV':q['Te_orifice'],'ne_insert_m3':q['ne'],'ne_orifice_m3':q['ne_orifice'],
        'nn_insert_m3':q['nn_i'],'nn_orifice_m3':q['nn_o'],'insert_total_pressure_proxy_Pa':q['p'],
        'upstream_neutral_pressure_proxy_Pa':q['p_up_neutral'],'orifice_neutral_pressure_proxy_Pa':q['p_o_neutral'],
        'sheath_potential_V':q['phi'],'double_sheath_V':q['double_sheath_V'],'emission_current_A':q['Iem'],
        'effective_work_function_eV':wf_eff,'legacy_internal_power_metric_W':q['P_internal'],
        'insert_Joule_W':q['insert_Joule_W'],'orifice_Joule_W':q['orifice_Joule_W'],
        'gross_kinetic_surface_total_W':gross,'terminal_electrical_power_W':terminal,
        'legacy_metric_exceeds_terminal_power':None if terminal is None else bool(q['P_internal']>terminal),
        'mass_relative_error':q['mass_error'],'neutral_exit_fraction':q['neutral_exit_fraction'],
        'residual_norm':q['norm'],'insert_energy_residual_W':q['insert_energy_residual_W'],'orifice_energy_residual_W':q['orifice_energy_residual_W'],
        'orifice_density_above_insert':bool(q['density_ok']), 'validated_net_heat_available':False,'surfaces':surfaces}
