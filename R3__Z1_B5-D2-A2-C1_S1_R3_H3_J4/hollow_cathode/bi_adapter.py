"""Adapt explicit Bi/Bi2 balances to selected fixed 0D closure; research prototype."""
from math import sqrt,isfinite
from .bi_physics.neutral_balance import NeutralBalanceInputs, solve_neutral_balance
from .bi_physics.vapor import onischuk_saturated_vapor,schins_vapor_viscosity

def solve_bi(a, model, configuration, initial_state=None):
    _,pressure,ds,axial,cex,sheath,rad=configuration
    x=a.bi2_neutral_fraction
    if x is None:
        if a.bi_reservoir_temperature_K is None: raise ValueError('Specify Bi2 feed fraction or reservoir temperature.')
        sat=onischuk_saturated_vapor(a.bi_reservoir_temperature_K)
        ratio=sat['Bi2_to_Bi_ratio']/sqrt(2)
        x=ratio/(1+ratio)
    if not isfinite(x) or not 0<x<1: raise ValueError('Bi2 feed number fraction must be in (0,1).')
    if a.bi_viscosity_Pa_s is not None and not (isfinite(a.bi_viscosity_Pa_s) and a.bi_viscosity_Pa_s>0): raise ValueError('Bi viscosity must be positive.')
    gamma=(5+2*x)/(3+2*x)
    mi=a.bi_viscosity_Pa_s or schins_vapor_viscosity(a.emitter_neutral_temperature_K)
    mo=a.bi_viscosity_Pa_s or schins_vapor_viscosity(a.orifice_neutral_temperature_K)
    b=NeutralBalanceInputs(discharge_A=a.discharge_A,mass_flow_mg_s=a.mass_flow_mg_s,insert_diameter_m=a.insert_diameter_m,insert_length_m=a.insert_length_m,orifice_diameter_m=a.orifice_diameter_m,orifice_length_m=a.orifice_length_m,wall_temperature_K=a.emitter_wall_temperature_K,orifice_wall_temperature_K=a.orifice_wall_temperature_K,emitter_neutral_temperature_K=a.emitter_neutral_temperature_K,orifice_neutral_temperature_K=a.orifice_neutral_temperature_K,work_function_eV=a.work_function_eV,richardson_A_m2_K2=a.richardson_A_m2_K2,bi2_neutral_fraction=x,viscosity_Pa_s=mi,orifice_viscosity_Pa_s=mo,gamma=gamma,ion_recycling_fraction=a.bi_ion_recycling_fraction,molecular_ion_intact_fraction=a.bi_molecular_ion_intact_fraction,metastable_quench=a.bi_metastable_quench,ion_neutral_rate_m3_s=a.bi_ion_neutral_rate_m3_s)
    try:
        r=solve_neutral_balance(b,configuration=(model,pressure,ds,axial!='A0',sheath,rad!='R2',cex),initial_state=initial_state)
    except RuntimeError as err:
        return {'model':model,'gas':'Bi','converged':False,'roots':[],'reason':str(err)}
    r['resolved_bi_inputs']={'inlet_Bi2_number_fraction':x,'gamma':gamma,'insert_viscosity_Pa_s':mi,'orifice_viscosity_Pa_s':mo,'ion_neutral_rate_m3_s':a.bi_ion_neutral_rate_m3_s,'reservoir_temperature_K':a.bi_reservoir_temperature_K,'ion_recycling_fraction':a.bi_ion_recycling_fraction,'molecular_ion_intact_fraction':a.bi_molecular_ion_intact_fraction,'metastable_quench':a.bi_metastable_quench}
    surfaces=[{'surface':{'insert_lateral':'insert','orifice_plate':'plate','orifice_lateral':'orifice'}[v['surface']], 'area_m2':v['area_m2'],'ion_kinetic_W':v['ion_power_W'],'electron_kinetic_W':v['electron_power_W'],'gross_kinetic_W':v['bombardment_power_W'],'gross_kinetic_flux_W_m2':v['bombardment_flux_W_m2'],'validated_net_heat_W':None} for v in r['surface_loads']]
    q=dict(state=r['solver_state'],Te_insert_eV=r['Te_in_eV'],Te_orifice_eV=r['Te_o_eV'],ne_insert_m3=r['insert_ne_m3'],ne_orifice_m3=r['orifice_ne_m3'],legacy_internal_power_metric_W=r['internal_power_W'],internal_voltage_proxy_V=r['internal_discharge_voltage_V'],gross_kinetic_surface_total_W=r['gross_bombardment_W'],residual_norm=r['normalized_residual_norm'],mass_relative_error=r['nuclei_relative_error'],orifice_density_above_insert=r['double_sheath_density_condition_ok'],validated_net_heat_available=False,surfaces=surfaces,bi_details=r,terminal_electrical_power_W=None if a.discharge_voltage_V is None else a.discharge_A*a.discharge_voltage_V)
    return {'model':model,'gas':'Bi','converged':True,'roots':[q], 'bi_port_status':'shared current/energy/transport operators; Z3/JG2T CR topology extended; Bi rates estimated; molecular momentum approximate','density_ordering_diagnostic_ok':q['orifice_density_above_insert'], 'bi_full_configuration_equivalent':False, 'bi_missing_physics':['measured Bi-specific low and upper-state electron impact rates','complete optical branching and additional Bi states','Bi2 and cross-pair ion momentum','neutral direct dissociation and condensation','independent experimental validation']}
