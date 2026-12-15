# Operating conditions
gas = 'Bi'  # Xe or Bi (Bi/Bi2 mixture).
material = 'LaB6'  # BaO-W or LaB6.
discharge_A = 2.0  # Discharge current [A].
mass_flow_mg_s = .48  # Propellant mass flow [mg/s].

# Geometry
insert_diameter_m = .002  # Insert inner diameter [m].
insert_length_m = .01  # Active insert length [m].
orifice_diameter_m = .001  # Orifice diameter [m].
orifice_length_m = .001  # Orifice length [m].

# Temperatures [K]
emitter_wall_temperature_K = 1707.2  # None: estimate from thermionic emission.
orifice_wall_temperature_K = 1707.4  # None: use emitter wall temperature.
emitter_neutral_temperature_K = None  # None: use emitter wall temperature.
orifice_neutral_temperature_K = None  # None: use orifice wall temperature.

# Work function [eV], Richardson coefficient [A/(m^2 K^2)].
work_function_eV, richardson_A_m2_K2 = {
    'BaO-W': (2.0, 1.2e6),
    'LaB6': (2.66, 2.9e5),
}[material]
discharge_voltage_V = None  # Optional terminal voltage [V], for I*U comparison only.

# Bi-only parameters (ignored for Xe).
bi_reservoir_temperature_K = 1000.0  # Reservoir temperature [K] for feed composition.
bi2_neutral_fraction = None  # Inlet Bi2 particle fraction (0-1); None: calculate from reservoir temperature.
bi_viscosity_Pa_s = None  # Dynamic viscosity [Pa s]; None: calculate automatically.
bi_ion_neutral_rate_m3_s = None  # Ion-neutral momentum transfer rate [m^3/s]; None: calculate automatically.

# Wall-interaction coefficients (0-1).
# Fraction of wall ions returned as neutrals: 0 = all retained; 1 = all recycled.
bi_ion_recycling_fraction = 1.0

# Fraction of recycled Bi2+ ions returned as intact Bi2:
# 0 = all dissociate into two Bi atoms; 1 = all remain Bi2.
bi_molecular_ion_intact_fraction = 1.0

# Probability of excited-state deactivation at the wall:
# 0 = no quenching; 1 = complete quenching.
bi_metastable_quench = 1.0
