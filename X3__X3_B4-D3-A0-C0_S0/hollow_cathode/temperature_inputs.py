"""Optional initial temperature estimates; not a thermal equilibrium model."""
import math
from scipy.constants import Boltzmann as k_B, elementary_charge as e
from scipy.optimize import brentq

TEMPERATURE_FIELDS = (
    "emitter_wall_temperature_K", "orifice_wall_temperature_K",
    "emitter_neutral_temperature_K", "orifice_neutral_temperature_K",
)


def estimate_emitter_temperature(discharge_A, diameter_m, length_m,
                                 work_function_eV, richardson_A_m2_K2):
    """Solve nominal full-area vacuum emission I_RD = I_d, without Schottky lowering."""
    log_prefactor = (math.log(richardson_A_m2_K2) + math.log(math.pi)
                     + math.log(diameter_m) + math.log(length_m))
    target = math.log(discharge_A)
    barrier_K = work_function_eV * e / k_B
    def residual(T):
        return log_prefactor + 2 * math.log(T) - barrier_K / T - target
    lo, hi = 1.0, 1000.0
    while residual(hi) < 0 and hi < 1e6:
        hi *= 2
    if residual(lo) >= 0 or residual(hi) < 0:
        raise ValueError("Cannot bracket the nominal emission temperature; check physical inputs.")
    return float(brentq(residual, lo, hi))


def temperature_sources(requested):
    methods = {
        "emitter_wall_temperature_K": "nominal_RD_Iem_equals_Id_full_area_no_Schottky",
        "orifice_wall_temperature_K": "equal_to_emitter_wall_assumption",
        "emitter_neutral_temperature_K": "equal_to_emitter_wall_assumption",
        "orifice_neutral_temperature_K": "equal_to_orifice_wall_assumption",
    }
    return {k: methods[k] if requested[k] is None else "prescribed" for k in TEMPERATURE_FIELDS}
