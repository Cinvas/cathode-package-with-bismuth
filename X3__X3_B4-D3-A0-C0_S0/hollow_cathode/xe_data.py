"""Xe material/reaction data from Gurciullo (2020), equations 7, 18, 25, 26."""
from math import sqrt,pi,exp
from scipy.constants import elementary_charge as qe,electron_mass as me,Avogadro
M_XE_ATOM=0.131293/Avogadro

def reaction_coefficients(Te_eV):
    """Source Eqs. 18, 25, 26; Te_eV [eV].
    Return electron speed [m/s], cross sections [m²], rates [m³/s].
    Equation (18) stated validity Te < 5 eV; E/N fit not for Te <= 0.4.
    """
    if not (0.41 <= Te_eV < 5.0):
        raise ValueError('Te_eV outside supported source fits 0.41 <= Te < 5 eV')
    ve = sqrt(8*qe*Te_eV/(pi*me))
    sigma_ion = 1e-20*(3.97+0.643*Te_eV-0.0368*Te_eV**2)*exp(-12.127/Te_eV)
    sigma_exc = 1.93e-19*exp(-11.6/Te_eV)/sqrt(Te_eV)
    sigma_en = 6.6e-19*((Te_eV/4)-0.1)/(1+(Te_eV/4)**1.6)
    return {"v_e_m_s":ve, "sigma_ion_m2":sigma_ion,"sigma_exc_m2":sigma_exc,
            "sigma_en_m2":sigma_en,"K_ion_m3_s":sigma_ion*ve,
            "K_exc_m3_s":sigma_exc*ve}


def viscosity_xe_Pa_s(temperature_K):
    """Return Xe dynamic viscosity [Pa s] for temperature [K] above 289.7 K."""
    Tr=temperature_K/289.7
    if Tr<=1:
        raise ValueError('Source viscosity Eq.(7) explicitly applies only for Tr > 1')
    return 2.3e-5*Tr**(0.71+0.29/Tr)


