# Fixed Xe / Bi-Bi2 two-region 0D research configuration

Run `python -m pip install -r requirements.txt` then `python run.py`. Set `gas = 'Xe'` or `'Bi'` in `inputs.py`. The Xe and Bi equations call `shared_balance.py` for pressure, radial/axial loss factors, sheath, double sheath, current, ion and electron energy balances, H3, and net-source outlet correction. Xe equations are retained algebraically; Bi adds species-wise conservation only where necessary. The parent configuration identity is unchanged. Bi X3/R2/R3 retain four lower excited states and their previous rate estimates. Z3 now adds three upper-state groups (six NIST Bi I levels lumped in neighbouring pairs), lower-state mixing, optical ground excitation, and cascade branches. JG2T resolves the six upper levels individually, adds optical excitation from populated lower levels, and solves self-consistent reabsorption of available excited-state lines. Radiative rates and level energies are from NIST Bi I Handbook with eight additional branching-based rates from Luo et al. (1995) and Alonso-Medina et al. (2008); missing electron-impact rates use an explicitly provisional van Regemorter-type estimate. No Xe-specific collision data are used for Bi. Higher-state ionization is omitted in both selected Xe variants and their Bi analogues; the Bi reaction data remain incomplete. C0/C1 retain the atomic Bi resonant-exchange estimate; molecular and unlike-pair momentum transfer remain viscosity proxies. See REFERENCES.md and BI_SOURCE_PHYSICS.md. The Bi analogues are not experimentally validated.

## Bi-only inputs

| Parameter | Meaning |
|---|---|
| `bi_reservoir_temperature_K` | Reservoir K, not emitter temperature; only sets inlet composition when fraction is None. Onischuk range 544.5–1100 K. |
| `bi2_neutral_fraction` | Feed particle-number fraction of Bi2 (0–1); None assumes ideal effusive feed. |
| `bi_viscosity_Pa_s` | Vapor viscosity, Pa s; None uses theoretical Schins estimate at each neutral temperature. |
| `bi_ion_neutral_rate_m3_s` | Effective ion-neutral momentum rate, m³/s; None uses a Bi atomic resonant-exchange estimate and a viscosity proxy for the other collision pairs. |
| `bi_ion_recycling_fraction` | Wall recycling fraction, 0–1. |
| `bi_molecular_ion_intact_fraction` | Intact fraction of recycled Bi2 ions, 0–1. |
| `bi_metastable_quench` | Probability of atomic excited-state quenching at wall, 0–1. |

The Bi example uses Cai et al. (2025) geometry, 2 A, 0.48 mg/s, 1800 K emitter, and nominal LaB6 emission parameters (constant work function and effective Richardson coefficient). It is a geometry/operating-point test, not a reproduction of Cai emission assumptions. Reservoir T, orifice wall and gas temperatures, recycling, viscosity and momentum rate are assumptions, not Cai measurements. No fitting to Cai. Cai uses a temperature-dependent work function and does not specify a Richardson coefficient; the present example uses the nominal constant values in inputs.py. The Bi branch uses the same archived Gurciullo pressure correlation, B4/B5 profile and uniform net-source correction as Xe, with Bi mixture properties. Varoutis data describe a single hard-sphere gas, not a validated Bi mixture. Excited states are resolved in the insert only; advected excitation energy is not deposited or resolved in the orifice. No neutral direct dissociation, condensation, association, multiply charged ions or complete Bi CR data set. Mathematical convergence and density ordering do not establish physical validity. Internal voltage is not measured keeper voltage; gross surface bombardment is not net heat. See `BI_SOURCE_PHYSICS.md` for inherited atomic/molecular data and limitations; its original solver geometry/transport descriptions refer to V7, not this port.

## Existing Xe documentation (Xe branch only)

# X3/B4+D3+A0+C0/S0 — independent Xe hollow cathode model

Fixed seven-variable optimized two-region closure. No model selection required.

## Run

Python 3.10+; from this folder:

```bash
python -m pip install -r requirements.txt
python run.py
```

Edit `inputs.py`; no spreadsheet or CSV input is required. Each directory is self-contained.

## Input definitions

| Parameter | Unit | Meaning and purpose |
|---|---|---|
| `gas` | — | Working gas; only Xe implemented. |
| `material` | — | Emitter material: BaO-W or LaB6. Automatically selects the nominal emission parameter pair in inputs.py. |
| `discharge_A` | A | Total discharge current in the current balance. |
| `mass_flow_mg_s` | mg/s | Xenon feed mass flow; determines neutral throughput and particle balance. |
| `insert_diameter_m` | m | Internal emitter diameter; sets volume, wall area and diffusion length. |
| `insert_length_m` | m | Active physical insert length; sets volume, area and resistance geometry. |
| `orifice_diameter_m` | m | Orifice bore diameter; sets aperture area and gas/plasma transport. |
| `orifice_length_m` | m | Orifice channel length; sets volume, wall area and gas/electrical resistance. |
| `emitter_wall_temperature_K` | K | Emitter wall temperature; controls Richardson emission and sheath coupling. |
| `orifice_wall_temperature_K` | K | Orifice solid temperature; supplied separately from gas temperature. Retained in output for thermal coupling; not independently solved. |
| `emitter_neutral_temperature_K` | K | Neutral gas temperature in emitter; controls pressure-density relation and thermal transport. |
| `orifice_neutral_temperature_K` | K | Neutral gas temperature in orifice; controls outflow, viscosity and pressure-density relation. |
| `work_function_eV` | eV | Emitter work function before Schottky lowering; directly controls emission. |
| `richardson_A_m2_K2` | A/(m² K²) | Effective Richardson coefficient; sets thermionic emission magnitude. |
| `discharge_voltage_V` | V | Optional measured terminal voltage; diagnostic I×U only, not a balance input. |

Set `material` to `BaO-W` or `LaB6`. The corresponding pair is selected automatically:

| Emitter | Work function (eV) | Richardson coefficient (A/m² K²) |
|---|---:|---:|
| BaO-W | 2.00 | 1.2e6 |
| LaB6 | 2.66 | 2.9e5 |

These are nominal modelling assumptions, not universal measured material constants. To use experimentally characterized emission parameters, edit the corresponding pair in `inputs.py`. Set the wall and gas temperatures independently, or use `None` for initial estimates as described below. The example retains the archived Oshio 6 A geometry and operating conditions, but uses the revised nominal LaB6 emission pair. The solver uses its internal numerical defaults; no numerical controls are required in `inputs.py`.

## Temperature inputs

Any of the four temperature inputs may be a positive number (K) or Python `None`. Explicit values always take precedence.

| Input set to `None` | Automatic value |
|---|---|
| `emitter_wall_temperature_K` | Nominal emission temperature from Richardson–Dushman equation |
| `orifice_wall_temperature_K` | Emitter wall temperature |
| `emitter_neutral_temperature_K` | Emitter wall temperature |
| `orifice_neutral_temperature_K` | Orifice wall temperature |

For the emitter estimate, the program solves `I_d = A_R π d_i L_i T_w² exp(-e φ_w/(k_B T_w))`, assuming emission over the full cylindrical insert area, nominal thermionic current equal to discharge current, and no Schottky lowering. This is a starting estimate, not the actual emission current balance or a prediction of steady wall temperature. Gas–wall equality and equal solid temperatures are approximations, not solved heat balances. The plasma equations still calculate electron temperatures independently. The actual wall temperatures require a separate solid thermal model, including heat losses and boundary conditions; actual neutral gas temperatures require a heavy-species energy balance or measured values. Replace estimates with measured or independently calculated temperatures during 0D–2D coupling. An automatic estimate does not guarantee plasma convergence or feasible material temperature. Example numerical values are unchanged from the previous release; to enable automatic mode, replace selected values with `None`.

## Output

- `plasma.csv`: region plasma quantities, pressures, currents, potential differences, power diagnostics and numerical residuals.
- `surface_loads.csv`: ion/electron kinetic deposition and mean kinetic flux on insert cylindrical wall, upstream annular plate and orifice cylindrical wall. Gross total is exactly the sum of these three surfaces. The insert also has a separately labeled partial thermal estimate with emission cooling and returning electron work-function deposition.
- `results.json`: resolved inputs, originally requested inputs, temperature sources, full selected solutions, numerical status and reusable states.

`legacy_internal_power_metric_W` is NOT the sum of surface loads or a measured terminal power. Gross kinetic loads and the partial insert estimate are NOT validated net surface heat. No radiation destination, ion neutralization, full heavy-species energy balance or accommodation model is supplied. The `validated_net_heat_W` field is intentionally empty. For a 2D thermal sensitivity study, select a documented surface heat-accounting convention and avoid counting Joule terms or particle energy twice. Use consistent surface areas and independently check electrical and thermal energy balance before coupled predictions. Update prescribed temperatures between iterations. The standard runner uses automatic numerical seeds; advanced continuation is available through the Python API. No 2D thermal solver is included.

## Python API

```python
from hollow_cathode import Inputs, solve
from dataclasses import fields
import inputs
a = Inputs(**{f.name: getattr(inputs, f.name) for f in fields(Inputs)})
result = solve(a)
```

## Scope and reproducibility

Xe electron-temperature fit domain: 0.41–4.99 eV. Neutral viscosity fit requires T > 289.7 K. Neutral throughput table limits are enforced. This section describes the Xe limit only; Bi uses the common balance operators with Bi-specific rates. Steady Maxwellian, singly charged Xe, prescribed gas temperatures and approximate sheath/transport closures are retained. The internal-power accounting and equal wall-sheath potential assumption are unresolved; converged roots do not establish physical accuracy or stability. Some CR inputs are approximate configuration-averaged or digitized rates, assumed mixing/cascade rates, and simplified photon escape. See source comments and `REFERENCES.md`. Do not extrapolate without independent validation. The included example is a software smoke test, not experimental validation. Historical comparison results use the original case-specific emission parameters and have not been recalculated using the new example defaults.


## Experimental database

Taunay, Wordingham & Choueiri, AIAA-2020-3638, DOI: 10.2514/6.2020-3638. https://github.com/eppdyl/cathode-database (data CC BY 4.0). The companion comparison preserves historical interval metrics from cathode.docx; additional studies not in the repository are identified separately.

## Model provenance

This configuration is taken from the original optimization report, `../cathode.docx` (Sections 6 and 11, Appendix F). The companion `../Selected_models_validation_summary.docx` compares the five selected configurations and baseline A on matched historical reference groups.

## Temperature inputs for 0D–2D iteration

For the first run, all four temperature fields may be set to `None`. After the thermal simulation, replace the wall temperatures with the corresponding lumped values from the 2D solution (kelvin), for example:

```python
emitter_wall_temperature_K = 1370.0
orifice_wall_temperature_K = 1420.0
emitter_neutral_temperature_K = None
orifice_neutral_temperature_K = None
```

The neutral temperatures then follow their local walls unless explicitly prescribed. Run `python run.py` again. The console and `results/results.json` report the resolved temperatures and their sources. Repeat with the next thermal solution. Use a consistent spatial averaging convention when reducing 2D temperature fields to 0D inputs. Electron temperatures remain calculated outputs. Automatic wall temperatures are initial estimates, not thermal-equilibrium predictions. The Xe equations are unchanged algebraically. Historical validation files retain their original field names and values.
