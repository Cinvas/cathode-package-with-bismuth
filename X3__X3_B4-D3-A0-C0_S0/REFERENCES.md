# References and closure provenance

- Gurciullo, Lucca Fabris & Potterton (2020), *Numerical study of a hollow cathode neutraliser by means of a zero-dimensional plasma model*, Acta Astronautica 174, 219–235. https://doi.org/10.1016/j.actaastro.2020.05.006 — base current/energy/sheath model and Xe fits.
- Goebel & Katz, *Fundamentals of Electric Propulsion: Ion and Hall Thrusters* (2008), §6.4 — radial diffusion and wall loss; adapted lumped closures.
- Varoutis et al. (2008), https://doi.org/10.1116/1.2830639 — neutral throughput table; pressure-profile and sink corrections are model approximations.
- Miller et al., Xe charge exchange — energy-dependent cross section reproduced in `cex.py`; low-energy extrapolation and original thermal prefactor are approximate.
- Bhardwaj & Mukundan (2015), https://doi.org/10.1098/rspa.2015.0727 — Xe excitation fits.
- Hyman (1979), https://doi.org/10.1103/PhysRevA.20.855 — 6s configuration-average theoretical ionization curve, digitized and threshold-rescaled for individual metastables; not direct state-resolved measurements.
- Blagoev et al. (1984), J. Phys. B 17 L647 — Fig. 3 digitization, inverse detailed balance applied to the measured de-excitation curve.
- Jung et al. (2005), https://doi.org/10.1103/PhysRevA.72.022723 — Tables II–IV, apparent excitation cross sections, energies and main branching fractions; inverse rates are approximate because apparent cross sections can include cascade contributions.
- Aymar & Coulombe (1978), Atomic Data and Nuclear Data Tables 21, 537 — secondary transcription of transition probabilities; original table not independently checked. Z3 upper-level grouping, statistical branching and constant effective mixing strength are provisional assumptions.
- Taunay, Wordingham & Choueiri (2022), https://doi.org/10.1088/1361-6595/ac5c63 — benchmark methodology and emission-length context, not independent validation of these implementations.

The five implementations use the archived H3 simplified Lorentz transport moment and J4 approximate elastic energy-exchange closures; neither is a full transport collision integral. All original numerical closure switches and rate values used in the revalidation runs were retained. No experimental values are used to fit parameters during execution. The code includes no source-publication PDFs. References are supplied for traceability, not as evidence that the combined models have been validated by the cited authors.

## Nominal emission inputs

- BaO-W: 2.0 eV and 120 A/(cm² K²) are nominal modelling assumptions consistent with the baseline convention; actual dispenser emission depends on composition, temperature and surface condition.
- LaB6: J. M. Lafferty, “Boride Cathodes,” Journal of Applied Physics 22, 299–309 (1951). Nominal 2.66 eV and 29 A/(cm² K²); the present model uses a constant work function rather than a temperature-dependent fit.


## Bi alignment additions

- NIST, Persistent Lines of Neutral Bismuth (Bi I), https://physics.nist.gov/PhysRefData/Handbook/Tables/bismuthtable3.htm — 3067.700 Å, A = 1.67e8 s^-1; 4722.527 Å, A = 9.4e6 s^-1; both from the 32588.221 cm^-1 level. Only these known branches are implemented. The 4.04 eV ground excitation curve is inherited from Marinkovic et al. (2016), DOI 10.1088/0953-4075/49/23/235203; no excited-state ionization data are assigned to this new state. Existing energy levels and excitation curves are rounded/approximated as in the supplied V7 data. Same parent natural/Doppler broadening, uniform slab escape; pressure/Stark broadening and other branches are omitted. The remaining Bi lower-state data are from the supplied V7 file `BI_SOURCE_PHYSICS.md`.
- Sakabe & Izawa (1992), Phys. Rev. A 45, 2086, DOI 10.1103/PhysRevA.45.2086; erratum DOI 10.1103/PhysRevA.46.1704. General atomic charge exchange estimate, as reproduced in NASA NTRS 20170001565 (p. 5 Eq. 9), https://ntrs.nasa.gov/citations/20170001565. It has been used for Bi in IEPC-2005-045, p. 12, https://electricrocket.org/IEPC/045.pdf. Velocity cm/s and cross section cm², converted to SI; weighted thermal average as in parent C1. Original paywalled tables/erratum not directly verified. C0 uses its atomic cross section fixed at 1000 K (reference assumption, not fitted); C1 evaluates at local neutral temperature. Axial uses C0, as in Xe. Bi2+ and unlike pairs retain the provisional neutral viscosity proxy; no molecular CEX law inferred.

## Extended Bi CR (0.4)

- NIST, Energy Levels of Neutral Bismuth (Bi I), https://physics.nist.gov/PhysRefData/Handbook/Tables/bismuthtable5.htm — energies (cm^-1) and J; six upper levels 44816.841, 44865.076, 45915.883, 47373.477, 48489.869 and 49460.910 cm^-1.
- NIST, Persistent Lines of Neutral Bismuth (Bi I), https://physics.nist.gov/PhysRefData/Handbook/Tables/bismuthtable3.htm — ten additional tabulated A values; specific upper/lower indices and values are stored in `bi_physics/extended_cr.py`. Unlisted branches are omitted, not assumed physically zero.
- H. van Regemorter (1962), Rate of collisional excitation in stellar atmospheres, ApJ 136, 906–915, https://doi.org/10.1086/147445. Optical excitation estimate using the oscillator strength from A and the threshold. For the neutral-target Gaunt factor see https://openjac.github.io/JenaAtomicCalculator.jl/stable/api-empirical.html ; the chosen cap of 0.2 is an explicit scenario assumption, not measured Bi data. Maxwellian integration; detailed balance for reverse rates. The low fine-structure mixing effective collision strength of 1 is also a generic diagnostic approximation.

Z3 uses statistical-weight group energies and A values for adjacent pairs; reverse collision rates are computed using group energies/weights. JG2T uses resolved levels and known excited-state branches; unlisted lines are absent from this reduced model, not excluded in nature. Both use the shared steady-state population solver and slab escape. Hyperfine, Stark/pressure broadening and additional levels (including 7p IR pathways without tabulated A in the consulted handbook) remain unresolved. The 4.11 eV 2P3/2 level is not included because the supplied excitation data are insufficient. No upper-state ionization is introduced because the selected Xe configurations omit it. No parameters fitted to Cai.

## Additional Bi I branching data (0.5)
- C. Y. Luo, U. Berzinsh, R. Zerne, S. Svanberg (1995), https://doi.org/10.1103/PhysRevA.52.1936, Table III, “Best” column. Six additional transitions: 340.4 nm (1.5e6 s^-1), 339.8 nm (17.9e6), 431.0 nm (1.6e6), 269.8 nm (6.2e6), 278.1 nm (18.1e6), 388.8 nm (4.1e6). Values inferred from measured lifetimes and branching data.
- A. Alonso-Medina et al. (2008), https://doi.org/10.1063/1.3026428, table p.153. 262.79 nm (5.0e7 s^-1), 359.61 nm (2.8e7 s^-1), experimental column. Mapped by wavelength and NIST level separations. Existing NIST lines not replaced. No new state or Xe parameter introduced; missing 7p IR A values are still unresolved. Excitation estimated from optical strength, not measured electron impact.
