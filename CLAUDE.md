# CLAUDE.md — OpenMC_NIUQ

> Provenance: 2026-12-13T13:07:17+01:00 · based on commit 27829a7 (27829a7d31b15b7702dca2456e4ac86b37579f7d) · source agent: Claude Code (VS Code extension), model claude-opus-5-5, session 4540bad0-64a9-45c7-a078-b168e164be54

Non-intrusive UQ (EasyVVUQ: PCE / QMC + Sobol) for an OpenMC **fixed-source**
model: a 14.1 MeV neutron source in a Li target wheel irradiating a small
Eurofer-97 Test Blanket Module (TBM) filled with Li₂TiO₃ (pebble bed or
monoblock), inside an air room with vacuum boundaries.
Part of the tritium-transport work alongside `../trimax_proto`, `../IUQ4TriTra`.

Remote: `github.com/YehorYudinIPP/OpenMC_NIUQ` (public; anonymous HTTPS read works,
SSH push needs the user's key). Most branches are `copilot/*` PR branches;
`copilot/add-context-management-file` has an older unmerged `CODEBASE_CONTEXT.md`.

## Layout

```
uq/                                   run everything from here (relative paths!)
  openmc_model_run.py                 build_openmc_model(config) → run → extract_qois → results.csv
  openmc_model_run_graphite_liner.py        variant: graphite liner on TBM back wall
  openmc_model_run_graphite_liner_front.py  variant: graphite liner on TBM front wall
  easyvvuq_openmc.py                  campaign driver (discover params → sampler → run → analyse → plots)
  parametric_model_builder.py         params-only spec overlay (uq_parameters.yaml); NOT wired into the driver
  visualisation.py / visualise_uq_results.py   plots; re-plot from saved pickles
  geometry_visualisation.py           geometry plots
  util/Encoder.py                     YAMLEncoder, AdvancedYAMLEncoder (dot-path → YAML value)
  util/utils.py                       exec command building (local / spack+QCG-PJ)
  util/parameter_overrides.py         helpers for the parametric builder
  config/model_config*.yaml           base, monoblock, graphite_liner, graphite_liner_front
slurm/archer2_openmc_uq.sh            ARCHER2 1-node, QCG-PJ + Spack OpenMC
tests/                                pytest, no OpenMC needed (174 pass in conda env python311)
```

## Commands

```bash
cd uq
python openmc_model_run.py --config config/model_config.yaml       # single run (needs OpenMC + nuclear data)
python easyvvuq_openmc.py --config config/model_config.yaml --uq-scheme pce --p-order 2
python easyvvuq_openmc.py --uq-scheme qmc --n-samples 256
python easyvvuq_openmc.py --exec-mode spack --n-cores 4 --spack-env <env> --spack-bin <spack>
cd .. && python -m pytest -q
```

Local machine (WSL): OpenMC is **not** installed in any conda env and
`OPENMC_CROSS_SECTIONS` is unset, so real runs happen on HPC.

## How the UQ plumbing works

- **Uncertain params are auto-discovered**: any config dict with a `mean` key.
  Name = last two path parts joined by `_` (e.g. `geometry.pebble_radius` →
  `geometry_pebble_radius`, `materials.li_ceramic.density` → `li_ceramic_density`).
  To make a param uncertain/fixed, edit the YAML (dict vs. scalar); the model
  must read it via `_get_mean()`.
- The encoder writes the sampled value into `<path>.mean` of a copy of the
  config → `config.yaml` in each run dir; the model reads `_get_mean()`.
- `results.csv` (one row) is decoded by `SimpleCSV`; QoI list = `output.qoi`.
- Outputs (all gitignored, written to CWD = `uq/`): `openmc_campaign_<ts>_*/`
  (EasyVVUQ DB + `runs/`), `analysis_results_openmc_uq_<ts>.pickle`,
  `uq_campaign_config_<ts>.pickle`, `plots_openmc_uq_<ts>/`,
  `openmc_uq_campaign_<ts>.log`. Nothing result-like is committed on any branch.
- Committed `model_config.yaml` has 3 uncertain params (graphite_thickness,
  pebble_radius, li_ceramic density); `packing_fraction` and `li6_enrichment`
  are commented out. The README's 5-param table describes the uncomment-all case.

## Known pitfalls (verify before trusting QoIs)

1. **`tbm_incident_flux` ≡ `tbm_neutron_leakage`.** Both tallies are the same
   definition (`SurfaceFilter(6 casing planes)` + `current`) in all three model
   scripts, so their values are identical by construction, not by physics.
   OpenMC `current` + `SurfaceFilter` is a signed **net** current (+1 along the
   surface normal, i.e. +x/+y/+z for planes) and matches crossings of the whole
   **infinite** plane, including crossings that happen in the room air far
   from the TBM (the room cell's region references those planes). The sum over
   6 faces is therefore not incident or leakage current of the TBM.
   Correct partial currents: `CellFromFilter(room) + CellFilter(casing)` for
   incident and the reverse for leakage, ideally with a per-face `SurfaceFilter`
   bin as well, reading `abs()` of each bin. Units are particles per source
   particle, not `n/cm²/s` as `visualisation.py` labels them.
2. `validate_execution_setup` hard-codes `openmc_model_run.py`; campaigns using
   `model_config_graphite_liner*.yaml` still run the **base** model, which
   ignores liner keys. Liner variants only run via their own script directly.
3. `simulation.seed: 1` is fixed for every sample → common random numbers
   (correlated MC noise across samples). Fine for smooth PCE; keep it in mind
   when the parameter effect is near the statistical error.
4. `pack_spheres` is random per run (not seeded by `settings.seed`); pebble
   arrangement differs between samples.
5. `extract_qois` sums `df['mean']` over all filter bins; writes 0.0 on failure
   (silently). Statepoint name assumes `statepoint.<batches>.h5`.
6. `flux`/`heating` tallies are per source particle (cm·src⁻¹, eV·src⁻¹);
   scale by source strength for physical rates.
