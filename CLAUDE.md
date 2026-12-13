# CLAUDE.md — OpenMC_NIUQ

> Provenance: 2026-12-13T13:07:17+01:00 · based on commit 27829a7 (27829a7d31b15b7702dca2456e4ac86b37579f7d) · source agent: Claude Code (VS Code extension), model claude-opus-5-5, session 4540bad0-64a9-45c7-a078-b168e164be54
> Updated: 2026-12-13T20:44:18+01:00 · based on commit 27e97ea (27e97eaecab9fd78ca82dbd916449fe02998a488, branch fix/tbm-balance-tallies-seeding) · same agent and session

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
  tbm_tallies.py                      TBM balance tallies + QoI extraction (shared definition)
  diagnose_tbm_currents.py            one-off check: old vs new currents, whole-domain balance
  openmc_model_run_graphite_liner*.py TBM-liner variants: NOT used (see pitfalls), old tallies
  easyvvuq_openmc.py                  campaign driver (discover params → sampler → run → analyse → plots)
  parametric_model_builder.py         params-only spec overlay (uq_parameters.yaml); NOT wired into the driver
  visualisation.py / visualise_uq_results.py   plots + tables; re-plot from saved pickles
  geometry_visualisation.py           geometry plots (also called at campaign end)
  util/Encoder.py                     AdvancedYAMLEncoder (dot-path → YAML value, per-run seeds)
  util/seeding.py                     master seed → per-run (openmc_seed, pebble_seed)
  util/provenance.py                  campaign metadata JSON in the campaign dir
  util/utils.py                       exec command building (local / spack+QCG-PJ)
  config/model_config.yaml            base model, 5 uncertain params, per-run seeding
  config/model_config_monoblock.yaml  monoblock fill
slurm/archer2_openmc_uq.sh            ARCHER2 1-node, QCG-PJ + Spack OpenMC
tests/                                pytest, no OpenMC needed (217 pass in conda env python311)
  test_tbm_tallies.py                 tally definitions + balance arithmetic (stub openmc)
  test_seeding_and_outputs.py         seeding, encoder, run table, units, labels, parameter table
  test_provenance.py                  provenance record, campaign UID uniqueness
```

## Commands

```bash
cd uq
python openmc_model_run.py --config config/model_config.yaml       # single run (needs OpenMC + nuclear data)
python diagnose_tbm_currents.py --config config/model_config.yaml --particles 20000 --batches 20
python easyvvuq_openmc.py --config config/model_config.yaml --uq-scheme pce --p-order 2
python easyvvuq_openmc.py --uq-scheme qmc --n-samples 256
python easyvvuq_openmc.py --exec-mode spack --n-cores 4 --spack-env <env> --spack-bin <spack>
python visualise_uq_results.py -r analysis_results_openmc_uq_<ts>.pickle -c uq_campaign_config_<ts>.pickle
cd .. && python -m pytest -q
```

Local machine (WSL): OpenMC is **not** installed in any conda env,
`OPENMC_CROSS_SECTIONS` is unset, and conda-forge/PyPI were unreachable for it,
so real runs happen elsewhere (HPC).

## How the UQ plumbing works

- **Uncertain params are auto-discovered**: any config dict with a `mean` key.
  Name = last two path parts joined by `_`: `li_ceramic_density`,
  `li_ceramic_li6_enrichment`, `geometry_pebble_radius`,
  `geometry_packing_fraction`, `geometry_graphite_thickness`.
  To make a param uncertain/fixed, edit the YAML (dict vs. scalar); the model
  must read it via `_get_mean()`.
- The encoder writes the sampled value into `<path>.mean` of a copy of the
  config → `config.yaml` in each run dir; the model reads `_get_mean()`.
- `results.csv` (one row) is decoded by `SimpleCSV`; columns = `output.qoi`
  + `openmc_seed`, `pebble_seed`. Analysis uses `output.qoi` only.
- `graphite_thickness` is the graphite layer **in the target wheel**, the only
  graphite in the base model.
- `li6_enrichment` is **wt%** of Li (`enrichment_type='wo'`), although the
  README / slides say at%. Physics unchanged pending the user's decision.

## Per-run seeding

> Provenance: 2026-12-13T20:44:18+01:00 · based on commit 27e97ea · source agent: Claude Code (VS Code extension), model claude-opus-5-5, session 4540bad0-64a9-45c7-a078-b168e164be54

- `simulation.seed_mode: per_run` (base config) + `simulation.master_seed`
  (`null` → drawn from OS entropy, written back into the config and logged).
  `seed_mode: fixed` (or absent) → every run uses `simulation.seed`.
- Run *i* (from the EasyVVUQ dir name `run_<i>`) gets
  `SeedSequence(master_seed, spawn_key=(i,))` → `simulation.seed` (OpenMC) and
  `geometry.pebble_seed` (`pack_spheres`), written by the encoder into the
  run's `config.yaml` together with `master_seed` and `run_index`.
- Standalone runs: `pebble_seed: null` → same as `simulation.seed`.
- Seeds are stored in the campaign DB, the provenance JSON and config copies
  (master seed) and `campaign_runs_<uid>.csv` (per-run seeds).

## TBM balance QoIs (`uq/tbm_tallies.py`)

> Provenance: 2026-12-13T20:44:18+01:00 · based on commit 27e97ea · source agent: Claude Code (VS Code extension), model claude-opus-5-5, session 4540bad0-64a9-45c7-a078-b168e164be54

TBM box = outer casing cuboid and everything inside (casing, ceramic/pebbles,
inner air). All values per source neutron.

| QoI | Definition |
|---|---|
| `tbm_incident_flux` | crossings room → casing: `current` + CellFromFilter(room) + CellFilter(casing) + SurfaceFilter(6 faces); Σ\|bin\| |
| `tbm_neutron_leakage` | crossings casing → room, same construction |
| `tbm_absorption` | `absorption` in all TBM cells |
| `tbm_neutron_multiplication` | (n,2n) + 2·(n,3n) + 3·(n,4n) in TBM cells |
| `tbm_net_inflow` | incident − leakage |
| `tbm_balance_residual` | net_inflow − (absorption − multiplication); ≈ 0 (noise + untallied (n,2np)-type channels) |
| `tbm_neutron_residence_time` | `inverse-velocity` over TBM cells [s]; × source rate = steady-state inventory |

- OpenMC `current` signs each crossing by the surface normal (+x/+y/+z for
  planes), not in/out of a body; with a SurfaceFilter alone it also counts the
  whole infinite plane. The cell-to-cell filters fix direction and location;
  per-face bins have one sign each, hence `abs` per bin.
- Counts are crossings, not unique neutrons (re-entry counts again).
- Fixed-source histories run to completion → no neutrons left "in flight";
  inventory only makes sense as the steady-state value above.

## Campaign provenance (`uq/util/provenance.py`)

> Provenance: 2026-12-13T20:58:08+01:00 · based on commit 447c81b (447c81b16ee7e583980c029db3cba12cb0aa978c) · source agent: Claude Code (VS Code extension), model claude-opus-5-5, session 4540bad0-64a9-45c7-a078-b168e164be54

- Campaign UID = basename of the EasyVVUQ campaign dir
  (`openmc_campaign_<ts>_<mkdtemp suffix>`), unique per campaign. The DB
  `campaign_id` is not unique (1 in every fresh DB).
- `save_campaign_provenance()` writes `provenance_<uid>.json` and
  `model_config_<uid>.yaml` (resolved config, incl. master seed) into the
  campaign dir. The driver calls it with `status` `prepared` (before
  execution), then `completed` (+ `outputs` paths) or `failed` (+ `error`).
  `created` is kept across rewrites.
- Recorded: git commit/branch/remote/dirty + uncommitted files, Python and
  package versions, `openmc` executable/version, `OPENMC_CROSS_SECTIONS` path +
  sha256 of `cross_sections.xml`, host/user/platform/SLURM vars, `sys.argv`,
  CWD, template path + sha256, particles/batches/seed mode/master seed, UQ and
  exec settings, sampler class + n_samples, uncertain-parameter specs, QoIs.
- In `spack` exec mode the OpenMC/nuclear-data fields describe the
  orchestrator env, not the Spack env running the samples (that is in
  `execution`).

## Outputs of a campaign (all gitignored)

In the campaign dir `uq/openmc_campaign_<uid>/`: `campaign.db`, `runs/`,
`provenance_<uid>.json`, `model_config_<uid>.yaml`, `campaign_runs_<uid>.csv`
(one row per run: inputs, seeds, QoIs), `analysis_results_<uid>.pickle`,
`campaign_config_<uid>.pickle`.
In `uq/` (as before): `analysis_results_openmc_uq_<ts>.pickle`,
`uq_campaign_config_<ts>.pickle`, `openmc_uq_campaign_<ts>.log`, and
`plots_openmc_uq_<ts>/` with: Sobol bars/pies/heatmaps, QoI stats, relative-std
(CoV) bar plot, `qoi_statistics_table.{png,csv}`, `parameter_table.{png,csv}`,
input PDFs, PCE QoI PDFs, per-run values, `geometry/` plots.
Units are raw OpenMC tally units: flux = n·cm/source neutron (track length
integrated over volume; ÷ volume × source rate for n/cm²/s), currents and
reactions per source neutron, heating eV/source neutron.
Nothing result-like is committed on any branch.

## Known pitfalls

1. **Old results (before 27e97ea)**: `tbm_incident_flux` and
   `tbm_neutron_leakage` were identical by construction (same SurfaceFilter
   net-current tally over infinite planes) and meaningless as TBM in/out
   currents; their units were mislabelled `n/cm²/s`.
2. `validate_execution_setup` hard-codes `openmc_model_run.py`; campaigns using
   `model_config_graphite_liner*.yaml` would still run the base model. The
   user does not want the TBM liner variants used; they keep the old tallies
   and have no per-run seeding.
3. `extract_qois` writes 0.0 on extraction failure (logged as a warning, not
   fatal). Statepoint name assumes `statepoint.<batches>.h5`.
4. `tbm_inner_flux` / `tritium_production_rate` use a MaterialFilter on the
   ceramic; `tbm_heating` is ceramic only, not the whole TBM.
