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
  seed_replicates.py                  N runs at nominal inputs, independent seeds -> noise estimate
  openmc_model_run_graphite_liner*.py TBM-liner variants: NOT used (see pitfalls), old tallies
  easyvvuq_openmc.py                  campaign driver (discover params → sampler → run → analyse → plots)
  parametric_model_builder.py         params-only spec overlay (uq_parameters.yaml); NOT wired into the driver
  verification/                       standalone PCE design checks (sparse vs tensor vs regression, noise gain, pce_noise at p=2)
  visualisation.py / visualise_uq_results.py   plots + tables; re-plot from saved pickles
  geometry_visualisation.py           geometry plots (also called at campaign end)
  util/Encoder.py                     AdvancedYAMLEncoder (dot-path → YAML value, per-run seeds)
  util/seeding.py                     master seed → per-run (openmc_seed, pebble_seed)
  util/provenance.py                  campaign metadata JSON in the campaign dir
  util/utils.py                       exec command building (local / spack+QCG-PJ)
  config/model_config.yaml            base model, 5 uncertain params, per-run seeding
  config/model_config_monoblock.yaml  monoblock fill
slurm/archer2_openmc_uq.sh            ARCHER2 1-node, QCG-PJ + Spack OpenMC
tests/                                pytest, no OpenMC needed (282 pass in conda env openmc-env, ~1.5 min)
  test_tbm_tallies.py                 tally definitions + balance arithmetic (stub openmc)
  test_seeding_and_outputs.py         seeding, encoder, run table, units, labels, parameter table
  test_provenance.py                  provenance record, campaign UID uniqueness
  test_pce_analytic.py                PCE library check: EasyVVUQ+chaospy vs exact Ishigami moments/S1/S2/ST (~35 s)
  > Provenance: 2026-12-16T11:29:11+01:00 · based on commit 8b95666 · source agent: Claude Code (VS Code extension), model claude-opus-5-5, session 4540bad0-64a9-45c7-a078-b168e164be54
```

## Commands

```bash
cd uq
python openmc_model_run.py --config config/model_config.yaml       # single run (needs OpenMC + nuclear data)
python diagnose_tbm_currents.py --config config/model_config.yaml --particles 20000 --batches 20
python seed_replicates.py -n 8 --vary both --particles 400000 --n-workers 2   # compound noise estimate
python easyvvuq_openmc.py --config config/model_config.yaml --uq-scheme pce --p-order 2
python easyvvuq_openmc.py --uq-scheme qmc --n-samples 256
python easyvvuq_openmc.py --n-workers 4 --uq-scheme pce --p-order 1   # 4 runs at a time, cores//4 OpenMP threads each
python easyvvuq_openmc.py --exec-mode spack --n-cores 4 --spack-env <env> --spack-bin <spack>   # HPC only
python visualise_uq_results.py -r analysis_results_openmc_uq_<ts>.pickle -c uq_campaign_config_<ts>.pickle
cd .. && python -m pytest -q
```

## Local environment

> Provenance: 2026-12-13T21:46:24+01:00 · based on commit 88be15e (88be15ea5a57d88087ecf19e88a21090ae10730c) · source agent: Claude Code (VS Code extension), model claude-opus-5-5, session 4540bad0-64a9-45c7-a078-b168e164be54

- One conda env for driver and samples: `conda activate openmc-env`
  (`~/miniconda3/envs/openmc-env`): Python 3.11, openmc 0.15.3 (conda-forge),
  easyvvuq 1.3 (latest), chaospy 4.3.2, numpoly 1.1.3, numpy 1.26.4 (pip;
  easyvvuq 1.3 pins numpy<2), setuptools<81 (chaospy needs pkg_resources),
  six (numpoly needs it, undeclared). `utils.get_openmc_python()` picks this
  env's python for every sample.
- `requirements.txt` must not require qcg-pilotjob>=0.14: easyvvuq 1.3 pins
  ~=0.13 and pip then silently falls back to easyvvuq 1.2.3.1. `easyqcgpj`
  does not exist; QCGPJPool is `easyvvuq.actions.QCGPJPool`.
- Nuclear data: ENDF/B-VIII.0 HDF5 (official OpenMC library, 690 files,
  13 GB) at `~/nuclear_data/endfb-viii.0-hdf5/`; `OPENMC_CROSS_SECTIONS` is a
  conda env var of openmc-env (set on activation). Archive kept at
  `~/nuclear_data/downloads/endfb-viii.0-hdf5.tar.xz` (3383607420 bytes).
- Verified 2026-12-14 (nominal inputs, 1e6 histories, ~11 s/run on 16
  threads; pebble packing ~6.5 s of it): TBR 1.93e-7, total flux 135.3,
  inner flux 4.22e-4, heating 102.4 (match the earlier campaign means);
  TBM incident 1.884e-3, leakage 1.913e-3 (in mainly via front face, out via
  back), balance residual 1.1e-5 vs stat. error ~6e-5; whole-domain escape
  1.0201 = OpenMC leakage fraction. Old definition (sum of signed currents on
  6 infinite planes) gives 0.2787 = the old table's "incident"/"leakage".
- Local parallelism: EasyVVUQ's default pool (`pool=None`) is a
  ThreadPoolExecutor with min(32, cores+4) workers, i.e. NOT serial. The
  driver passes an explicit `ThreadPoolExecutor(n_workers)` (default 1) and
  sets `OMP_NUM_THREADS = omp_threads` (default cores // n_workers) for the
  OpenMC subprocesses; both are recorded in the provenance `execution`.
- Machine: 22 cores (WSL2).
- Windows idle-sleep timeout is 180 s (AC and DC; user keeps it): leaving
  the laptop alone freezes WSL. Runs resume after wake, nothing is lost, only
  the finish moves. Pushing over the user's VPN needs
  `sudo sysctl -w net.ipv4.tcp_mtu_probing=1` (packet black hole; resets
  with WSL).
  > Provenance: 2026-12-16T17:21:12+01:00 · based on commit 6718c18 · source agent: Claude Code (VS Code extension), model claude-opus-5-5, session 4540bad0-64a9-45c7-a078-b168e164be54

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
- `li6_enrichment` is **wt%** of Li (`enrichment_type='wo'`; 7.5 wt% ≈ 8.6 at%,
  natural Li = 7.59 at% ≈ 6.6 wt%). The user decided 2026-12-15 to keep wt%;
  README corrected (older slides say at%).
  > Provenance: 2026-12-15T22:46:45+01:00 · based on commit eb8c009 · source agent: Claude Code (VS Code extension), model claude-opus-5-5, session 4540bad0-64a9-45c7-a078-b168e164be54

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

## Per-run Monte Carlo errors (`uq/util/mc_error.py`)

> Provenance: 2026-12-14T12:04:15+01:00 · based on commit 5e286ab (5e286abf729f98ace01da4ecf15e30658a238ff5) · source agent: Claude Code (VS Code extension), model claude-opus-5-5, session 4540bad0-64a9-45c7-a078-b168e164be54

- Every run writes `<qoi>_mc_std` (1-sigma MC error, same units) next to each
  QoI in `results.csv`; decoded into the campaign DB and
  `campaign_runs_<uid>.csv`, not used by the PCE analysis.
- Method per QoI (`std_method`): TBR, total flux, inner flux, heating =
  exact (single bin); TBM incident/leakage/absorption/multiplication/
  residence time = bins combined in quadrature (independence assumed, likely
  a lower estimate); net inflow and balance residual = upper bound (in/out
  strongly correlated; the independent estimate is ~50x the real spread).
- After collation: `mc_noise_summary_<uid>.csv` in the campaign dir
  (ensemble mean/std, median and max MC rel. error, noise_variance_fraction =
  mean MC variance / ensemble variance; ~1 = spread is noise, NaN for upper
  bounds). The log flags fraction > 0.25 as noise-dominated.
- 2026-12-14 verification campaign (`uq/openmc_campaign_20261214_115951_q9hqjmu7`,
  1e6 histories/run): every QoI noise-dominated (fractions 0.6-1.1); TBR ((n,t)) MC
  rel. err 15.6%. For ~2.5% on TBR use ~40x histories (e.g. particles
  400000 x batches 100): ~35-50 min for 32 runs on this 22-core machine.

## Seed-replicate noise studies (`uq/seed_replicates.py`)

> Provenance: 2026-12-14T14:06:44+01:00 · based on commit 38bd64d (38bd64d91978fae8421c063e18004219149c543f) · source agent: Claude Code (VS Code extension), model claude-opus-5-5, session 4540bad0-64a9-45c7-a078-b168e164be54

- N runs at the nominal inputs (all uncertain params at their mean),
  independent seeds from `derive_run_seeds(master_seed, i)`. `--vary both`
  (default) = **compound statistical noise** (MC transport + pebble
  packing), the noise a per-run-seeded campaign contains; `openmc` = fixed
  pebble layout (pure MC noise); `pebble` = fixed transport seed.
- Output dir `uq/seed_replicates_<ts>_<rand>/` (UID = basename):
  `run_<i>/`, `replicate_runs_<uid>.csv` (rewritten after each run),
  `compound_noise_<uid>.csv` (`estimate_type` column; replicate std with
  chi-square 95 % CI, RMS internal MC std, variance ratio, excess std),
  `provenance_<uid>.json` (study_type, estimate_type, nominal_inputs, seeds),
  `model_config_<uid>.yaml`.
- Excess std = sqrt(max(replicate var - mean internal var, 0)): pebble
  packing + internal-error underestimation (bin correlations). With 8
  replicates sigma is known to ~[0.66, 2.0]x only (chi-square, 7 dof).
- Replicate std is valid also for net inflow / balance residual, where the
  internal std is only an upper bound.
- Use: N in Var Y = V_param + N for the campaign at the SAME history count;
  only the MC part scales 1/histories, the packing part does not.
- 2026-12-14 compound-noise study `uq/seed_replicates_20261214_140423_dr_p91un`
  (8 replicates, 4e7 histories/run, --vary both, ~2.7 min/run at 2x11
  threads). Replicate rel. std: total flux 0.009%, incident/leakage/
  absorption/multiplication/inner flux/heating 0.4-0.5%, net inflow 5.1%
  (internal upper bound 31% -> var ~36x too big), TBR 10%, residence time
  15%. Variance ratio replicate/internal ~1 (0.33-1.3, consistent with 1 at
  95 % for 7 dof: [0.24, 2.29]) except residence time 3.1 (internal std of
  the summed-bin estimate underestimates). No detectable pebble-packing
  excess. **TBR does not follow 1/sqrt(N)**: 15.6% at 1e6 -> 9-10% at 4e7
  (expected 2.5%); per-run std 6e-9..4.6e-8 tracks the value (run with the
  lowest TBR has the lowest std) = heavy-tailed scores undersampled; the
  1e6 errors and the 1e6 TBR mean (1.9e-7 vs 2.8e-7 here) were biased low.
  TBR/residence time need variance reduction (source biasing towards the
  TBM, weight windows), not only more histories.

## Source geometry and TBR definitions

> Provenance: 2026-12-14T18:27:19+01:00 · based on commit da48c90 (da48c90 + wheel source / tbr_local, committed next) · source agent: Claude Code (VS Code extension), model claude-opus-5-5, session 4540bad0-64a9-45c7-a078-b168e164be54

- `simulation.source_shape: disk` (both configs): 14.1 MeV isotropic,
  uniform over the target-wheel Li layer, radius `source_radius` (null ->
  wh_r - 1 = 49 cm). `square` = original 98x98 cm box (default when the key
  is absent, so old configs reproduce). Strata: square only.
- `tritium_production_rate` = TBR per SOURCE neutron (community/global
  definition; 1.0 = one triton per source neutron for a full blanket); ~4e-6
  here because the small TBM intercepts ~0.2 % of the source.
  `tbr_local` = tritons per neutron ENTERING the TBM (H3-production /
  tbm_incident_flux), comparable with blanket designs; MC std by the ratio
  rule (errors as independent).
- 2026-12-14 wheel-source replicates `uq/seed_replicates_20261214_181905_zuvwhx64`
  (8 x 4e7, same seeds as the square studies): disk/square = 1.20 for the
  TBM QoIs (geometric estimate 1.19), total flux 1.01, tbr_local 0.98
  (unchanged within noise). Compound noise per run: TBR 3.97e-6 +- 1.0 %
  (95 % CI 0.67-2.0 %), tbr_local 1.78e-3 +- 0.98 %, incident/leakage 0.4 %,
  inner flux 0.7 %, heating 0.9 %, absorption 0.7 % (internal std 3x too low in
  variance), residence time 7 %. Pure statistical noise, no input uncertainty.

## Stratified source sampling (`simulation.source_strata`)

> Provenance: 2026-12-14T15:17:49+01:00 · based on commit b59e5d5 (+ uncommitted H3/strata changes, committed next) · source agent: Claude Code (VS Code extension), model claude-opus-5-5, session 4540bad0-64a9-45c7-a078-b168e164be54

- Off by default. Splits `source_box` into NEAR (square of `half_width`
  around x=0, y=tbm_position_y, clipped) and FAR (rest, up to 4 boxes);
  each stratum is its own OpenMC run in `stratum_<name>/` with
  `near_fraction` / 1-near_fraction of the particles and seed
  `stratum_seed(seed, k)`. Combined Q = sum p_k Q_k, std = sqrt(sum p_k^2 std_k^2):
  unbiased for any split (OpenMC 0.15.3 has no source bias weights).
- Writes `strata_results.csv` and `strata_diagnostics.csv` (per-stratum
  values, share of value, optimal near_fraction ~ p_k sqrt(v_k), variance
  gain vs unbiased sampling).
- Geometric estimate: the 30x22 cm near square (6.8% of the source) gives
  63% of the direct hits on the TBM; within 10 cm of its centre 2.8% -> 45%.
  Not yet run with OpenMC (waiting for the source-geometry decision).
- 2026-12-14 paired H3 replicate study: `uq/seed_replicates_20261214_150840_bunorqkh`
  (same master seed as `..._140423_dr_p91un`; all non-TBR columns identical
  to 7e-10).

## PCE noise decomposition (`uq/util/pce_noise.py`) and campaign 2026-12-14 21:00

> Provenance: 2026-12-14T21:22:40+01:00 · based on commit 17c9108 (+ uncommitted disk strata, util/pce_noise.py, config) · source agent: Claude Code (VS Code extension), model claude-opus-5-5, session 4540bad0-64a9-45c7-a078-b168e164be54

- Quadrature PCE puts MC noise into every coefficient: Var(c_k) = sum_i
  w_i^2 psi_k(x_i)^2 s2_i. `pce_noise_tables` removes it from the PCE
  variance and Sobol indices; writes `pce_noise_<uid>.csv` (param_std,
  mc_std_per_run = sqrt(sum_i w_i s2_i), eta, param/MC ratio) and
  `sobol_noise_corrected_<uid>.csv`. Needs the sampler with `_weights`
  (a sampler reloaded from campaign.db has none: rebuild it from
  `model_config_<uid>.yaml` via define_parameter_distributions). Upper-bound
  QoIs (net inflow, residual) -> NaN.
- Disk strata are polar: NEAR = annular sector r 27-49 cm, phi_c +- 15/42
  rad around the TBM (7.9 % of the wheel, ~80 % of the TBM signal); FAR =
  inner disk + rest of annulus. Ratio QoIs (`tbr_local`) are recomputed from
  the combined TBR and incident current, never summed over strata.
- Campaign `uq/openmc_campaign_20261214_205948_dmtbie0t` (plots
  `uq/plots_openmc_uq_20261214_205948/`): PCE p=1, 32 runs, wheel source,
  strata near_fraction 0.4, 2e7 histories/run, 2 x 11 threads, 21 min.
  Parametric rel. std (noise removed) vs MC per run: TBR 3.98e-6, 5.58 % vs
  1.06 % (eta 0.035); tbr_local 1.78e-3, 5.48 % vs 1.11 %; heating 5.60 % vs
  0.69 %; inner flux 5.36 % vs 0.64 %; incident/leakage 0.54 % vs 0.32 %
  (eta 0.26); absorption 1.19 % vs 0.40 %; total flux 0.058 % vs 0.015 %;
  (n,t)-only TBR 6.1 % vs 9.4 % (eta 0.70). Residence time not resolved.
- TBR Sobol (corrected): packing fraction 0.85, density 0.14, graphite 0.01,
  pebble radius 0, Li-6 enrichment 0 (H3 is fast Li-7 dominated; TBR ~ Li
  mass ~ pf x rho). (n,t)-only: packing 0.53, enrichment 0.53, density 0.08.
  Slide (old (n,t), seed 1, 1e6): density 0.41, enrichment 0.37, packing 0.19.
  Incident/leakage: graphite thickness ~0.97. Inner flux: packing 0.99.
- Old slide -> new TBR: 2.08e-7 x 1.34 (1e6 -> 4e7 histories, skewed
  (n,t) undersampled) x 11.9 ((n,t) -> H3-production) x 1.20 (square ->
  wheel source) = 3.98e-6.

## Re-plotting and the variance-decomposition plot (`uq/visualisation.py`)

> Provenance: 2026-12-15T11:52:11+01:00 · based on commit dab4f5a (+ uncommitted visualisation changes) · source agent: Claude Code (VS Code extension), model claude-opus-5-5, session 4540bad0-64a9-45c7-a078-b168e164be54

- Re-plot a finished campaign from its dir (finds the pickles and the
  `pce_noise_*` / `sobol_noise_corrected_*` CSVs):
  `python visualise_uq_results.py -d openmc_campaign_<uid> -o plots_<name>`.
- `variance_decomposition.{png,csv}`: one horizontal stacked bar per QoI, the
  shares of a single run's variance (sum to 1): first-order Sobol share of
  each input (colour), higher-order interactions (grey, dotted), MC noise
  (dark grey, hatched); a whisker gives ±1σ of the parametric share (MC);
  the right-hand column shows total = param ⊕ MC rel. std. Computed from the
  noise-corrected Sobol indices. With PCE p=1, interactions are 0 by construction.
- Bar-plot (PNG) fonts are set by `BAR_FONT`; the PDF plots are unchanged.
- The user pointed to a stacked plot in trimax_proto (TMAP8, ~576 runs);
  it was not found locally or on GitHub, so the design follows the user's description.

## Campaign 2026-12-16 (PCE p=2, 243 runs) and the choice of PCE design

> Provenance: 2026-12-16T17:21:12+01:00 · based on commit 6718c18 · source agent: Claude Code (VS Code extension), model claude-opus-5-5, session 4540bad0-64a9-45c7-a078-b168e164be54

- Campaign `uq/openmc_campaign_20261216_133423_9h1lcazr` (plots
  `uq/plots_openmc_uq_20261216_133423/`, log `uq/openmc_uq_campaign_20261216_133423.log`):
  `--uq-scheme pce --p-order 2 --n-workers 2`, same model settings as the
  32-run campaign (wheel source, strata 0.4, 2e7 histories/run). 243 runs,
  13:34-16:49 (~2.6 h of compute + 2 sleep pauses of 7 and 19 min), all OK.
- PCE p=2 in EasyVVUQ = total-degree basis (21 terms: 1, 5 linear, 5 squares,
  10 pairwise products) on a full tensor Gauss grid (3^5 nodes), quadrature
  projection. Gives S2 for all pairs; no 3-way terms.
- Results (noise-corrected; p=2 vs p=1): TBR 3.991e-6 (3.980e-6), param rel.
  std 5.33 % (5.58 %), MC/run 1.10 %; tbr_local 1.787e-3, 5.29 %; heating
  5.36 %; inner flux 5.07 %; incident/leakage 0.46 %; (n,t)-only 7.0 % vs MC
  9.8 %; residence time resolved for the first time: 1.4 % vs MC 7.6 % (noise
  still 84 % of its PCE variance). TBR S1: packing 0.854, density 0.142,
  graphite 0.006. **Interactions negligible** (ST - S1 < 0.01) except (n,t)-only
  density (0.045 vs 0.060): the response is additive, p=1 was adequate.
  Noise share of the PCE variance 0-1 % for the main QoIs (p=1: ~3.5 %).
  Incident flux S1(graphite) = 1.02: corrected indices are not bounded to [0, 1].
- Design study (`uq/verification/sparse_vs_tensor.py`, `noise_gain.py`):
  `PCESampler(sparse=True)` works (exact on degree-2 functions) but its negative
  weights amplify MC noise: noise gain (PCE variance bias per unit run noise
  variance) tensor 0.17, sparse Gauss p=2 (62 runs) 404, sparse Gauss p=3 2390,
  Genz-Keister p=2 (81) 12.8, regression p=2 (42 runs) 0.92. With 1 % noise,
  sparse Gauss p=2 gives TBR rel. std 19 +- 11 % (true 5.6 %). Sparse
  Clenshaw-Curtis puts normal inputs at +-8.2 sigma and fails completely.
  Use tensor quadrature for noisy runs; `regression=True` (42 runs) is the
  cheap alternative but `pce_noise` supports quadrature weights only.
- Library checks: `tests/test_pce_analytic.py` (Ishigami) and
  `uq/verification/check_pce_noise_p2.py` (pce_noise on the 243-node design).
  Open chaospy issues #420 (order > 118), #365 (high order), #445 (user model)
  do not affect p <= 3. Env has chaospy 4.3.2 (older than the latest 4.3.x).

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
3. `extract_qois` reads `Tally.mean` (get_pandas_dataframe() raises with
   pandas 3) and writes NaN on failure. Statepoint name assumes
   `statepoint.<batches>.h5`.
4. `tbm_inner_flux` / `tritium_production_rate` use a MaterialFilter on the
   ceramic; `tbm_heating` is ceramic only, not the whole TBM.
5. **First campaign (2026-12-14, `uq/openmc_campaign_20261214_000233_l1cpotis`,
   PCE p=1, 32 runs, 1e6 histories/run, independent seeds) is noise-dominated.**
   Per-run MC rel. errors (from statepoints): TBR median 15% (up to 59%,
   heavy-tailed: thermal neutrons + Li-6 1/v), residence time 22%, inner flux
   4.3%, heating 4.6%, incident 2.4%, total flux 0.1%; the ensemble CoVs are
   about the same size (TBR 35% run-to-run, incident 2.2%), so Sobol indices
   are fitted to noise. Need ~25x more histories for TBR or variance
   reduction (source/angle biasing towards the TBM, weight windows), and
   per-run std devs stored with the QoIs. The old campaign used seed=1 in
   every run (correlated noise), hiding this. PCE p=1 gives S1 = ST by
   construction (no interaction terms).
6. **TBR before 2026-12-14 scored `(n,t)` = MT 105 only** (Li-6(n,t)a), missing
   Li-7(n,n't)a. Now `tritium_production_rate` = `H3-production`; the old
   score is kept as QoI `tritium_production_nt`. Paired replicates (same
   seeds): H3/(n,t) = 12.0 (10.7-14.5), TBR 3.32e-6 vs 2.79e-7 per source n;
   MC rel. error 1.0% (vs ~10% for (n,t): its heavy tail is thermal Li-6
   capture). All TBR values of earlier campaigns are ~12x too low.
7. **OpenMC scales every tally by the total source strength** (not only the
   sampling): source strengths must sum to 1 (`source_strengths`). A
   strength = area (9604) bug scaled a replicate study by 9604; that dir is
   renamed `*_INVALID_source_strength`.
8. **Source = 98x98 cm square** in the Li layer (`source_box`), but the wheel
   is a cylinder r=50: 21.5% of source neutrons start in the room air
   outside the wheel. Geometric estimate: a disk source raises direct TBM
   signal per source n by ~19% (upper bound 27%). Real emission geometry
   (disk / beam ring / spot) was an open question; the user chose the
   wheel (disk) source on 2026-12-14: `source_shape: disk`, measured +20 %.

> Provenance: 2026-12-14T15:17:49+01:00 · based on commit b59e5d5 (+ uncommitted H3/strata changes, committed next) · source agent: Claude Code (VS Code extension), model claude-opus-5-5, session 4540bad0-64a9-45c7-a078-b168e164be54
