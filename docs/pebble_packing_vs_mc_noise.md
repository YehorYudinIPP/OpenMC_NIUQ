# Pebble-packing randomness vs Monte Carlo noise

Status: 2026-12-14. A findings note plus a proposed follow-up study (not yet implemented or run).

## Finding

At 4e7 histories per run, the random pebble layout adds no detectable spread beyond OpenMC's own Monte Carlo (MC) error. For TBR the packing effect is at most 1.9 % (95 % upper bound), and its point estimate is 0.5 % or less. The input-driven (parametric) uncertainty on TBR is 5.6 %, so packing randomness and MC noise are both secondary.

## Data

Two seed-replicate studies, run with `uq/seed_replicates.py --vary both`. Each has 8 runs at nominal inputs and 4e7 histories per run (400,000 particles × 100 batches). Every run draws a new OpenMC transport seed and a new pebble-packing seed (1504 pebbles, r = 0.1 cm, packing fraction 0.30). TBR is `H3-production`. Both studies use the same master seed, so they share the same 8 pebble layouts.

| Study | Source | Directory (in `uq/`) |
|---|---|---|
| A | wheel (disk, r = 49 cm), current model | `seed_replicates_20261214_181905_zuvwhx64` |
| B | 98 × 98 cm square (old model) | `seed_replicates_20261214_150840_bunorqkh` |

## Method

For each output, the replicate variance s² contains both noise sources. OpenMC's internal per-run variance σ̄²_MC, from its batch statistics, contains transport noise only. The packing variance is estimated from the excess.

```
s²        = σ²_MC + σ²_pack                 (replicate variance, 8 runs)
σ̄²_MC     = (1/8) Σ σ̂²_MC,i                 (mean internal variance)
R         = s² / σ̄²_MC                       (R ≈ 1: no detectable packing effect)
σ̂_pack    = √max(s² − σ̄²_MC, 0)              (point estimate)
σ_pack,95 = √max(s²_95 − σ̄²_MC, 0)           (s²_95 = 7 s² / χ²_0.025,7: upper 95 % bound of s²)
```

With 8 runs, any R between 0.24 and 2.29 is consistent with R = 1 at 95 %.

## Results, study A (wheel source)

Values are relative to the mean.

| Output | Replicate spread | OpenMC MC error | R | Packing, point estimate | Packing, 95 % upper bound | Parametric (PCE campaign) |
|---|---|---|---|---|---|---|
| TBR (H3-production) | 1.01 % | 0.89 % | 1.27 | 0.47 % | 1.85 % | 5.58 % |
| Local TBR | 0.98 % | 0.96 % | 1.05 | 0.21 % | 1.75 % | 5.48 % |
| TBR, (n,t) only | 6.9 % | 7.3 % | 0.88 | 0 | 12 % | 6.1 % |
| TBM heating | 0.85 % | 0.65 % | 1.73 | 0.56 % | 1.61 % | 5.60 % |
| TBM inner flux | 0.74 % | 0.62 % | 1.44 | 0.41 % | 1.38 % | 5.36 % |
| TBM incident current | 0.38 % | 0.34 % | 1.26 | 0.17 % | 0.70 % | 0.54 % |
| TBM leakage current | 0.42 % | 0.34 % | 1.51 | 0.24 % | 0.78 % | 0.55 % |
| TBM absorption | 0.71 % | 0.40 % | **3.09** | 0.58 % | 1.38 % | 1.19 % |
| TBM multiplication | 0.59 % | 0.44 % | 1.84 | 0.40 % | 1.13 % | 0.92 % |
| Total neutron flux | 0.008 % | 0.009 % | 0.79 | 0 | 0.01 % | 0.06 % |

The parametric column comes from the PCE campaign `openmc_campaign_20261214_205948_dmtbie0t` (order 1, 32 runs), with MC noise removed.

Study B (square source) gives the same picture. For TBR, R = 0.94, the packing point estimate is 0, and the 95 % upper bound is 1.8 %. Every R except absorption's lies inside the 95 % band [0.24, 2.29].

## Interpretation and caveats

- **Packing randomness is not resolved at 4e7 histories.** All point estimates are at most about 0.6 % and all are compatible with zero. The upper bounds (1–2 %) are set by the MC noise and the small sample, not by a measured packing effect.
- **For TBR, heating and inner flux, packing is at least 3× below the parametric uncertainty** (95 % bound vs parametric), so it does not change the UQ conclusions. For the incident and leakage currents, the bound (0.7–0.8 %) is comparable to their small parametric uncertainty (0.55 %), so it cannot be ruled out there.
- **Absorption** (R = 3.1) and **multiplication** sum many cell bins as if independent, so OpenMC's error underestimates their MC noise. Their excess may be a tally-error artefact rather than packing.
- **The method attributes everything beyond OpenMC's error to packing.** It is only as good as that error. Replicates at a fixed layout give a direct check (see the study below).
- **Physical expectation:** at fixed packing fraction the ceramic mass is fixed. Layout changes only move pebbles locally, which matters little for mostly fast neutrons in a 1 cm layer. A larger effect is plausible near the casing walls or for thermal reactions, such as the (n,t)-only score.

## Proposed follow-up: packing variance vs MC sample size (not implemented)

**Goal.** Measure σ²_pack directly, with no reliance on OpenMC's error. Then map the relative uncertainty over two factors: history count N and pebble layout.

**Design.** Use a nested (two-level) random-effects design at each history level N.

- Use P pebble layouts. Run each layout with R independent transport seeds.
- Model run (p, r) as Y_pr = μ + a_p + e_pr, where a_p ~ (0, σ²_pack) is the layout effect and e_pr ~ (0, σ²_MC(N)) is the transport noise.
- Estimate both variances with one-way ANOVA:

  ```
  σ̂²_MC(N) = MS_within
  σ̂²_pack  = (MS_between − MS_within) / R
  ```

- Repeat for N ∈ {1e6, 4e6, 1.6e7, 6.4e7} (×4 steps). The expectation is that σ²_MC falls as 1/N, while σ²_pack stays constant.
- **Main output:** the curve of the packing share, σ²_pack / (σ²_pack + σ²_MC(N)), versus N, per output. Its crossing point gives the history count at which packing randomness becomes visible.
- **Side output:** a per-layout comparison of the within-layout spread with OpenMC's internal error, which tests that error directly.

**Size and cost.** Use P = 8 layouts and R = 4 seeds, so 32 runs per N level.

| N per run | Runs | Wall time (2 runs at a time × 11 threads) |
|---|---|---|
| 1e6 | 32 | ~3 min |
| 4e6 | 32 | ~6 min |
| 1.6e7 | 32 | ~15 min |
| 6.4e7 | 32 | ~70 min |

The total is about 1.6 h; adding the stratified source cuts it by about 2×. Resolving σ_pack ≈ 0.5 % on TBR needs σ_MC/√R to be below that. At 6.4e7, σ_MC ≈ 0.8 %, so σ_MC/√4 ≈ 0.4 %, which is marginal. More seeds per layout (R = 8) or the stratified source would make it decisive.

**Implementation sketch.**

- Add `--n-layouts P --n-seeds R` to `uq/seed_replicates.py`. Pebble seed = stream p, OpenMC seed = stream (p, r).
- Add `--particles-list` for the N sweep.
- Add an ANOVA summary to `compound_noise_<uid>.csv` (columns `sigma_pack`, `sigma_mc`, `pack_share`, and CIs for each N).
- Add one plot: relative std of each component vs N, log-log, per output.

**Possible extension.** As a third factor, vary the packing fraction at 2–3 levels. That tests whether the layout effect grows with packing density.
