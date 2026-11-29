# Second-revision analysis materials (version 1.1.0)

This supplement accompanies the revised manuscript *Pulsar Kick–Spin Coupling: Constraints from a Stochastic Natal-Kick Framework*. The observational inputs and original Full-model archive are retained.

## Model and sample grid

| Analysis | Configurations | Saved results |
|---|---|---|
| Null MCMC | Both samples (47 and 77 pulsars), log-normal, Gamma and Maxwellian velocity distributions, fixed or marginalized neutron-star mass and moment of inertia | 12 original post-burn-in posterior files |
| Prior upper limit 2 | 47-pulsar sample, all three velocity distributions, both structural treatments | 6 original posterior files |
| Wider Maxwellian priors | 47-pulsar sample, upper limits 4, 10, 50, 100, 200, 500, 800 and 1000, both structural treatments | 16 original posterior files |
| Figure 4 reference | Original 47-pulsar Maxwellian fits, upper limit 1, both structural treatments | 2 existing Full-model posterior files |
| Full–Null likelihood comparison | Both samples, all three velocity distributions, both structural treatments | 24 sampled maximum log-likelihoods from 12 matched nested-sampling comparisons |

The prior on the effective radius in the expanded torque-coupling experiments is uniform over 0.1–50 km. The upper-limit settings describe uniform priors on the torque-coupling factor. Each plotted point in Figure 4 is the median over the retained draws of an entire independent prior-range run, with error bars spanning its 16th–84th percentiles. The two structural treatments are horizontally displaced for readability.

## Files and provenance

- `src/mcmc/null/N47/` contains the original fixed-structure Maxwellian Null driver and the shared driver with five archived source snapshots for the other 47-pulsar configurations.
- `src/mcmc/null/N77/` contains the shared 77-pulsar Null driver and six matching source snapshots. Each shared driver evaluates the original Full-model generator with the torque-coupling contribution set to zero. Its run manifest records the sampled parameters, number of chains, settings, and frozen input hashes. The six source files in `direct_null_models/` document the alternative direct-Null implementation used for the recorded equivalence checks, not the driver that produced the archived posteriors.
- `src/mcmc/zeta_prior/N47/upper_*/` contains the 22 extended-prior scripts. The three run manifests in `src/mcmc/zeta_prior/manifests/` retain the recorded calculation settings.
- `results/mcmc_null/` and `results/zeta_prior/` retain all original combined post-burn-in pickle files. Their gzip compression is lossless. `provenance/r2_posterior_manifest.json` records each file's columns, shape, source-run identifier, original and compressed byte counts, SHA-256 digests, and 16th, 50th, and 84th percentiles.
- `src/evidence/r2_N47/`, `src/evidence/r2_N77/`, and the associated `results/evidence/r2_*` directories add the eight matched nested-sampling comparisons required in addition to the four original ones. The complete mapping is in `provenance/r2_likelihood_manifest.json`.
- `provenance/r2_source_hashes.json` records the original server-source SHA-256 and the corresponding portable script SHA-256. The portability edits resolve data paths through the repository, use a separate reproduction output directory, and expose explicit invocation options. The original likelihood, population-generation, and proposal calculations are retained.

The original Null and prior-sensitivity fits use fresh synthetic populations for likelihood evaluations. A recorded numeric chain seed and a fixed common simulation population are distinct settings. The 47-pulsar Null driver uses the recorded numeric seeds; the 77-pulsar Null driver initializes its chains independently from OS entropy. The three prior-sensitivity manifests and the scripts provide their actual run settings. The separate nested-sampling likelihood comparisons use common pre-generated random variates.

## Reproduce the reported quantities

From the repository root, using the environment in `requirements.txt`:

```bash
python scripts/verify_r2_archive.py
python scripts/summarize_r2.py
python scripts/run_figures.py --figure 4
```

The summary command writes the following tables to `reproduced/summaries/`. The corresponding versions calculated from the archived draws are also supplied under `results/summaries/`.

| File | Contents |
|---|---|
| `null_model_parameter_summary.csv` | Parameter medians and 16th/84th percentiles of all 12 Null-model posteriors |
| `zeta_prior_parameter_summary.csv` | All parameters of the 22 additional prior runs and the two Figure 4 baseline runs |
| `zeta_prior_radius_summary.csv` | Effective radius medians and intervals across the prior grid |
| `full_null_likelihood_bic_summary.csv` | Both sampled log-likelihood maxima, parameter counts, their difference, and BIC difference for 12 configurations |

In the BIC table, `delta_logL = logL_max_full - logL_max_null` and `delta_BIC = (k_full - k_null) * ln(sample) - 2 * delta_logL`. The separate `stochastic_logL_max.json` records, where available, are maxima encountered during stochastic MCMC; they are not the maxima in this table. The positive nominal BIC differences mostly reflect the parameter-count penalty; the interpretation in the manuscript accounts for the likelihood degeneracy.

`Figures/zeta_radius_maxwellian.pdf` is the archived manuscript figure. `Figures/plot_zeta_radius_sensitivity.py` reconstructs the plotted data and the figure layout directly from the archived posterior draws. Its output is `reproduced/figures/zeta_radius_maxwellian.pdf`.

Each compressed original pickle can be read with:

```python
import gzip
import pickle

with gzip.open("results/mcmc_null/N47/maxwell_fixed/posterior_young_M_47_no_kick_spinup_4param.pkl.gz", "rb") as stream:
    result = pickle.load(stream)
samples = result["samples"]
columns = result["columns"]
```

## Re-run sampling (optional)

The archived summaries and figures require no new inference. The following commands illustrate the sampling entry points.

```bash
python src/mcmc/null/N47/run_null_mcmc.py --case gamma_fixed --execute-fit --workers 8
python src/mcmc/null/N77/run_null_mcmc.py --case maxwell_marginalized --execute-fit --workers 8
python src/mcmc/null/N47/run_maxwell_fixed_legacy.py --execute-fit --ncores 8
python src/mcmc/zeta_prior/N47/upper_0100/maxwell_fixed_zeta0to100.py --execute-fit --ncores 8
python src/evidence/r2_N77/run_maxwell_fixed.py both --execute-fit --ncores 8
```

The default chain lengths and the recorded run sizes are in the per-run manifests and scripts. Adjusting worker and chain counts for a smaller machine changes a new run's number of draws or scheduling. Select an output directory with `PULSAR_RUN_DIR`. Linux is recommended for the original fork-based parallel MCMC drivers. ArviZ is optional for the rank-normalized convergence diagnostics.

## Scope of verification

Verification checks complete-file identities, retained sample shapes, numerical percentiles, input identities where recorded, the Figure 4 grid, and all sampled likelihood maxima. The saved results are historical run outputs. The expanded-prior experiments are exploratory, and contemporaneous diagnostics are provided in `results/summaries/zeta_prior_diagnostics_server.json`. Reproducing reported summaries does not establish convergence or independently identify the radius and torque-coupling factor.
