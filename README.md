# Pulsar Kick–Spin Coupling

Analysis code, Jupyter notebooks, data and results for **Pulsar Kick–Spin Coupling: Constraints from a Stochastic Natal-Kick Framework**, by Zheng Li, Zhi-Qiang You, Xiaojin Liu and Xing-Jiang Zhu.

The archive contains the Full and Null spin models for all 12 configurations of the 77-pulsar and 47-pulsar samples, the 12 matched likelihood comparisons used for the BIC calculation, and the single-kick comparison. It also includes the expanded torque-coupling prior experiments and the five manuscript figures (Figures 1–4 and A1). The earlier Full-model and evidence results are retained. A supplementary calculation evaluates the LSR distance-prior sensitivity with the Lorimer et al. (2006) Model C prior.

## Getting started

Use Python 3.13.9 and install the dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
python scripts/verify_archive.py
python scripts/verify_r2_archive.py
python scripts/summarize_saved.py
python scripts/summarize_r2.py
python scripts/run_figures.py
```

The summary and figure commands read the supplied results. Generated files are written to `reproduced/`. Figure generation can take several minutes; verification and summary generation are faster. These commands use the data provided in the repository.

## Contents

| Path | Contents |
|---|---|
| `data/` | Observational catalog, selected source lists, periods, LSR velocities and velocity-error samples |
| `src/mcmc/` | Twelve original Full-model MCMC configurations |
| `src/mcmc/null/` | Null-model drivers and their frozen source functions |
| `src/mcmc/zeta_prior/` | Twenty-two additional torque-coupling prior configurations |
| `src/evidence/` | Twelve matched Full/Null nested-sampling comparison workflows |
| `src/single_kick/` | Single-kick comparison model |
| `src/lsr_sensitivity/` | Lorimer Model C distance-prior sensitivity fit |
| `results/` | Posterior samples, evidence results, parameter summaries and execution logs |
| `results/mcmc_null/` | Twelve complete original Null-model posterior files |
| `results/zeta_prior/` | Twenty-two complete original extended-prior posterior files |
| `results/portable_npz/` | Posterior samples and column names in NumPy NPZ format |
| `Figures/` | Manuscript PDFs and plotting scripts |
| `notebooks/` | Analysis overview, figure reproduction, LSR preprocessing and single-kick notebooks |
| `notebooks/html/` | Standalone HTML copies with saved outputs |
| `scripts/` | Data preparation, summary, figure and verification entry points |
| `environment/` | Python package versions and environment files |
| `provenance/` | File checksums and posterior format definitions |
| `docs/` | Data dictionary, figure/table mapping and references |

`docs/ARTICLE_MAP.md` maps each manuscript figure and table to its files. `docs/DATA_DICTIONARY.md` describes units, source ordering and file formats.

## Second-revision results

The new files reproduce the numerical summaries in Table 1, the likelihood and BIC comparison in Section 5.5, and the radius-versus-prior experiment in Figure 4. The added MCMC archive comprises 12 Null-model and 22 extended-prior posterior files. Each new original MCMC pickle is stored with lossless gzip compression (`.pkl.gz`), with its original and compressed SHA-256 digests recorded in `provenance/r2_posterior_manifest.json`. The Figure 4 grid also uses two existing Maxwellian posteriors for the prior upper limit of 1.

The run settings, sample identities, file paths, and commands for reproducing the new summaries are documented in [docs/R2_ARCHIVE.md](docs/R2_ARCHIVE.md). The reported summaries are calculated from the saved post-burn-in samples. The expanded-prior runs are exploratory, and file verification does not certify sampler convergence.

```bash
python scripts/verify_r2_archive.py
python scripts/summarize_r2.py
python scripts/run_figures.py --figure 4
```

## Notebooks

Open the notebooks in Jupyter, or read the HTML files in a web browser:

- `00_archive_overview.ipynb`: input samples and posterior/evidence summaries.
- `01_reproduce_figures.ipynb`: original four figures and the plotting command. Figure 4 of the second revision is reproduced by `scripts/run_figures.py --figure 4`.
- `02_prepare_lsr_data.ipynb`: LSR velocity preprocessing.
- `03_single_kick_comparison.ipynb`: single-kick posterior summary and fitting entry point.
- `04_lsr_distance_prior_sensitivity.ipynb`: Lorimer Model C velocities and recorded population-fit results.

To use Jupyter:

```bash
python -m pip install -r requirements-notebooks.txt
jupyter notebook notebooks/
```

The notebooks read the provided results by default. Their `RUN_FIGURES`, `RUN_PREPROCESS` and `RUN_FULL_FIT` switches control optional computations.

## Running the analysis

```bash
python scripts/prepare_observations.py
python scripts/analyze_birth_period_posteriors.py
python src/mcmc/run_LSR_47_M_8.py --execute-fit --ncores 8 --steps 2000
python src/evidence/run_LSR_Evidence_BF_47_parallel.py both --execute-fit --ncores 8
python src/evidence/run_LSR_Evidence_BF_47_parallel.py summary
python src/single_kick/run_single_kick.py --execute-fit --ncores 8
```

Linux is recommended for the parallel fitting scripts. Full fits can take hours or longer, depending on the model and hardware. Each MCMC process runs one chain, so `--ncores` sets both the chain count and parallelism. Model scripts retain their individual default chain counts; `config.json` records the settings associated with the supplied results.

The matched nested-sampling workflows use `N_sim=20000`, 1000 live points for the Full model, 800 live points for the Null model and `dlogz=0.05`. Numerical settings and random seeds are available in the scripts, `config.json`, and the corresponding run manifests. The sampled log-likelihood maxima used for the BIC comparison are kept separate from maxima encountered during stochastic MCMC evaluations.

Set `PULSAR_RUN_DIR` to choose a different output directory. The supplied result files remain in `results/`.

## LSR distance-prior sensitivity

See `docs/LSR_SENSITIVITY.md` for the Lorimer Model C calculation. For the 77-source Lognormal model, the effective-radius median is 9.2772 km with this distance prior and 9.3266 km in the main calculation, a change of about 0.53%. The supplemental input samples, run output and plots are included.

```bash
python scripts/verify_lsr_sensitivity.py
python scripts/summarize_lsr_sensitivity.py
```

## Citation and licensing

Citation metadata are provided in `CITATION.cff`.

Repository: https://github.com/Astro-ZL/Pulsar_Stochastic_Kick_Radius

Code is licensed under MIT (`LICENSE`). Author-generated posterior samples, derived tables, figures and documentation are licensed under CC BY 4.0 (`LICENSE-DATA`). Observational source references and third-party terms are described in `THIRD_PARTY_DATA.md`.
