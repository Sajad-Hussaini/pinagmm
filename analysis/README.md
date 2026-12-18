# Analysis scripts

These scripts fit the final model and produce the analyses, figures, datasets and numbers of the reference
(Hussaini et al., Earthquake Engineering & Structural Dynamics). They are kept for transparency and are not needed
to use the model.

## Data and folders

The data are not included. The scripts read and write folders two levels above this folder, so place the
repository folder inside a project folder with this layout:

```
project/
  pinagmm/analysis/      these scripts
  Processed_data/        full_data.csv and group_train.csv (processed NGA-West2 flatfile)
  Tuned_model/           newconfig_pinam_<group>.json (tuned settings of the subnetworks)
  Baker/                 published correlation matrices (figs_covariance.py only)
  Dataset/               NGA-FullDatabase.h5 waveforms (figs_example.py only)
  R1_results/            results, written by the scripts
```

## Environment and run

Use a separate environment: `pip install -r requirements.txt` (Python 3.13 was used).

- `bash run_all_R1.sh` runs all steps in order (about one day on 2 CPU cores).
- `python figs_example.py` makes Figure 2 (needs the waveform file).
- `python export_model.py ../src/pinagmm/data/pinagmm_model.npz` writes the final ensemble
  (`R1_results/final`) to the file used by the package.

## Scripts

| Script | Purpose |
|---|---|
| `Setup.py`, `PINAM.py` | Variables, groups, constraints and the neural additive model |
| `R1_common.py`, `R1_sim.py`, `sdof_nl.py` | Data and split utilities; simulation helpers; bilinear SDOF solver |
| `Style.py` | Common figure style |
| `R1_final.py` | Final five-seed ensemble (`python R1_final.py <seed>`, then `python R1_final.py ensemble`) |
| `R1_fit.py`, `tune_arch.py` | Model variants and cross-validation fits; tuning of the baseline models |
| `fe_cv_compare.py`, `sign_analysis.py` | Fixed-effects cross-validation; signs of the learned Mw and Rrup effects |
| `residuals_compute.py`, `analysis_tables.py`, `analysis_extra.py`, `pending_analyses.py` | Residuals, metrics, tables and sensitivity checks |
| `sim_fidelity.py`, `sim_heldout.py` | Fidelity of the six-parameter model; comparison with held-out records |
| `scenario_sims.py`, `scenario_abc.py` | Scenario, conditional and simulation-consistent simulations |
| `gmm_benchmark.py` | Comparison with BSSA14 |
| `figs_*.py`, `datasets.py`, `collect_numbers.py` | Figures, Datasets S1 and S2, and the numbers quoted in the paper |
| `export_model.py` | Export of the final ensemble for the package |
