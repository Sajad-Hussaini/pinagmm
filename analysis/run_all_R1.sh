#!/bin/bash
# Reproduces the final model, all Revision-1 analyses, figures, datasets and quoted numbers.
# Run from this folder:  bash run_all_R1.sh      (results -> ../../R1_results; about one day on 2 CPU cores)
set -e
cd "$(dirname "$0")"

# 1) final model: five-seed ensemble (records grouped by EQID)
for s in 1 10 100 1000 10000; do python R1_final.py $s; done
python R1_final.py ensemble

# 2) L2 tuning of the baselines (same Optuna/GroupKFold protocol as for the NAM)
python tune_arch.py free
python tune_arch.py mlp

# 3) model variants (single initialization, same EM settings) and earthquake-wise 5-fold cross-validation
for a in pinam free free_nopen mlp; do python R1_fit.py --arch $a --outputs full --split orig; done
python R1_fit.py --arch pinam --outputs full --split orig --vs30int        # V_S30 interaction subnetworks
python R1_fit.py --arch pinam --outputs params --split orig               # ablation A
python R1_fit.py --arch pinam --outputs params_rep --split orig           # ablation B
for k in 0 1 2 3 4; do
  python R1_fit.py --arch pinam --outputs full --split cv$k
  python R1_fit.py --arch free  --outputs full --split cv$k
done

# 4) diagnostics with the final ensemble
python residuals_compute.py
python analysis_tables.py
python analysis_extra.py
python gmm_benchmark.py
python fe_cv_compare.py
python sign_analysis.py free_full_orig_s1 free_nopen_full_orig_s1

# 5) simulation analyses
python sim_fidelity.py
python sim_heldout.py
python scenario_sims.py
python scenario_abc.py
python pending_analyses.py covsens ablation

# 6) figures (Figure 2: python figs_example.py <NGA-FullDatabase.h5> <RSN>), datasets and collected numbers
for f in figs_data figs_schematic figs_covariance figs_metrics figs_scaling figs_constraints figs_resid figs_misc figs_scenario; do python $f.py; done
python datasets.py
python collect_numbers.py
