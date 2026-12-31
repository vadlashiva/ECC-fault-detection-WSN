# ECC revision code (Sensors-116683-2026)
Method used in the revised paper: one pooled voltage-fault curve (no per-node shift) and clipping of in-range residuals to +-30 before the mixture densities are evaluated.
Data and run order are as in the original package: prep_intel.py, prep_sensorscope.py, run_sim_grid.py, run_robust.py, run_intel.py 0/1, run_intel_extra.py, run_online.py, theory_check.py, analyze.py.
revision_experiments: e1 stress tests; e2 theory, miscalibration, missing voltage, attribution, events; e3 Intel Lab decomposition; e4 unsupervised baselines (JAX); gen.py writes the tables; pib.py the mean fault floor.
Run every script from this folder, for example `python revision_experiments/e1.py`; paths are relative to it. Create the folders `out`, `tex` and `results/robust`, `results/sim` first if they are missing.
Check: with the per-node shift switched on, the code gives mean F1 0.684 on the 40 runs, against 0.682 in the original submission; the difference is the numerical correction.
