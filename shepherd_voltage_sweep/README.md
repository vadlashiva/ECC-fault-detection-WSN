# Voltage-sweep test on Shepherd Nova (ECC paper, Section III-A and Fig. 3)

Question: does an on-chip temperature reading become wrong as the supply voltage falls?

## What runs
- 8 ramp nodes (2, 4, 5, 8, 10, 11, 12, 13): 3.3 V to 0 V and back in 0.05 V steps, two cycles.
- 2 control nodes (14, 19): constant 3.3 V.
- `trial.yaml`: 1 s per step, 4 min 24 s. `full.yaml`: 10 s per step, 44 min.
- Each node logs twice a second: nRF52840 temperature and supply voltage, and the MSP430
  temperature measured against three internal references. Datasheet minimum supply:
  1.2 V reference 1.8 V, 2.0 V reference 2.2 V, 2.5 V reference 2.7 V.
- Restarts are logged and are not counted as sensor faults.

## Steps
1. `pip install shepherd-client numpy h5py matplotlib`
2. Register with your token (never share the token or password).
3. `python experiment.py submit trial`
4. After the finish e-mail: `python experiment.py download <experiment id>`
5. `python analyze.py results`  (one experiment at a time; use the subfolder if there are several)
6. If the trial is fine: `python experiment.py submit full`, then steps 4 and 5 again.

## Fault rule, fixed before any data
A reading is a fault if it differs by more than 2 degC from the same node's own median at
3.20-3.35 V, after removing the change seen on the control nodes. Do not change the limit after
seeing the results; if another limit is shown, report both.

## Status
Run on Shepherd Nova on 31 December 2026: trial 55915f41-5875-42af-8cd4-97b4ce27b56a (4 min 24 s) and
full test 34fa92d3-633e-4bcf-acfd-8a79d08c0e23 (44 min). The paper uses the full test only; its results
are in `analysis_full/`. The tests in `tests/` use simulated data, which is not reported as a result.
