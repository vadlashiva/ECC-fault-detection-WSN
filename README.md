# ECC: self-calibrating fault detection for wireless sensor networks

Code and data for the manuscript "Self-Calibrating Fault Detection for Wireless Sensor Networks Under
Majority Node Failure" by Shiva Kumar V and Choupiri Shivakeshi, Kishkinda University, Ballari, India
(under review, IEEE Sensors Journal, Sensors-116683-2026).

Energy-Conditioned Consensus (ECC) learns, without labels, how likely a reading is to be wrong at each
supply voltage, and uses this as trust when a node is compared with its neighbours.

| Folder | Contents |
| --- | --- |
| `code/` | ECC, baselines, simulator, label construction, experiments and the results behind the tables |
| `code/revision_experiments/` | Stress tests, reliability checks, Intel Lab analysis, learned baselines |
| `node_cost_m3/` | ECC on FIT IoT-LAB M3 nodes: time, energy and memory per reading |
| `shepherd_voltage_sweep/` | Controlled supply-voltage sweep on Shepherd Nova: firmware, raw data, analysis |

## Data sets (not included)
- Intel Berkeley Research Lab data: https://db.csail.mit.edu/labdata/labdata.html
- SensorScope, Grand St Bernard deployment (2007)

Download both, then run the two `prep_*.py` scripts (input file, output prefix). The experiments read
`data/intel/intel5m_*.pkl`, `data/intel/mote_locs.txt` and `data/sensorscope/stb10m_*.pkl` inside `code/`.

## Requirements
Python 3 with numpy, pandas, scipy, scikit-learn and matplotlib; jax for the learned baselines; h5py for
the voltage-sweep analysis.

## Reproduce the voltage-sweep figure
    cd shepherd_voltage_sweep
    python analyze.py results_full --out analysis_full
