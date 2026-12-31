# ECC on FIT IoT-LAB M3 nodes: results

Experiment 466980, 27 December 2026 (India time), Grenoble, nodes m3-100, m3-101 and m3-102.
Node: STM32F103 (ARM Cortex-M3, 72 MHz, no floating-point unit). Software: RIOT 2024.10, GCC 9.2.1, -O2, single precision.
Input: 384 readings from three nodes of the harvesting simulation (SensorScope temperatures, provisioning ratio 1.0, seed 0), rounded to 0.1 degC and 5 mV. 29% of them are flagged as faulty.
Configuration: k = L = 6, trust table of 120 entries, no per-node voltage shift, Bayesian decision included.

| Per reading | ECC | Plain median consensus |
| --- | --- | --- |
| Mean time | 221 us | 41 us |
| Longest time | 344 us | 55 us |
| Energy, whole node while computing | 32.8 uJ | 6.2 uJ |
| Energy above idle | 14.1 uJ | 2.7 uJ |

| Memory for ECC | Size |
| --- | --- |
| Node state (RAM) | 84 bytes |
| Trust table and model (RAM) | 512 bytes |
| Extra stack over an empty thread | 236 bytes |
| Code, without maths library (flash) | about 1.4 kB (this figure includes the median baseline) |

Mean time of the parts: trust look-up for six neighbours 114 us, weighted median 41 us, forecast 13 us, Bayesian decision 124 us (only when needed).

Correctness: 0 of 384 fault decisions differ from a double-precision reference on any node. Largest residual difference about 0.000001.

Energy detail (uJ per reading, m3-100 / m3-101 / m3-102): ECC 33.3 / 32.7 / 32.3; above idle 14.3 / 14.1 / 13.9; median 6.3 / 6.2 / 6.1; above idle 2.7 / 2.7 / 2.7.
Each value averages six 10-second periods. Power was sampled every 8.8 ms. The loop overhead (0.2 us per reading) is subtracted.
The power log ran 90.15 s ahead of the serial log on all three nodes. The analysis aligns the two using the six idle periods.

## Not covered
- Learning the trust curve. The paper places it at the sink or cluster head.
- Radio, sensing and voltage-measurement energy, including receiving the neighbours' readings and voltages.
