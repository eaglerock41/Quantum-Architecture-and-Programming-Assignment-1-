# QAP Assignment I: Pure vs Mixed States, State Vectors vs Density Matrices

Team: 2023A3PS1042G, 2023A8PS1163G
Level attempted: 2 (Levels 1 and 2 complete; Level 3 not attempted)

## Run

From inside this `code/` folder:

```
python run_all.py
```

This runs every simulation in order (S1 to S5), saves the figures to `figures/`, and writes
`results.json` next to the code. It takes about a minute. Nothing else needs to be run, and the
run is reproducible: the global seed is 12345.

## Environment

Library versions are in `environment.txt`. The code was run with:

- Python 3.11
- qiskit 2.5.2
- qiskit-aer 0.17.2
- numpy, matplotlib

Install with `pip install -r environment.txt` (or install the packages above by hand).
Plots use matplotlib's non-interactive `Agg` backend, so no display is needed.

## Files

| File | Purpose |
|---|---|
| `run_all.py` | Single entry point. Runs all simulations and writes `results.json`. |
| `utils.py` | Shared helpers: density matrices, validity, purity, Bloch vector, measurement, unitaries, partial trace, Kraus channels, Aer noise models, trajectory averaging, log-log fit. |
| `s1_single_qubit.py` | S1 (Level 1): five single-qubit states, NumPy vs Qiskit purity to 1e-10. |
| `s2_consistency.py` | S2 (Level 2): 10-gate, 3-qubit circuit by five routes (statevector and density-matrix, Qiskit quantum_info and Aer). |
| `s3_entanglement.py` | S3 (Level 2): partial trace of Bell and GHZ states. |
| `s4_noise_sweep.py` | S4 (Level 2): bit flip, dephasing and depolarising on \|0> and \|+>, p from 0 to 1, Aer noise model vs exact Kraus vs hand formulas. Saves `figures/s4_purity_vs_p.png`. |
| `s5_dephasing_traj.py` | S5 (Level 2): dephasing trajectories, error vs N and log-log slope. Saves `figures/s5_error_vs_N.png`. |
| `predictions.md` | Predictions written before each simulation, with the comparison after. |
| `environment.txt` | Library versions. |

## Output

`results.json` is written by `run_all.py`:

```json
{
  "team": ["2023A3PS1042G", "2023A8PS1163G"],
  "level_attempted": 2,
  "versions": {"qiskit": "2.5.2", "qiskit-aer": "0.17.2"},
  "L1": {"purity_third_state": 0.5},
  "L2": {"bell_reduced_purity": 0.5}
}
```

`bell_reduced_purity` is stored as 0.4999999999999998 because of floating-point rounding.

## Conventions

- Qubit 0 is the top wire of a circuit and the rightmost bit of a Qiskit bitstring.
- Comparisons use an absolute tolerance of 1e-10 (`np.allclose` with `rtol=0`).
- Noise is placed on an explicit `id` gate and circuits are transpiled with
  `optimization_level=0`, so the transpiler cannot remove it.

## Report

The written report, with answers to Q1.1 to Q1.3 and Q2.1 to Q2.4, is `report.pdf` in the
submission package.
