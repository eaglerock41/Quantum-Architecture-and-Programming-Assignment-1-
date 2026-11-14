# Predictions (Assignment I)

## Level 1: single-qubit states (S1)


| # | State | Pure or mixed | Purity | Bloch vector | Z-basis probs | X-basis probs |
|---|---|---|---|---|---|---|
| 1 | \|0> | pure | 1 | (0, 0, 1) | (1, 0) | (0.5, 0.5) |
| 2 | \|+> | pure | 1 | (1, 0, 0) | (0.5, 0.5) | (1, 0) |
| 3 | 1/2 \|0><0\| + 1/2 \|1><1\| | mixed | 0.5 | (0, 0, 0) | (0.5, 0.5) | (0.5, 0.5) |
| 4 | 1/2 \|+><+\| + 1/2 \|-><-\| | mixed | 0.5 | (0, 0, 0) | (0.5, 0.5) | (0.5, 0.5) |
| 5 | 3/4 \|0><0\| + 1/4 \|+><+\| | mixed (partly) | 0.8125 | (0.25, 0, 0.75) | (0.875, 0.125) | (0.625, 0.375) |

### Reasoning

- **States 1 and 2** are single kets, so rho = |psi><psi| and rho^2 = rho, giving purity 1.
  Pure states sit on the surface of the Bloch sphere, so |r| = 1.
  |0> is the +Z pole and |+> is the +X point.
- **State 3** has rho = I/2. Purity = Tr(I/4) = 1/2, the minimum for one qubit.
  The Bloch vector is at the centre of the sphere.
- **State 4** is built from a different ensemble, but I expect it to give the same
  rho = I/2, because |+><+| + |-><-| = I. So I expect it to be indistinguishable
  from state 3 in every measurement basis (this is Q1.3).
- **State 5**: the Bloch vector of a mixture is the weighted average of the
  components' vectors: 0.75 * (0, 0, 1) + 0.25 * (1, 0, 0) = (0.25, 0, 0.75).
  Then |r|^2 = 0.0625 + 0.5625 = 0.625, so purity = (1 + 0.625) / 2 = 0.8125.
  This lies strictly between 1/2 and 1, as the assignment requires.

### Comparison with results

### Comparison with results

| # | Predicted purity | Observed purity | Predicted Bloch vector | Observed Bloch vector | Match? |
|---|---|---|---|---|---|
| 1 | 1 | 1.0 | (0, 0, 1) | (0, 0, 1) | yes |
| 2 | 1 | 1.0 | (1, 0, 0) | (1, 0, 0) | yes |
| 3 | 0.5 | 0.5 | (0, 0, 0) | (0, 0, 0) | yes |
| 4 | 0.5 | 0.5 | (0, 0, 0) | (0, 0, 0) | yes |
| 5 | 0.8125 | 0.8125 | (0.25, 0, o.75) | (0.25, 0, o.75) | yes |



Key observations:
- States 2 and 3 give identical Z-basis probabilities (0.5, 0.5) but different
  X-basis probabilities ((1, 0) vs (0.5, 0.5)), which is the evidence for Q1.1.
- States 3 and 4 were built from different ensembles but printed the same
  density matrix I/2 (checked with np.allclose), the evidence for Q1.3.
- All five assertions passed: validity, NumPy vs Qiskit purity to 1e-10, and
  purity = (1 + |r|^2) / 2.

## Level 2 predictions



## Level 3 predictions


