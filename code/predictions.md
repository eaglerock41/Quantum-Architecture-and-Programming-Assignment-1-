# Predictions (Assignment I)

## Level 1: single-qubit states (S1)

Note: these predictions are derived from theory using purity = Tr(rho^2) and
Bloch vector r_k = Tr(rho sigma_k), with purity = (1 + |r|^2) / 2.
(Partial output for states 1 to 3 had already been seen when this was written.
The prediction for state 5 was worked out by hand before the script printed it.)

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

| # | Predicted purity | Observed purity | Predicted Bloch vector | Observed Bloch vector | Match? |
|---|---|---|---|---|---|
| 1 | 1 | 1.0 | (0, 0, 1) | (0, 0, 1) | yes |
| 2 | 1 | 1.0 | (1, 0, 0) | (1, 0, 0) | yes |
| 3 | 0.5 | 0.5 | (0, 0, 0) | (0, 0, 0) | yes |
| 4 | 0.5 | 0.5 | (0, 0, 0) | (0, 0, 0) | yes |
| 5 | 0.8125 | 0.8125 | (0.25, 0, 0.75) | (0.25, 0, 0.75) | yes |

Key observations:
- States 2 and 3 give identical Z-basis probabilities (0.5, 0.5) but different
  X-basis probabilities ((1, 0) vs (0.5, 0.5)), which is the evidence for Q1.1.
- States 3 and 4 were built from different ensembles but printed the same
  density matrix I/2 (checked with np.allclose), the evidence for Q1.3.
- All five assertions passed: validity, NumPy vs Qiskit purity to 1e-10, and
  purity = (1 + |r|^2) / 2.

## Level 2 predictions

### S2: circuit consistency
From theory, all routes (quantum_info statevector,
quantum_info density matrix, Aer statevector, Aer density matrix, and U|psi>, U rho U^dagger
by hand) compute the same physics, so I expect differences at floating-point rounding level
(~1e-16), far below the 1e-10 tolerance. Raw statevectors may differ by a global phase,
but density matrices cannot, because the phase cancels in U rho U^dagger.

Comparison with results: all five density-matrix and raw-vector comparisons differed by
between 1.0e-16 and 6.4e-16, six orders of magnitude below the 1e-10 tolerance. The raw
Aer and quantum_info statevectors differed by 6.3e-16, so for this circuit no global-phase
difference showed up; they also matched up to phase. The final purity was 1.

### S3: Bell and GHZ reduced states

- **Bell:** the full state is pure (purity 1). One qubit alone is rho = I/2 (purity 0.5),
  because the partial trace discards the correlations that held all the information.
- **GHZ, one qubit removed:** rho = 1/2 |00><00| + 1/2 |11><11|. Purity 0.5. The off-diagonal
  terms connect states where the removed qubit differs, so they vanish. Only classical
  correlation is left.
- **GHZ, two qubits removed:** rho = I/2, purity 0.5.

Comparison with results: all matched. Each Bell qubit gave I/2 with purity 0.5, each
two-qubit GHZ reduced state was diag(0.5, 0, 0, 0.5) with purity 0.5, and each single
GHZ qubit was I/2 with purity 0.5. `bell_reduced_purity` = 0.5.

### S4: noise sweep (purity vs p)

Predictions for the purity curves were derived from theory before running `s4_noise_sweep.py`.
Each channel rescales Bloch components, and purity = (1 + |r|^2) / 2.
- Bit flip (X rho X): (r_x, r_y, r_z) -> (r_x, (1-2p) r_y, (1-2p) r_z)
- Dephasing (Z rho Z): (r_x, r_y, r_z) -> ((1-2p) r_x, (1-2p) r_y, r_z)
- Depolarising: r -> (1-p) r

| Channel | State | Bloch vector after noise | Purity | Behaviour |
|---|---|---|---|---|
| Bit flip | \|0> | (0, 0, 1-2p) | (1 + (1-2p)^2) / 2 | dips to 0.5 at p = 0.5, back to 1 at p = 1 |
| Bit flip | \|+> | (1, 0, 0) | 1 | unchanged for all p |
| Dephasing | \|0> | (0, 0, 1) | 1 | unchanged for all p |
| Dephasing | \|+> | (1-2p, 0, 0) | (1 + (1-2p)^2) / 2 | dips to 0.5 at p = 0.5, back to 1 at p = 1 |
| Depolarising | \|0> | (0, 0, 1-p) | (1 + (1-p)^2) / 2 | falls from 1 to 0.5 |
| Depolarising | \|+> | (1-p, 0, 0) | (1 + (1-p)^2) / 2 | same curve as for \|0> |

Reasoning: |0> is an eigenstate of Z, so dephasing cannot change it. |+> is an eigenstate
of X, so bit flip cannot change it. At p = 1, bit flip turns |0> into |1> and dephasing
turns |+> into |->; both are pure, so the purity returns to 1. Depolarising is the only
channel that shrinks every state toward the centre, so it never returns.

Spot values:

| p | 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|
| (1 + (1-2p)^2) / 2 | 1 | 0.625 | 0.5 | 0.625 | 1 |
| (1 + (1-p)^2) / 2 | 1 | 0.78125 | 0.625 | 0.53125 | 0.5 |

Aer noise model vs exact Kraus route: I expect the two routes to agree to rounding error
(~1e-16) if Qiskit's error parameter means the same p as in O7. A separate check
(Qiskit 2.5.2, Aer 0.17.2) was run before S4, so this part is not an independent
prediction: pauli_error and depolarizing_error(p, 1) use the same p as O7, while
phase_damping_error(lam) does not (equivalent dephasing p = (1 - sqrt(1 - lam)) / 2),
so dephasing is built with pauli_error.

Comparison with results: all predictions matched. Over the full sweep (21 values of p,
three channels, |0> and |+>), the largest difference between the Aer noise-model route
and the exact Kraus route was 5.6e-16 (density matrix), between the Kraus route and the
hand formula 8.9e-16 (purity), and between Aer and the hand formula 1.1e-15 (purity),
all far below the 1e-10 tolerance. Dephasing left |0> at purity 1 and bit flip left |+>
at purity 1; bit flip on |0> and dephasing on |+> followed (1 + (1-2p)^2)/2, with a
minimum of 0.5 at p = 0.5 and a return to 1 at p = 1; depolarising fell to 0.5 at p = 1
for both states and never recovered.

### S5: dephasing trajectories

Predictions written before running `s5_dephasing_traj.py`.
- Every single trajectory is a pure state (purity 1).
- The average of |psi><psi| over N trajectories approaches the exact density matrix.
- The error should fall like 1/sqrt(N), i.e. slope -0.5 on a log-log plot.

Note: before S5 was written, a plain NumPy simulation of dephasing trajectories on |+>
(each trajectory |+> or |->, error averaged over 50 repeats per N) gave a log-log
slope of -0.49. That check used no Aer noise model, so it is not a result of S5.

Comparison with results: all predictions matched. Every Aer trajectory checked was pure
(purity 1.0), and 29.8% of the 10000 trajectories were |-> (expected p = 0.3). The average
of 10000 trajectories had purity 0.5815, against the exact 0.5800, so the average is mixed
even though each trajectory is pure. The error against the exact density matrix (Frobenius
norm, averaged over 20 independent runs per N) fell from 0.16 at N = 10 to 0.0043 at
N = 10000, with a log-log slope of -0.517 for Aer and -0.467 for the NumPy implementation
of O8, against the theoretical -0.5.
Note: a first run seeded the 20 Aer repeats with consecutive seeds (SEED + r). It gave a
non-monotone Aer error curve (slope -0.593), probably because runs with neighbouring seeds
share per-shot random numbers and so are not independent. Spacing the seeds by 100000
removed the problem, and the numbers above are from that run.

## Level 3 predictions

(To be written before running S6 and S7.)

- Entropy of subsystem A compared with the whole state, with and without noise: ...
