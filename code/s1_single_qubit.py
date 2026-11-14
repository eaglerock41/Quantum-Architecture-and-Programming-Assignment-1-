
"""s1_single_qubit.py -- S1: single-qubit state checks (Level 1).

Builds the five required states as Qiskit DensityMatrix objects and checks
validity, purity (NumPy vs Qiskit to 1e-10), Bloch vector, and Z/X-basis
measurement probabilities.


"""
import numpy as np
from qiskit.quantum_info import DensityMatrix, Statevector

from utils import (TOL, bloch_vector, is_valid_density_matrix, measure_probs,
                   purity, to_matrix, x_basis)

Z_BASIS = [np.array([1, 0], dtype=complex), np.array([0, 1], dtype=complex)]


def mixture(weights, states) -> DensityMatrix:
    """Density matrix of an ensemble: rho = sum_i p_i |psi_i><psi_i|."""
    rho = sum(w * to_matrix(s) for w, s in zip(weights, states))
    return DensityMatrix(rho)


def build_states() -> list:
    """The five required states, in the order of the assignment's table."""
    zero = Statevector.from_label("0")
    one = Statevector.from_label("1")
    plus = Statevector.from_label("+")
    minus = Statevector.from_label("-")

    return [
        ("1: |0>", DensityMatrix(zero)),
        ("2: |+>", DensityMatrix(plus)),
        ("3: 1/2 |0> + 1/2 |1> (mixture)", mixture([0.5, 0.5], [zero, one])),
        ("4: 1/2 |+> + 1/2 |-> (mixture)", mixture([0.5, 0.5], [plus, minus])),
        # your own choice: any purity strictly between 1/2 and 1
        ("5: 3/4 |0> + 1/4 |+> (partly mixed)", mixture([0.75, 0.25], [zero, plus])),
    ]


def run(out_dir: str = "figures", instance=None) -> dict:
    states = build_states()
    matrices = {}

    for name, rho in states:
        validity = is_valid_density_matrix(rho)
        p = purity(rho)                       # NumPy version
        p_qiskit = float(rho.purity().real)   # Qiskit's own version
        r = bloch_vector(rho)
        pz = measure_probs(rho, Z_BASIS)
        px = measure_probs(rho, x_basis())

        # checks the assignment asks for
        assert validity["valid"], f"{name} is not a valid density matrix"
        assert abs(p - p_qiskit) < TOL, f"{name}: NumPy and Qiskit purity differ"
        assert abs(p - (1 + np.dot(r, r)) / 2) < TOL, f"{name}: purity vs Bloch length"

        print(f"\nState {name}")
        print("  valid        :", validity["valid"])
        print("  purity       :", round(p, 12))
        print("  Bloch vector :", np.round(r, 12))
        print("  |r|          :", round(float(np.linalg.norm(r)), 12))
        print("  Z-basis probs:", np.round(pz, 12))
        print("  X-basis probs:", np.round(px, 12))
        matrices[name] = to_matrix(rho)

    # Q1.3: can you recover the ensemble from the density matrix?
    rho3 = to_matrix(states[2][1])
    rho4 = to_matrix(states[3][1])
    same = np.allclose(rho3, rho4, atol=TOL, rtol=0)
    print("\nState 3 and State 4 density matrices identical?", same)
    print(np.round(rho3, 12))
    print(np.round(rho4, 12))

    return {"purity_third_state": purity(states[2][1])}


if __name__ == "__main__":
    run()
