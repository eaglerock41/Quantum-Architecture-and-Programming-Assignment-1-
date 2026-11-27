"""s3_entanglement.py -- S3: partial trace of the Bell and GHZ states (Level 2).

Builds the Bell state (|00> + |11>)/sqrt(2) and the GHZ state
(|000> + |111>)/sqrt(2), then looks at part of each one: first removing one
qubit, then removing two. Prints each reduced state and its purity.

Write your predictions in predictions.md BEFORE running this.
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from utils import TOL, is_valid_density_matrix, purity, reduced_state


def bell_state() -> Statevector:
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return Statevector(qc)


def ghz_state() -> Statevector:
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    return Statevector(qc)


def show(label: str, state, keep: list) -> float:
    """Print the reduced state on the qubits in `keep` and return its purity."""
    rho = reduced_state(state, keep)
    assert is_valid_density_matrix(rho)["valid"], f"{label}: invalid reduced state"
    p = purity(rho)
    print(f"\n{label}  (keep qubits {keep})")
    print(np.round(rho.data, 12))
    print("  purity:", round(p, 12))
    return p


def run(out_dir: str = "figures", instance=None) -> dict:
    # ---- Bell state
    bell = bell_state()
    print("Bell state, full purity:", round(purity(bell), 12))
    p_bell_q0 = show("Bell, remove q1", bell, [0])
    p_bell_q1 = show("Bell, remove q0", bell, [1])
    assert abs(p_bell_q0 - p_bell_q1) < TOL

    # ---- GHZ state: remove one qubit (keep two)
    ghz = ghz_state()
    print("\nGHZ state, full purity:", round(purity(ghz), 12))
    for keep in ([0, 1], [0, 2], [1, 2]):
        show("GHZ, remove one qubit", ghz, keep)

    # ---- GHZ state: remove two qubits (keep one)
    for keep in ([0], [1], [2]):
        show("GHZ, remove two qubits", ghz, keep)

    return {"bell_reduced_purity": p_bell_q0}


if __name__ == "__main__":
    run()
