"""s2_consistency.py -- S2: circuit consistency (Level 2, operation O5).

A 3-qubit, 10-gate circuit is simulated several ways:
  A. quantum_info Statevector          (statevector method)
  B. quantum_info DensityMatrix        (density-matrix method)
  C. Aer, method="statevector"
  D. Aer, method="density_matrix"
  E. by hand: |psi> -> U|psi>, rho -> U rho U^dagger, with U the circuit's matrix
All results must agree to 1e-10.

Global phase: two statevectors that differ by a phase e^{i*phi} describe the same
physical state, but they are NOT equal as raw vectors. As density matrices the
phase cancels (U rho U^dagger), so we compare through density matrices, and also
check statevectors "up to phase".
"""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import DensityMatrix, Statevector
from qiskit_aer import AerSimulator

from utils import (TOL, apply_unitary, circuit_unitary, max_abs_diff, purity,
                   states_match_up_to_phase, to_matrix)


def build_circuit() -> QuantumCircuit:
    """Exactly 10 gates on 3 qubits. You may replace it with your own design."""
    qc = QuantumCircuit(3)
    qc.h(0)               # 1
    qc.cx(0, 1)           # 2
    qc.ry(0.7, 2)         # 3
    qc.cx(1, 2)           # 4
    qc.rz(1.1, 0)         # 5
    qc.s(1)               # 6
    qc.h(2)               # 7
    qc.cx(2, 0)           # 8
    qc.rx(0.4, 1)         # 9
    qc.t(2)               # 10
    assert len(qc.data) == 10
    return qc


def aer_statevector(qc: QuantumCircuit) -> Statevector:
    c = qc.copy()
    c.save_statevector()
    sim = AerSimulator(method="statevector")
    result = sim.run(transpile(c, sim)).result()
    return result.data()["statevector"]


def aer_density_matrix(qc: QuantumCircuit) -> DensityMatrix:
    c = qc.copy()
    c.save_density_matrix()
    sim = AerSimulator(method="density_matrix")
    result = sim.run(transpile(c, sim)).result()
    return result.data()["density_matrix"]


def run(out_dir: str = "figures", instance=None) -> dict:
    qc = build_circuit()
    print(qc.draw())

    # A, B: quantum_info
    psi_qi = Statevector(qc)
    rho_qi = DensityMatrix(qc)

    # C, D: Aer
    psi_aer = aer_statevector(qc)
    rho_aer = aer_density_matrix(qc)

    # E: by hand, using the circuit's unitary matrix (|000> is index 0)
    U = circuit_unitary(qc)
    psi0 = np.zeros(8, dtype=complex)
    psi0[0] = 1.0
    psi_U = apply_unitary(psi0, U)
    rho_U = apply_unitary(to_matrix(psi0), U)

    # comparisons that must be below TOL
    checks = {
        "|psi_qi><psi_qi| vs DensityMatrix(qc)": max_abs_diff(to_matrix(psi_qi), rho_qi),
        "psi_qi vs U|000>  (raw vectors)": max_abs_diff(psi_qi, psi_U),
        "U rho U^dagger vs DensityMatrix(qc)": max_abs_diff(rho_U, rho_qi),
        "|psi_aer><psi_aer| vs rho_qi": max_abs_diff(to_matrix(psi_aer), rho_qi),
        "Aer density_matrix vs rho_qi": max_abs_diff(rho_aer, rho_qi),
    }

    print("\nMaximum absolute differences (tolerance %.0e):" % TOL)
    worst = 0.0
    for name, diff in checks.items():
        print(f"  {name:45s} {diff:.3e}")
        assert diff < TOL, f"consistency check failed: {name} ({diff:.3e})"
        worst = max(worst, diff)

    # statevectors: raw difference may be non-zero because of a global phase
    print("\nAer statevector vs quantum_info statevector:")
    print("  raw max |diff|          :", f"{max_abs_diff(psi_aer, psi_qi):.3e}",
          "(can be non-zero: global phase)")
    print("  equal up to global phase:", states_match_up_to_phase(psi_aer, psi_qi))
    assert states_match_up_to_phase(psi_aer, psi_qi)

    print("\nPurity of final state (pure, so expect 1):", round(purity(rho_qi), 12))
    return {"max_diff": worst}


if __name__ == "__main__":
    run()
