import random
import time
import tracemalloc

import qiskit
import qiskit_aer

import matplotlib as mpl

import numpy as np
from qiskit.quantum_info import DensityMatrix, Statevector, partial_trace

SEED = 12345          # global default; instance seed comes from instance.json
TOL = 1e-10           # tolerance for S1 / S2 comparisons (justify in the report)

# Pauli matrices, handy for Bloch vectors and Kraus operators
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


# ---------------------------------------------------------------- reproducibility
def set_seed(seed: int = SEED) -> None:
    """Seed Python and NumPy RNGs. Aer takes its own seed_simulator argument."""
    random.seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------- O1-O4: single states
def to_matrix(rho) -> np.ndarray:
        """Accept a DensityMatrix, Statevector or ndarray; return a 2D complex ndarray."""
        # Step 1: pull the raw numbers out of Qiskit objects
        if isinstance(rho, (DensityMatrix, Statevector)):
            rho = rho.data

        # Step 2: make it a NumPy array of complex numbers
        rho = np.asarray(rho, dtype=complex)

        # Step 3: if it's a 1D list of numbers (a ket), turn it into a matrix
        if rho.ndim == 1:
            return np.outer(rho, rho.conj())

        # Step 4: if it's already a 2D matrix, return it as is
        if rho.ndim == 2:
            return rho

        raise ValueError("Input must be a ket (1D) or a density matrix (2D).")


def is_valid_density_matrix(rho, tol: float = TOL) -> dict:
    """Return {'hermitian': bool, 'trace_one': bool, 'psd': bool, 'valid': bool}."""
    rho = to_matrix(rho)

    hermitian = np.allclose(rho, rho.conj().T, atol=tol)
    trace_one = abs(np.trace(rho) - 1) < tol
    eigenvalues = np.linalg.eigvalsh(rho)
    psd = bool(np.all(eigenvalues >= -tol))

    return {
        "hermitian": bool(hermitian),
        "trace_one": bool(trace_one),
        "psd": psd,
        "valid": bool(hermitian and trace_one and psd),
    }


def purity(rho) -> float:
    """Tr(rho^2), computed with NumPy (not DensityMatrix.purity()) for the 1e-10 check."""
    rho = to_matrix(rho)
    return float(np.trace(rho @ rho).real)


def bloch_vector(rho) -> np.ndarray:
    """(r_x, r_y, r_z) with r_k = Tr(rho sigma_k). Single qubit only."""
    
    rho = to_matrix(rho)

    if rho.shape != (2, 2):
        raise ValueError("Bloch vector is only defined for a single qubit (2x2).")

    return np.array([np.trace(rho @ P).real for P in (X, Y, Z)])


def measure_probs(rho, basis_states) -> np.ndarray:
    """p_m = <m| rho |m> for each vector in basis_states (list of 1D arrays)."""
    rho = to_matrix(rho)
    probs = []
    for m in basis_states:
        m = np.asarray(m, dtype=complex)
        probs.append((m.conj() @ rho @ m).real)
    return np.array(probs)


def x_basis():
    """Return [|+>, |->] as 1D arrays, for X-basis measurement probabilities."""
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    minus = np.array([1, -1], dtype=complex) / np.sqrt(2)
    return [plus, minus]


def apply_unitary(state, U) -> np.ndarray:
    """Evolve a ket (1D) or density matrix (2D) under unitary U."""
    U = np.asarray(U, dtype=complex)
    if not np.allclose(U.conj().T @ U, np.eye(U.shape[0]), atol=TOL, rtol=0):
        raise ValueError("U is not unitary.")

    if isinstance(state, (DensityMatrix, Statevector)):
        state = state.data
    state = np.asarray(state, dtype=complex)

    if state.ndim == 1:
        return U @ state
    return U @ state @ U.conj().T


def circuit_unitary(qc) -> np.ndarray:
    """Full unitary matrix of a QuantumCircuit (no measurements), as a NumPy array."""
    return Operator(qc).data


# ---------------------------------------------------------------- O9: entropy
def von_neumann_entropy(rho, base: int = 2, tol: float = 1e-12) -> float:
    """S(rho) = -sum_i lambda_i log2 lambda_i over eigenvalues.
    Drop eigenvalues <= tol so 0*log(0) does not give NaN."""
    # TODO


# ---------------------------------------------------------------- O6: partial trace
def reduced_state(state, keep_qubits: list) -> DensityMatrix:
    """Reduced density matrix on keep_qubits (qubit 0 = rightmost bit)."""
    if isinstance(state, (Statevector, DensityMatrix)):
        obj = state
    else:
        obj = DensityMatrix(to_matrix(state))

    n = obj.num_qubits
    trace_out = [q for q in range(n) if q not in keep_qubits]
    if not trace_out:
        return DensityMatrix(obj)
    return partial_trace(obj, trace_out)


def manual_partial_trace(rho: np.ndarray, dims: list, trace_out: list) -> np.ndarray:
    """Optional: pure-NumPy partial trace (reshape + einsum) to cross-check Qiskit."""
    # TODO


# ---------------------------------------------------------------- O7: channels
def kraus_bit_flip(p: float) -> list:
    """Kraus ops for rho -> (1-p) rho + p X rho X."""
    return [np.sqrt(1 - p) * I2, np.sqrt(p) * X]


def kraus_dephasing(p: float) -> list:
    """Kraus ops for rho -> (1-p) rho + p Z rho Z."""
    return [np.sqrt(1 - p) * I2, np.sqrt(p) * Z]


def kraus_depolarizing(p: float) -> list:
    """Kraus ops for rho -> (1-p) rho + p I/2."""
    return [np.sqrt(1 - 3 * p / 4) * I2,
            np.sqrt(p / 4) * X,
            np.sqrt(p / 4) * Y,
            np.sqrt(p / 4) * Z]


def apply_kraus(rho, kraus_ops: list, qubit: int = 0, n_qubits: int = 1) -> np.ndarray:
    """rho -> sum_k K rho K^dagger, acting on `qubit` of an n_qubits state."""
    rho = to_matrix(rho)
    out = np.zeros_like(rho)
    for K in kraus_ops:
        full = np.array([[1]], dtype=complex)
        for q in range(n_qubits - 1, -1, -1):          # highest qubit first
            full = np.kron(full, K if q == qubit else I2)
        out += full @ rho @ full.conj().T
    return out


def qiskit_param_to_p(channel: str, param: float) -> float:
    """Convert Qiskit's noise-error parameter to the p used in O7 (Q2.4).
    channel in {'bit_flip', 'dephasing', 'depolarizing'}.
    Check the docs for pauli_error / depolarizing_error and verify numerically."""
    # TODO


def p_to_qiskit_param(channel: str, p: float) -> float:
    """Inverse of the above; used when building Aer noise models from O7's p."""
    # TODO


def build_noise_model(channel: str, p: float, gate_names=("id",)):
    """Aer NoiseModel applying the channel to the given gates.
    Tip: apply noise to an explicit identity (or the gate you care about) so you
    know exactly where the channel acts."""
    # TODO


# ---------------------------------------------------------------- comparisons
def max_abs_diff(a, b) -> float:
    """Largest elementwise |a - b| between two matrices/states."""
    # TODO


def states_match_up_to_phase(psi, phi, tol: float = TOL) -> bool:
    """Statevectors can differ by a global phase. Compare |<psi|phi>| to 1,
    or compare as density matrices."""
    # TODO


# ---------------------------------------------------------------- trajectories (O8)
def average_trajectories(statevectors: list) -> np.ndarray:
    """Mean of |psi><psi| over a list of pure states. Returns an ndarray."""
    # TODO


def trajectory_error(avg_rho, exact_rho) -> float:
    """Error metric between averaged trajectories and the exact result
    (e.g. max abs difference or Frobenius norm). Use the SAME metric in S5, S7, A3.1."""
    # TODO


def fit_loglog_slope(ns, errs) -> float:
    """Slope of log(err) vs log(N) via np.polyfit; compare with -0.5 (A3.1)."""
    # TODO


# ---------------------------------------------------------------- benchmarking (S8)
def benchmark(fn, repeats: int = 5, warmup: int = 1) -> dict:
    """Run fn() with warm-up runs discarded, then `repeats` timed runs.
    Return {'time_mean', 'time_std', 'peak_mem_bytes'}.
    Memory options: tracemalloc (Python-side only), or the resource / psutil module
    to read process RSS. State which one you used and what it misses."""
    # TODO


# ---------------------------------------------------------------- misc
def library_versions() -> dict:
    """{'qiskit': ..., 'qiskit-aer': ...} for results.json and environment.txt."""
    import qiskit
    import qiskit_aer
    return {
        "qiskit": qiskit.__version__,
        "qiskit-aer": qiskit_aer.__version__,
    }



if __name__ == "__main__":
    print(to_matrix(np.array([1, 0])))
    print(to_matrix(Statevector.from_label("+")))
    print(to_matrix(DensityMatrix(np.eye(2) / 2)))
    print(to_matrix(np.array([1, 1j]) / np.sqrt(2)))


    print(is_valid_density_matrix(np.eye(2) / 2))
    # expect all True

    print(is_valid_density_matrix(np.array([[1, 0], [0, -0.5]])))
    # trace is 0.5 -> trace_one False; eigenvalue -0.5 -> psd False; valid False

    print(is_valid_density_matrix(np.array([[0.5, 1], [0, 0.5]])))
    # not symmetric -> hermitian False; valid False


    print(bloch_vector(np.array([1, 0])))                  # |0>   expect [0, 0, 1]
    print(bloch_vector(Statevector.from_label("+")))       # |+>   expect [1, 0, 0]
    print(bloch_vector(np.eye(2) / 2))                     # I/2   expect [0, 0, 0]
    print(bloch_vector(np.array([1, 1j]) / np.sqrt(2)))    # |+i>  expect [0, 1, 0]

    print(purity(np.array([1, 0])))                  # expect 1.0
    print(purity(Statevector.from_label("+")))       # expect 1.0
    print(purity(np.eye(2) / 2))                     # expect 0.5
    print(DensityMatrix(np.eye(2) / 2).purity())     # Qiskit's own answer, expect 0.5

    z_basis = [np.array([1, 0]), np.array([0, 1])]
    plus_state = Statevector.from_label("+")
    mixed = np.eye(2) / 2

    print(measure_probs(plus_state, z_basis))      # expect [0.5, 0.5]
    print(measure_probs(plus_state, x_basis()))    # expect [1.0, 0.0]
    print(measure_probs(mixed, z_basis))           # expect [0.5, 0.5]
    print(measure_probs(mixed, x_basis()))         # expect [0.5, 0.5]

    print(library_versions())

    print("qiskit", qiskit.__version__)
    print("qiskit-aer", qiskit_aer.__version__)
    print("numpy", np.__version__)
    print("matplotlib", mpl.__version__)


    H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    ket = np.array([1, 0])
    print(apply_unitary(ket, H))                      # expect [0.707, 0.707]

    rho_out = apply_unitary(to_matrix(ket), H)
    print(max_abs_diff(rho_out, to_matrix(apply_unitary(ket, H))))   # expect ~0

    sv = Statevector.from_label("10")      # q1 = 1, q0 = 0
    print(reduced_state(sv, [0]).data)     # expect [[1,0],[0,0]]  -> |0><0|
    print(reduced_state(sv, [1]).data)     # expect [[0,0],[0,1]]  -> |1><1|

    for name, ks in [("bit flip", kraus_bit_flip(0.3)),
                 ("dephasing", kraus_dephasing(0.3)),
                 ("depolarising", kraus_depolarizing(0.3))]:
        total = sum(K.conj().T @ K for K in ks)
        print(name, "complete:", np.allclose(total, np.eye(2)))

    zero = np.array([1, 0])
    plus = np.array([1, 1]) / np.sqrt(2)

    print(apply_kraus(zero, kraus_bit_flip(1.0)).real)        # expect [[0,0],[0,1]]   (|1><1|)
    print(apply_kraus(zero, kraus_dephasing(0.5)).real)       # expect [[1,0],[0,0]]   (unchanged)
    print(apply_kraus(plus, kraus_dephasing(0.5)).real)       # expect [[0.5,0],[0,0.5]] (I/2)
    print(apply_kraus(zero, kraus_depolarizing(1.0)).real)    # expect [[0.5,0],[0,0.5]] (I/2)

    # ordering test: flip q0 of |00> in a 2-qubit state
    rho00 = np.zeros((4, 4)); rho00[0, 0] = 1
    print(apply_kraus(rho00, kraus_bit_flip(1.0), qubit=0, n_qubits=2).real)
    # expect a single 1 at row 1, column 1 (the state |01>, meaning q0 = 1)
