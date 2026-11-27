"""s5_dephasing_traj.py -- S5: dephasing trajectories (Level 2, operation O8).

State |+> under dephasing, rho -> (1-p) rho + p Z rho Z, with p = 0.3.
A single trajectory is a PURE state (|+> or |->); the average of |psi><psi| over N
trajectories approaches the exact (mixed) density matrix as N grows.

Two routes produce the trajectories:
  - Aer: method="statevector" with the dephasing noise model; each shot is one
    trajectory (save_statevector(pershot=True) returns one statevector per shot).
  - NumPy: O8 implemented directly -- pick Kraus operator K_k with probability
    <psi|K_k^dagger K_k|psi>, apply it, renormalise.
The error is the Frobenius distance to the exact density matrix (utils.trajectory_error).
A single run per N fluctuates a lot, so the error is averaged over REPEATS independent
runs for each N before fitting the log-log slope.

Write your predictions in predictions.md BEFORE running this.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

from utils import (SEED, apply_kraus, average_trajectories, build_noise_model,
                   fit_loglog_slope, kraus_dephasing, purity, trajectory_error)

P = 0.3
NS = np.array([10, 30, 100, 300, 1000, 3000, 10000])
REPEATS = 20

PLUS = np.array([1, 1], dtype=complex) / np.sqrt(2)
MINUS = np.array([1, -1], dtype=complex) / np.sqrt(2)


# ---------------------------------------------------------------- Aer route
def aer_trajectories(p: float, shots: int, seed: int) -> np.ndarray:
    """One statevector per shot (each shot is one noisy trajectory), shape (shots, 2)."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.id(0)                                  # the dephasing noise acts on this gate
    qc.save_statevector(pershot=True)
    sim = AerSimulator(method="statevector", noise_model=build_noise_model("dephasing", p))
    result = sim.run(transpile(qc, sim, optimization_level=0),
                     shots=shots, seed_simulator=seed).result()
    svs = result.data()["statevector"]
    return np.array([np.asarray(getattr(sv, "data", sv), dtype=complex) for sv in svs])


# ---------------------------------------------------------------- NumPy route (O8)
def sample_trajectory(psi: np.ndarray, kraus_ops: list, rng) -> np.ndarray:
    """Pick K_k with probability <psi|K^dagger K|psi>, apply it, renormalise."""
    probs = np.array([np.vdot(K @ psi, K @ psi).real for K in kraus_ops])
    k = rng.choice(len(kraus_ops), p=probs / probs.sum())
    out = kraus_ops[k] @ psi
    return out / np.linalg.norm(out)


def manual_trajectories(p: float, shots: int, rng) -> np.ndarray:
    ks = kraus_dephasing(p)
    return np.array([sample_trajectory(PLUS, ks, rng) for _ in range(shots)])


# ---------------------------------------------------------------- error vs N
def error_vs_n(trajectories: np.ndarray, exact: np.ndarray) -> list:
    """Error of the average over the first N trajectories, for each N in NS."""
    return [trajectory_error(average_trajectories(trajectories[:n]), exact) for n in NS]


def run(out_dir: str = "figures", instance=None) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    exact = apply_kraus(PLUS, kraus_dephasing(P))
    n_max = int(NS[-1])
    print(f"Dephasing on |+>, p = {P}. Exact purity = {purity(exact):.6f} "
          f"(hand formula {(1 + (1 - 2 * P) ** 2) / 2:.6f})")

    # ---- look at the trajectories themselves (Aer)
    kets = aer_trajectories(P, n_max, SEED)
    print("\nFirst 5 Aer trajectories, purity of each (a single trajectory is pure):",
          [round(purity(k), 12) for k in kets[:5]])
    flipped = np.abs(kets @ MINUS.conj()) ** 2 > 0.5       # trajectory is |-> (up to phase)
    print(f"Fraction of trajectories equal to |->: {flipped.mean():.4f}  (expect p = {P})")
    avg = average_trajectories(kets)
    print(f"Purity of the average of {n_max} trajectories: {purity(avg):.4f}  "
          f"(exact {purity(exact):.4f}) -> the average is mixed")

    # ---- error vs N, averaged over repeated runs
    rng = np.random.default_rng(SEED)
    errs = {"Aer": [], "NumPy (O8)": []}
    for r in range(REPEATS):
        # seeds spaced by more than n_max so that runs cannot share per-shot seeds
        errs["Aer"].append(error_vs_n(aer_trajectories(P, n_max, SEED + 100_000 * (r + 1)), exact))
        errs["NumPy (O8)"].append(error_vs_n(manual_trajectories(P, n_max, rng), exact))

    result = {}
    fig, ax = plt.subplots(figsize=(6, 4.5))
    markers = {"Aer": "o", "NumPy (O8)": "s"}
    for name, arr in errs.items():
        arr = np.array(arr)                                  # shape (REPEATS, len(NS))
        mean, std = arr.mean(axis=0), arr.std(axis=0)
        slope = fit_loglog_slope(NS, mean)
        result[name] = slope
        print(f"\n{name}: mean error vs N = {np.round(mean, 5).tolist()}")
        print(f"{name}: log-log slope = {slope:.3f}  (theory -0.5)")
        if not -0.65 < slope < -0.35:
            print(f"WARNING: {name} slope is far from -0.5; check the routes")
        ax.errorbar(NS, mean, yerr=std, fmt=markers[name], capsize=3, label=f"{name} (slope {slope:.2f})")
    # reference line: 1/sqrt(N), anchored at the Aer mean error for the smallest N
    ref = np.array(errs["Aer"]).mean(axis=0)[0] * np.sqrt(NS[0] / NS)
    ax.plot(NS, ref, "k--", lw=1, label=r"$\propto 1/\sqrt{N}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of trajectories N")
    ax.set_ylabel("error vs exact density matrix")
    ax.set_title(f"Dephasing trajectories, mean of {REPEATS} runs")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(out_dir, "s5_error_vs_N.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("\nSaved", path)

    return {"slope_aer": result["Aer"], "slope_numpy": result["NumPy (O8)"]}


if __name__ == "__main__":
    run()
