"""s4_noise_sweep.py -- S4: noise sweep (Level 2, operation O7).

Applies bit flip, dephasing and depolarising noise to |0> and |+> for p = 0 .. 1
in 21 steps, by two routes:
  - Aer: a density-matrix simulation with an Aer noise model (noise on an explicit `id` gate)
  - Kraus: the same channels applied exactly as Kraus operators (utils.apply_kraus)
and compares the purity of both with the hand-derived formulas
(purity = (1 + |r|^2) / 2, with the Bloch vector rescaled by the channel).

Write your predictions in predictions.md BEFORE running this.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

from utils import (TOL, apply_kraus, build_noise_model, kraus_bit_flip,
                   kraus_dephasing, kraus_depolarizing, max_abs_diff, purity)

PS = np.linspace(0, 1, 21)

KRAUS = {
    "bit_flip": kraus_bit_flip,
    "dephasing": kraus_dephasing,
    "depolarizing": kraus_depolarizing,
}

# state name -> (circuit preparation, ket)
STATES = {
    "|0>": (lambda qc: None, np.array([1, 0], dtype=complex)),
    "|+>": (lambda qc: qc.h(0), np.array([1, 1], dtype=complex) / np.sqrt(2)),
}

# hand-derived purity: (1 + |r|^2) / 2 with the rescaled Bloch vector
HAND = {
    ("bit_flip", "|0>"): lambda p: (1 + (1 - 2 * p) ** 2) / 2,
    ("bit_flip", "|+>"): lambda p: 1.0,
    ("dephasing", "|0>"): lambda p: 1.0,
    ("dephasing", "|+>"): lambda p: (1 + (1 - 2 * p) ** 2) / 2,
    ("depolarizing", "|0>"): lambda p: (1 + (1 - p) ** 2) / 2,
    ("depolarizing", "|+>"): lambda p: (1 + (1 - p) ** 2) / 2,
}


def aer_noisy_rho(prep, channel: str, p: float):
    """Prepare a state, apply the noisy identity gate, return the density matrix."""
    qc = QuantumCircuit(1)
    prep(qc)
    qc.id(0)                          # the noise model acts on this gate
    qc.save_density_matrix()
    sim = AerSimulator(method="density_matrix", noise_model=build_noise_model(channel, p))
    # optimization_level=0 so the transpiler cannot remove the identity gate
    result = sim.run(transpile(qc, sim, optimization_level=0)).result()
    return result.data()["density_matrix"]


def run(out_dir: str = "figures", instance=None) -> dict:
    os.makedirs(out_dir, exist_ok=True)

    purity_aer, purity_kraus, purity_hand = {}, {}, {}
    worst = {"aer_vs_kraus_rho": 0.0, "kraus_vs_hand_purity": 0.0, "aer_vs_hand_purity": 0.0}

    for ch, kraus_fn in KRAUS.items():
        for name, (prep, ket) in STATES.items():
            pa, pk, ph = [], [], []
            for p in PS:
                rho_aer = aer_noisy_rho(prep, ch, float(p))
                rho_kraus = apply_kraus(ket, kraus_fn(float(p)))
                pa.append(purity(rho_aer))
                pk.append(purity(rho_kraus))
                ph.append(HAND[(ch, name)](float(p)))
                worst["aer_vs_kraus_rho"] = max(worst["aer_vs_kraus_rho"],
                                                max_abs_diff(rho_aer, rho_kraus))
            pa, pk, ph = np.array(pa), np.array(pk), np.array(ph)
            purity_aer[(ch, name)], purity_kraus[(ch, name)], purity_hand[(ch, name)] = pa, pk, ph
            worst["kraus_vs_hand_purity"] = max(worst["kraus_vs_hand_purity"], np.max(np.abs(pk - ph)))
            worst["aer_vs_hand_purity"] = max(worst["aer_vs_hand_purity"], np.max(np.abs(pa - ph)))

    print("Largest differences over the whole sweep (tolerance %.0e):" % TOL)
    for key, val in worst.items():
        print(f"  {key:24s} {val:.3e}")
        assert val < TOL, f"S4 check failed: {key} = {val:.3e}"

    print("\nPurity at selected p (hand formula):")
    idx = [0, 5, 10, 15, 20]
    print("  p                     " + "  ".join(f"{PS[i]:5.2f}" for i in idx))
    for (ch, name), ph in purity_hand.items():
        print(f"  {ch:13s} {name:4s}     " + "  ".join(f"{ph[i]:5.3f}" for i in idx))

    # ---- figure: one panel per channel; lines = hand formula, markers = simulations
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    colours = {"|0>": "tab:blue", "|+>": "tab:orange"}
    for ax, ch in zip(axes, KRAUS):
        for name in STATES:
            c = colours[name]
            ax.plot(PS, purity_hand[(ch, name)], "-", color=c, lw=1.5, label=f"{name} hand formula")
            ax.plot(PS, purity_kraus[(ch, name)], "o", mfc="none", color=c, ms=8,
                    label=f"{name} exact Kraus")
            ax.plot(PS, purity_aer[(ch, name)], "x", color=c, ms=5, label=f"{name} Aer noise model")
        ax.set_title(ch.replace("_", " "))
        ax.set_xlabel("p")
        ax.set_ylim(0.45, 1.05)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("purity")
    axes[2].legend(fontsize=7, loc="upper right")   # empty corner, does not cover a curve
    fig.tight_layout()
    path = os.path.join(out_dir, "s4_purity_vs_p.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("\nSaved", path)

    return {k: float(v) for k, v in worst.items()}


if __name__ == "__main__":
    run()
