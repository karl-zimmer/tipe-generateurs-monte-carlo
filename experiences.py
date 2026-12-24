"""Lance les expériences du TIPE et enregistre les figures.

    python experiences.py --rapide     version courte, pour tester
    python experiences.py              version complète (figures du README)
    python experiences.py --exp 3      une seule expérience
"""

import argparse
from math import pi
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # figures enregistrées en PNG, aucune fenêtre à fermer
import matplotlib.pyplot as plt
import numpy as np

import generateurs as g

GENERATORS = {"LCG_BAD": g.BAD, "LCG_MED": g.MED, "LCG_NR": g.NR}
COLORS = {"LCG_BAD": "red", "LCG_MED": "darkorange", "LCG_NR": "royalblue", "PCG64": "green"}
K = 50  # répétitions par configuration

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 11})


def save_figure(fig, folder, name):
    fig.tight_layout()
    fig.savefig(folder / name, dpi=110)
    plt.close(fig)
    print(f"  figure : {(folder / name).as_posix()}")


# ============================================================
#  EXPÉRIENCE 1 : STRUCTURE DES GÉNÉRATEURS
# ============================================================

def experiment_1(folder, quick):
    print("\nExpérience 1 : structure des générateurs")

    print("  Période mesurée (Hull-Dobell prévoit une période égale à m)")
    for m in [16, 64, 256, 1024, 4096]:
        p = g.verify_period(5, 1, m)
        print(f"    m = {m:>4} : période {p:>4} {'OK' if p == m else 'ÉCHEC'}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, (name, params) in zip(axes, GENERATORS.items()):
        v = g.LCG(1, *params).generate(6000)
        ax.scatter(v[:-1], v[1:], s=5, alpha=0.6, color=COLORS[name], edgecolors="none")
        ax.set(title=name, xlabel="$x_n$", ylabel="$x_{n+1}$", xlim=(0, 1), ylim=(0, 1))
    save_figure(fig, folder, "spectral_2d.png")

    fig = plt.figure(figsize=(15, 5.5))
    for i, (name, params) in enumerate(GENERATORS.items(), start=1):
        v = g.LCG(1, *params).generate(8000)
        ax = fig.add_subplot(1, 3, i, projection="3d")
        ax.scatter(v[:-2], v[1:-1], v[2:], s=8, alpha=0.45, c=COLORS[name], edgecolors="none")
        ax.set(title=name, xlabel="$x_n$", ylabel="$x_{n+1}$", zlabel="$x_{n+2}$")
        ax.view_init(elev=25, azim=35)
        ax.set_box_aspect(None, zoom=0.85)  # laisse la place au nom de l'axe vertical
    save_figure(fig, folder, "spectral_3d.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (name, params) in zip(axes, GENERATORS.items()):
        ac = g.autocorr_fft(g.LCG(1, *params).generate(4096), 520)
        ax.plot(np.arange(1, 521), ac[1:], lw=1.1, color=COLORS[name])
        ax.axvline(256, color="black", linestyle="--", lw=1.2, label="décalage 256")
        ax.axvline(512, color="black", linestyle=":", lw=1.2, label="décalage 512")
        ax.set(title=name, xlabel="Décalage", ylabel="Autocorrélation", ylim=(-1.1, 1.1))
        ax.legend(fontsize=9)
    save_figure(fig, folder, "autocorrelation.png")

    print("  Test du χ² d'uniformité (N = 100 000, 10 classes)")
    for name, params in GENERATORS.items():
        chi2, p = g.chi2_uniform_test(g.LCG(1, *params), 100_000)
        print(f"    {name:8} χ² = {chi2:7.2f}   p = {p:.4f}")


# ============================================================
#  EXPÉRIENCE 2 : ESTIMATION DE π ET DE L'INTÉGRALE
# ============================================================

def experiment_2(folder, quick):
    N = 5000  # même N pour tous les générateurs, sinon les dispersions ne sont pas comparables
    print(f"\nExpérience 2 : distribution de {K} estimations (N = {N})")

    cases = [
        ("π", pi, g.monte_carlo_pi, g.monte_carlo_pi_numpy, "histogramme_pi.png"),
        ("intégrale", g.INTEGRAL_EXACT, g.monte_carlo_integral, g.monte_carlo_integral_numpy,
         "histogramme_integrale.png"),
    ]
    for label, exact, estimator, estimator_numpy, filename in cases:
        results = {name: g.repeat(estimator, p, N, K) for name, p in GENERATORS.items()}
        results["PCG64"] = g.repeat_numpy(estimator_numpy, N, K)

        all_values = np.concatenate(list(results.values()))
        bins = np.linspace(all_values.min(), all_values.max(), 26)  # mêmes classes pour tous
        fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharex=True, sharey=True)
        for ax, (name, r) in zip(axes, results.items()):
            print(f"  {label:9} {name:8} moyenne = {r.mean():.4f}   écart-type = {r.std(ddof=1):.4f}")
            ax.hist(r, bins=bins, color=COLORS[name], alpha=0.7)
            ax.axvline(exact, color="black", linestyle="--", label="valeur exacte")
            ax.set(title=name, xlabel="Valeur estimée")
        axes[0].set_ylabel("Nombre d'estimations")
        axes[0].legend(fontsize=9)
        save_figure(fig, folder, filename)


# ============================================================
#  EXPÉRIENCE 3 : CONVERGENCE
# ============================================================

def experiment_3(folder, quick):
    Ns = np.logspace(2, 4 if quick else 6, 9 if quick else 18, dtype=int).tolist()
    print(f"\nExpérience 3 : convergence de l'estimateur de π (N de {Ns[0]} à {Ns[-1]})")

    error, spread = {}, {}
    for name in COLORS:
        runs = [g.repeat_numpy(g.monte_carlo_pi_numpy, N, K) if name == "PCG64"
                else g.repeat(g.monte_carlo_pi, GENERATORS[name], N, K) for N in Ns]
        error[name] = [abs(r.mean() - pi) for r in runs]
        spread[name] = [r.std() for r in runs]
        print(f"  {name:8} N = {Ns[-1]} : erreur = {error[name][-1]:.5f}   "
              f"écart-type = {spread[name][-1]:.5f}")

    theory = np.sqrt(pi * (4 - pi) / np.array(Ns))
    for data, reference, ylabel, filename in [
        (error, theory / np.sqrt(K), r"$|\hat{\pi}_k - \pi|$", "convergence.png"),
        (spread, theory, r"$\sigma(\hat{\pi})$", "dispersion.png"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for name, values in data.items():
            ax.loglog(Ns, values, "o-", color=COLORS[name], label=name)
        ax.loglog(Ns, reference, "--", color="black", label=r"théorie, $O(N^{-1/2})$")
        ax.set(xlabel="N", ylabel=ylabel)
        ax.legend(fontsize=9)
        save_figure(fig, folder, filename)


# ============================================================
#  EXPÉRIENCE 4 : BIAIS DE LCG_NR
# ============================================================

def experiment_4(folder, quick):
    Ns = np.logspace(2, 4 if quick else 6, 10 if quick else 20, dtype=int).tolist()
    print(f"\nExpérience 4 : LCG_NR s'écarte-t-il de π ? (N de {Ns[0]} à {Ns[-1]})")

    generator = g.LCG(1, *g.NR)
    z = [g.z_score([g.monte_carlo_pi(generator, N) for _ in range(K)], pi) for N in Ns]
    print(f"  |z| maximal = {max(map(abs, z)):.2f}, "
          f"valeurs hors de ±2 : {sum(abs(v) > 2 for v in z)} sur {len(z)}")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.semilogx(Ns, z, "o-", color="royalblue", label="LCG_NR")
    ax.axhline(0, color="black", lw=1)
    ax.axhline(2, color="red", linestyle="--", label="seuil ±2")
    ax.axhline(-2, color="red", linestyle="--")
    ax.set(xlabel="N", ylabel="z-score de l'estimation de π")
    ax.legend(fontsize=9)
    save_figure(fig, folder, "zscore_nr.png")


EXPERIMENTS = {1: experiment_1, 2: experiment_2, 3: experiment_3, 4: experiment_4}


def main():
    parser = argparse.ArgumentParser(description="Expériences du TIPE sur les générateurs pseudo-aléatoires")
    parser.add_argument("--rapide", action="store_true", help="version courte, pour tester")
    parser.add_argument("--exp", type=int, choices=EXPERIMENTS, help="ne lancer qu'une expérience")
    args = parser.parse_args()

    folder = Path("figures_rapide" if args.rapide else "figures")
    folder.mkdir(exist_ok=True)
    for number, experiment in EXPERIMENTS.items():
        if args.exp in (None, number):
            experiment(folder, args.rapide)


if __name__ == "__main__":
    main()
