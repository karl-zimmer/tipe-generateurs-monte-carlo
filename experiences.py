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

GENERATEURS = {"LCG_BAD": g.BAD, "LCG_MED": g.MED, "LCG_NR": g.NR}
COULEURS = {"LCG_BAD": "red", "LCG_MED": "darkorange", "LCG_NR": "royalblue", "PCG64": "green"}
K = 50  # répétitions par configuration

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 11})


def enregistrer(fig, dossier, nom):
    fig.tight_layout()
    fig.savefig(dossier / nom, dpi=110)
    plt.close(fig)
    print(f"  figure : {(dossier / nom).as_posix()}")


# ============================================================
#  EXPÉRIENCE 1 : STRUCTURE DES GÉNÉRATEURS
# ============================================================

def experience_1(dossier, rapide):
    print("\nExpérience 1 : structure des générateurs")

    print("  Période mesurée (Hull-Dobell prévoit une période égale à m)")
    for m in [16, 64, 256, 1024, 4096]:
        p = g.verify_period(5, 1, m)
        print(f"    m = {m:>4} : période {p:>4} {'OK' if p == m else 'ÉCHEC'}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, (nom, params) in zip(axes, GENERATEURS.items()):
        v = g.LCG(1, *params).generate(6000)
        ax.scatter(v[:-1], v[1:], s=5, alpha=0.6, color=COULEURS[nom], edgecolors="none")
        ax.set(title=nom, xlabel="$x_n$", ylabel="$x_{n+1}$", xlim=(0, 1), ylim=(0, 1))
    enregistrer(fig, dossier, "spectral_2d.png")

    fig = plt.figure(figsize=(15, 5.5))
    for i, (nom, params) in enumerate(GENERATEURS.items(), start=1):
        v = g.LCG(1, *params).generate(8000)
        ax = fig.add_subplot(1, 3, i, projection="3d")
        ax.scatter(v[:-2], v[1:-1], v[2:], s=8, alpha=0.45, c=COULEURS[nom], edgecolors="none")
        ax.set(title=nom, xlabel="$x_n$", ylabel="$x_{n+1}$", zlabel="$x_{n+2}$")
        ax.view_init(elev=25, azim=35)
        ax.set_box_aspect(None, zoom=0.85)  # laisse la place au nom de l'axe vertical
    enregistrer(fig, dossier, "spectral_3d.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (nom, params) in zip(axes, GENERATEURS.items()):
        ac = g.autocorr_fft(g.LCG(1, *params).generate(4096), 520)
        ax.plot(np.arange(1, 521), ac[1:], lw=1.1, color=COULEURS[nom])
        ax.axvline(256, color="black", linestyle="--", lw=1.2, label="décalage 256")
        ax.axvline(512, color="black", linestyle=":", lw=1.2, label="décalage 512")
        ax.set(title=nom, xlabel="Décalage", ylabel="Autocorrélation", ylim=(-1.1, 1.1))
        ax.legend(fontsize=9)
    enregistrer(fig, dossier, "autocorrelation.png")

    print("  Test du χ² d'uniformité (N = 100 000, 10 classes)")
    for nom, params in GENERATEURS.items():
        chi2, p = g.chi2_uniform_test(g.LCG(1, *params), 100_000)
        print(f"    {nom:8} χ² = {chi2:7.2f}   p = {p:.4f}")


# ============================================================
#  EXPÉRIENCE 2 : ESTIMATION DE π ET DE L'INTÉGRALE
# ============================================================

def experience_2(dossier, rapide):
    N = 5000  # même N pour tous les générateurs, sinon les dispersions ne sont pas comparables
    print(f"\nExpérience 2 : distribution de {K} estimations (N = {N})")

    cas = [
        ("π", pi, g.monte_carlo_pi, g.monte_carlo_pi_numpy, "histogramme_pi.png"),
        ("intégrale", g.INTEGRAL_EXACT, g.monte_carlo_integral, g.monte_carlo_integral_numpy,
         "histogramme_integrale.png"),
    ]
    for titre, exact, estimateur, estimateur_numpy, fichier in cas:
        resultats = {nom: g.repeat(estimateur, p, N, K) for nom, p in GENERATEURS.items()}
        resultats["PCG64"] = g.repeat_numpy(estimateur_numpy, N, K)

        toutes = np.concatenate(list(resultats.values()))
        classes = np.linspace(toutes.min(), toutes.max(), 26)  # mêmes classes pour tous
        fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharex=True, sharey=True)
        for ax, (nom, r) in zip(axes, resultats.items()):
            print(f"  {titre:9} {nom:8} moyenne = {r.mean():.4f}   écart-type = {r.std(ddof=1):.4f}")
            ax.hist(r, bins=classes, color=COULEURS[nom], alpha=0.7)
            ax.axvline(exact, color="black", linestyle="--", label="valeur exacte")
            ax.set(title=nom, xlabel="Valeur estimée")
        axes[0].set_ylabel("Nombre d'estimations")
        axes[0].legend(fontsize=9)
        enregistrer(fig, dossier, fichier)


# ============================================================
#  EXPÉRIENCE 3 : CONVERGENCE
# ============================================================

def experience_3(dossier, rapide):
    Ns = np.logspace(2, 4 if rapide else 6, 9 if rapide else 18, dtype=int).tolist()
    print(f"\nExpérience 3 : convergence de l'estimateur de π (N de {Ns[0]} à {Ns[-1]})")

    erreur, dispersion = {}, {}
    for nom in COULEURS:
        runs = [g.repeat_numpy(g.monte_carlo_pi_numpy, N, K) if nom == "PCG64"
                else g.repeat(g.monte_carlo_pi, GENERATEURS[nom], N, K) for N in Ns]
        erreur[nom] = [abs(r.mean() - pi) for r in runs]
        dispersion[nom] = [r.std() for r in runs]
        print(f"  {nom:8} N = {Ns[-1]} : erreur = {erreur[nom][-1]:.5f}   "
              f"écart-type = {dispersion[nom][-1]:.5f}")

    theorie = np.sqrt(pi * (4 - pi) / np.array(Ns))
    for donnees, reference, ylabel, fichier in [
        (erreur, theorie / np.sqrt(K), r"$|\hat{\pi}_k - \pi|$", "convergence.png"),
        (dispersion, theorie, r"$\sigma(\hat{\pi})$", "dispersion.png"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for nom, valeurs in donnees.items():
            ax.loglog(Ns, valeurs, "o-", color=COULEURS[nom], label=nom)
        ax.loglog(Ns, reference, "--", color="black", label=r"théorie, $O(N^{-1/2})$")
        ax.set(xlabel="N", ylabel=ylabel)
        ax.legend(fontsize=9)
        enregistrer(fig, dossier, fichier)


# ============================================================
#  EXPÉRIENCE 4 : BIAIS DE LCG_NR
# ============================================================

def experience_4(dossier, rapide):
    Ns = np.logspace(2, 4 if rapide else 6, 10 if rapide else 20, dtype=int).tolist()
    print(f"\nExpérience 4 : LCG_NR s'écarte-t-il de π ? (N de {Ns[0]} à {Ns[-1]})")

    generateur = g.LCG(1, *g.NR)
    z = [g.z_score([g.monte_carlo_pi(generateur, N) for _ in range(K)], pi) for N in Ns]
    print(f"  |z| maximal = {max(map(abs, z)):.2f}, "
          f"valeurs hors de ±2 : {sum(abs(v) > 2 for v in z)} sur {len(z)}")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.semilogx(Ns, z, "o-", color="royalblue", label="LCG_NR")
    ax.axhline(0, color="black", lw=1)
    ax.axhline(2, color="red", linestyle="--", label="seuil ±2")
    ax.axhline(-2, color="red", linestyle="--")
    ax.set(xlabel="N", ylabel="z-score de l'estimation de π")
    ax.legend(fontsize=9)
    enregistrer(fig, dossier, "zscore_nr.png")


EXPERIENCES = {1: experience_1, 2: experience_2, 3: experience_3, 4: experience_4}


def main():
    parser = argparse.ArgumentParser(description="Expériences du TIPE sur les générateurs pseudo-aléatoires")
    parser.add_argument("--rapide", action="store_true", help="version courte, pour tester")
    parser.add_argument("--exp", type=int, choices=EXPERIENCES, help="ne lancer qu'une expérience")
    args = parser.parse_args()

    dossier = Path("figures_rapide" if args.rapide else "figures")
    dossier.mkdir(exist_ok=True)
    for numero, experience in EXPERIENCES.items():
        if args.exp in (None, numero):
            experience(dossier, args.rapide)


if __name__ == "__main__":
    main()
