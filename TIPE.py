import numpy as np
import matplotlib.pyplot as plt
from math import pi, sqrt, erf
import matplotlib.ticker as mticker
from scipy.stats import chisquare

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 10
})

# ============================================================
#                PARAMÈTRES VISUELS
# ============================================================

POINT_SIZE_2D = 5
POINT_SIZE_3D = 8
ALPHA_2D      = 0.6
ALPHA_3D      = 0.45

# ============================================================
#                CONSTANTES
# ============================================================

INTEGRAL_EXACT = sqrt(pi) / 2 * erf(1)

# ============================================================
#                LCG
# ============================================================

class LCG:
    """Générateur Congruentiel Linéaire (LCG) : x_{n+1} = (a·x_n + c) mod m."""
    def __init__(self, seed, a, c, m):
        self.seed = seed
        self.x    = seed
        self.a    = a
        self.c    = c
        self.m    = m

    def reset(self, seed=None):
        if seed is not None:
            self.seed = seed
        self.x = self.seed

    def generate(self, N):
        out     = np.empty(N)
        x       = self.x
        a, c, m = self.a, self.c, self.m
        for i in range(N):
            x      = (a * x + c) % m
            out[i] = x / m
        self.x = x
        return out

bad_params = (5,       1,          2**8)
med_params = (5,       1,          2**32)
nr_params  = (1664525, 1013904223, 2**32)


# ============================================================
#  VÉRIFICATION EMPIRIQUE DE LA PÉRIODE (Hull-Dobell)
# ============================================================

def verify_period(a, c, m, seed=0):
    x = seed
    for steps in range(1, m + 2):
        x = (a * x + c) % m
        if x == seed:
            return steps
    return None

for m_test in [16, 64, 256, 1024, 4096]:
    p  = verify_period(5, 1, m_test)
    ok = "✓" if p == m_test else "✗"
    print(f"  {m_test:>8}  │  {p:>8}  │  {ok}")

# =====================
#  AUTOCORRÉLATION FFT 
# =====================

def autocorr_fft(x, max_lag):

    x  = np.asarray(x, dtype=float) - np.mean(x)
    n  = len(x)
    ft = np.fft.rfft(x, n=2 * n)          
    ac = np.fft.irfft(ft * np.conj(ft))
    if ac[0] == 0:
        return np.zeros(max_lag + 1)
    return ac[:max_lag + 1] / ac[0]       


# ============================================================
#  VISUALISATION
# ============================================================

def plot_pairs(values, title, color):
    plt.figure(figsize=(7, 7))
    plt.scatter(values[:-1], values[1:], s=POINT_SIZE_2D,
                alpha=ALPHA_2D, color=color, edgecolors="none")
    plt.xlabel(r"$x_n$"); plt.ylabel(r"$x_{n+1}$")
    plt.title(title, fontweight="bold")
    plt.xlim(0, 1); plt.ylim(0, 1); plt.grid(alpha=0.25)
    plt.tight_layout(); plt.show()


def spectral_test_3d(generator, N=8000):
    v = generator.generate(N)
    return v[:-2], v[1:-1], v[2:]


def plot_3d_spectral(x, y, z, title, color):
    fig = plt.figure(figsize=(8, 7))
    ax  = fig.add_subplot(111, projection="3d")
    ax.scatter(x, y, z, s=POINT_SIZE_3D, alpha=ALPHA_3D, c=color, edgecolors="none")
    ax.set_xlabel(r"$x_n$"); ax.set_ylabel(r"$x_{n+1}$"); ax.set_zlabel(r"$x_{n+2}$")
    ax.set_title(title, fontweight="bold")
    ax.view_init(elev=25, azim=35)
    plt.tight_layout(); plt.show()


# ============================================================
#  MONTE CARLO
# ============================================================

def monte_carlo_pi(generator, N):
    """Estimation de π par Monte-Carlo"""
    vals = generator.generate(2 * N)
    return 4 * np.mean(vals[0::2]**2 + vals[1::2]**2 <= 1)


def monte_carlo_integral(generator, N):
    """Estimation de ∫₀¹ e^{-x²} dx."""
    return np.mean(np.exp(-generator.generate(N)**2))


def monte_carlo_pi_numpy(N, seed=None):
    """Référence NumPy PCG64"""
    rng = np.random.default_rng(np.random.PCG64(seed))
    return 4 * np.mean(rng.random(N)**2 + rng.random(N)**2 <= 1)


def monte_carlo_integral_numpy(N, seed=None):
    """Référence NumPy PCG64"""
    rng = np.random.default_rng(np.random.PCG64(seed))
    return np.mean(np.exp(-rng.random(N)**2))


# ============================================================
#  GRAINES UNIFORMÉMENT RÉPARTIES
# ============================================================

def make_seeds(seed_base, m, k):
    """
    Génère k graines équiréparties dans [0, m[."""
    step = max(1, m // k)
    return [(seed_base + i * step) % m for i in range(k)]


def repeat_pi(a, c, m, seed, N, k=50):
    seeds = make_seeds(seed, m, k)
    return np.array([monte_carlo_pi(LCG(s, a, c, m), N) for s in seeds])


def repeat_integral(a, c, m, seed, N, k=50):
    seeds = make_seeds(seed, m, k)
    return np.array([monte_carlo_integral(LCG(s, a, c, m), N) for s in seeds])


def mse(estimates, true_val=pi):
    return np.mean((estimates - true_val)**2)


def confidence_interval(data):
    data = np.asarray(data)
    mean = np.mean(data)
    se   = np.std(data, ddof=1) / np.sqrt(len(data))
    return mean, 1.96 * se


# ============================================================
#  EXPERIENCE 1 — STRUCTURE DES GÉNÉRATEURS
# ============================================================

print("\n\n================ EXPERIENCE 1 — STRUCTURE DES GÉNÉRATEURS ================\n")

bad_gen = LCG(1, *bad_params)
med_gen = LCG(1, *med_params)
nr_gen  = LCG(1, *nr_params)

bad_values = bad_gen.generate(6000)
med_values = med_gen.generate(6000)
nr_values  = nr_gen.generate(6000)

# Diagrammes de dispersion 2D
plot_pairs(bad_values,
           "Spectral 2D - LCG_BAD (a=5, m=2^8)", "red")
plot_pairs(med_values,
           "Spectral 2D - LCG_MED (a=5, m=2^32)", "darkorange")
plot_pairs(nr_values,
           "Spectral 2D - LCG_NR (a=1664525, m=2^32)", "royalblue")

# Diagrammes spectraux 3D
bad_gen.reset(1); med_gen.reset(1); nr_gen.reset(1)
x, y, z = spectral_test_3d(bad_gen)
plot_3d_spectral(x, y, z, "Spectral 3D — LCG_BAD (a=5, m=256)", "red")
x, y, z = spectral_test_3d(med_gen)
plot_3d_spectral(x, y, z, "Spectral 3D — LCG_MED (a=5, m=2^32)", "darkorange")
x, y, z = spectral_test_3d(nr_gen)
plot_3d_spectral(x, y, z, "Spectral 3D — LCG_NR (a=1664525, m=2^32)", "royalblue")


# ============================================================
#  EXPERIENCE 1b — CORRÉLATIONS EN FONCTION DE N
# ============================================================

print("\n================ EXPERIENCE 1b — CORRÉLATIONS vs N/T ================\n")

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
N_values_1b = [50, 128, 256, 512, 5000, 200_000]

for ax, n in zip(axes.flat, N_values_1b):
    bad_gen.reset(1)
    vals = bad_gen.generate(n)
    ac_lag1 = autocorr_fft(vals, max_lag=1)[1] if n > 2 else 0.0
    ax.scatter(vals[:-1], vals[1:], s=2, alpha=0.5, color="red", edgecolors="none")
    ratio = n / 256
    ax.set_title(f"N={n:,}  (N/T={ratio:.2f})",
                 fontsize=9, fontweight="bold")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel(r"$x_n$", fontsize=8); ax.set_ylabel(r"$x_{n+1}$", fontsize=8)

plt.suptitle("LCG_BAD - structure des corrélations selon le rapport N/T\n", fontweight="bold", fontsize=11)
plt.tight_layout(); plt.show()


# ===============================
#  AUTOCORRÉLATION MULTI-LAG FFT
# ===============================

print("\n================ AUTOCORRÉLATION MULTI-LAG ================\n")

bad_gen.reset(1); med_gen.reset(1); nr_gen.reset(1)
bad_long = bad_gen.generate(4096)
med_long = med_gen.generate(4096)
nr_long  = nr_gen.generate(4096)

MAX_LAG = 520
ac_bad = autocorr_fft(bad_long, MAX_LAG)
ac_med = autocorr_fft(med_long, MAX_LAG)
ac_nr  = autocorr_fft(nr_long,  MAX_LAG)

lags_table = [1, 16, 64, 128, 256, 512]
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
lags_plot = np.arange(1, MAX_LAG + 1)

for ax, ac, title, color in [
    (axes[0], ac_bad[1:], "LCG_BAD (a=5, m=256)", "red"),
    (axes[1], ac_med[1:], "LCG_MED (a=5, m=2^32)", "darkorange"),
    (axes[2], ac_nr[1:],  "LCG_NR (a=1664525, m=2^32)", "royalblue"),
]:
    ax.plot(lags_plot, ac, lw=1.1, color=color)
    ax.axvline(256, color="black", linestyle="--", lw=1.5, label="T=256")
    ax.axvline(512, color="black", linestyle=":",  lw=1.0, label="T=512")
    ax.axhline(0,   color="gray",  lw=0.8)
    ax.set_title(title, fontweight="bold", fontsize=9)
    ax.set_xlabel("Lag"); ax.set_ylabel("Autocorrélation")
    ax.set_ylim(-1.1, 1.1); ax.grid(alpha=0.3); ax.legend(fontsize=8)

plt.suptitle("Autocorrélation (FFT) — LCG_BAD, LCG_MED, LCG_NR",
             fontweight="bold", fontsize=10)
plt.tight_layout(); plt.show()

# ============================================================
# TEST DU KHI-DEUX
# ============================================================

def chi2_uniform_test(generator, N, k_bins=10):
    """
    Test du khi-deux pour vérifier l'uniformité sur [0,1[
    """
    data = generator.generate(N)

    observed, _ = np.histogram(data, bins=k_bins, range=(0, 1))
    expected = np.ones(k_bins) * (N / k_bins)

    chi2_stat, p_value = chisquare(observed, f_exp=expected)

    return chi2_stat, p_value


print("\n================ TEST DU KHI-DEUX ================\n")

N_chi2 = 100_000
k_bins = 10

# reset générateurs
bad_gen.reset(1)
med_gen.reset(1)
nr_gen.reset(1)

# tests
chi_bad, p_bad = chi2_uniform_test(bad_gen, N_chi2, k_bins)
chi_med, p_med = chi2_uniform_test(med_gen, N_chi2, k_bins)
chi_nr,  p_nr  = chi2_uniform_test(nr_gen,  N_chi2, k_bins)

# affichage console
print(f"LCG_BAD : χ² = {chi_bad:.2f} | p = {p_bad:.4f}")
print(f"LCG_MED : χ² = {chi_med:.2f} | p = {p_med:.4f}")
print(f"LCG_NR  : χ² = {chi_nr:.2f} | p = {p_nr:.4f}")

# ============================================================
# GRAPHE p-value
# ============================================================

labels = ["LCG_BAD", "LCG_MED", "LCG_NR"]
p_vals = [p_bad, p_med, p_nr]

plt.figure(figsize=(7,4))

bars = plt.bar(labels, p_vals, color=["red", "orange", "blue"])

plt.title("Test du χ²")
plt.ylabel("p-value")
plt.ylim(0, 1)
plt.grid(axis="y", alpha=0.3)

# affichage des valeurs sur les barres
for bar, p in zip(bars, p_vals):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{p:.3f}",
        ha="center",
        va="bottom",
        fontsize=10
    )

plt.tight_layout()
plt.show()


# ============================================================
#  EXPERIENCE 2 — ESTIMATION DE π ET ∫₀¹ e^{-x²} dx
# ============================================================

N_EXP2 = 200_000
K_EXP2 = 50

# =========================
# RÉCUPÉRATION DES DONNÉES
# =========================

bad_runs_pi  = repeat_pi(*bad_params, seed=0, N=N_EXP2, k=K_EXP2)
med_runs_pi  = repeat_pi(*med_params, seed=0, N=N_EXP2, k=K_EXP2)
nr_runs_pi   = repeat_pi(*nr_params,  seed=0, N=N_EXP2, k=K_EXP2)
pcg_runs_pi  = np.array([monte_carlo_pi_numpy(N_EXP2, seed=i) for i in range(K_EXP2)])

bad_runs_int = repeat_integral(*bad_params, seed=0, N=N_EXP2, k=K_EXP2)
med_runs_int = repeat_integral(*med_params, seed=0, N=N_EXP2, k=K_EXP2)
nr_runs_int  = repeat_integral(*nr_params,  seed=0, N=N_EXP2, k=K_EXP2)
pcg_runs_int = np.array([monte_carlo_integral_numpy(N_EXP2, seed=i) for i in range(K_EXP2)])

# ============================================================
# FIGURE 1 — ESTIMATION DE π
# ============================================================

def plot_histograms(datasets, labels, colors, title, xlabel, vline=None):
    plt.figure(figsize=(8, 5))

    for data, label, color in zip(datasets, labels, colors):
        plt.hist(data, bins=60, density=True, alpha=0.5,
                 color=color, label=label)

    if vline is not None:
        plt.axvline(vline, color="black", linestyle="--", lw=2,
                    label="Valeur exacte")

    ax = plt.gca()
    ax.xaxis.set_major_locator(mticker.MaxNLocator(5))
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter('%.2f'))

    plt.title(title, fontweight="bold")
    plt.xlabel(xlabel)
    plt.ylabel("Densité")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.show()
    
bad_vals = repeat_pi(*bad_params, seed=0, N=5000, k=50)
med_vals = repeat_pi(*med_params, seed=0, N=5000, k=50)
nr_vals  = repeat_pi(*nr_params,  seed=0, N=5000, k=50)

plot_histograms(
    datasets=[bad_vals, med_vals, nr_vals, pcg_runs_pi],
    labels=["LCG_BAD", "LCG_MED", "LCG_NR", "PCG64"],
    colors=["red", "darkorange", "royalblue", "green"],
    title="Comparaison des estimations de π selon plusieurs générateurs",
    xlabel="Valeur estimée de π",
    vline=pi
)

# ============================================================
# FIGURE 2 — ESTIMATION DE L’INTÉGRALE
# ============================================================

bad_vals = repeat_integral(*bad_params, seed=0, N=5000, k=50)
med_vals = repeat_integral(*med_params, seed=0, N=5000, k=50)
nr_vals  = repeat_integral(*nr_params,  seed=0, N=5000, k=50)

plot_histograms(
    datasets=[bad_vals, med_vals, nr_vals, pcg_runs_int],
    labels=["LCG_BAD", "LCG_MED", "LCG_NR", "PCG64"],
    colors=["red", "darkorange", "royalblue", "green"],
    title=r"Comparaison des estimations de $\int_{0}^{1} e^{-x^2} \, dx$ selon plusieurs générateurs",
    xlabel="Valeur estimée de l'intégrale",
    vline=INTEGRAL_EXACT
)


# ============================================================
#  EXPERIENCE 3 — CONVERGENCE
# ============================================================

print("\n\n================ EXPERIENCE 3 — CONVERGENCE ================\n")

Ns = np.logspace(2, 6, 18, dtype=int)
K_EXP3 = 50

err_bad, err_med, err_nr, err_pcg = [], [], [], []
std_bad, std_med, std_nr, std_pcg = [], [], [], []

all_nr_runs = []
all_pcg_runs = []

for n in Ns:
    b  = repeat_pi(*bad_params, seed=0, N=n, k=K_EXP3)
    md = repeat_pi(*med_params, seed=0, N=n, k=K_EXP3)
    nr = repeat_pi(*nr_params,  seed=0, N=n, k=K_EXP3)
    p  = np.array([monte_carlo_pi_numpy(n, seed=i) for i in range(K_EXP3)])

    all_nr_runs.append(nr)
    all_pcg_runs.append(p)

    # =========================
    # ERREUR DU MÉTA-ESTIMATEUR
    # =========================
    err_bad.append(abs(np.mean(b)  - pi))
    err_med.append(abs(np.mean(md) - pi))
    err_nr.append( abs(np.mean(nr) - pi))
    err_pcg.append(abs(np.mean(p)  - pi))

    # ===========
    # DISPERSION 
    # ===========
    std_bad.append(np.std(b))
    std_med.append(np.std(md))
    std_nr.append(np.std(nr))
    std_pcg.append(np.std(p))


err_bad = np.array(err_bad)
err_med = np.array(err_med)
err_nr  = np.array(err_nr)
err_pcg = np.array(err_pcg)

std_bad = np.array(std_bad)
std_med = np.array(std_med)
std_nr  = np.array(std_nr)
std_pcg = np.array(std_pcg)

theory_k = np.sqrt(pi * (4 - pi) / Ns) / np.sqrt(K_EXP3)
theory = np.sqrt(pi * (4 - pi) / Ns)

# =========================
# GRAPHIQUE CONVERGENCE
# =========================
plt.figure(figsize=(10, 6))

plt.loglog(Ns, err_bad, "o-", color="red", label="LCG_BAD")
plt.loglog(Ns, err_med, "o-", color="darkorange", label="LCG_MED")
plt.loglog(Ns, err_nr,  "o-", color="royalblue", label="LCG_NR")
plt.loglog(Ns, err_pcg, "o-", color="green", label="PCG64")
plt.loglog(Ns, theory_k, "--", color="black",
           label=r"Référence théorique : $O(N^{-1/2})$")

plt.axvline(256, color="red", linestyle=":", lw=1.5, alpha=0.7,
            label="N = T = 256")

plt.title("Convergence de l’estimateur Monte-Carlo et influence du générateur")
plt.xlabel("N")
plt.ylabel(r"$|\hat{\pi}_k - \pi|$")
plt.grid(True, which="both", alpha=0.3)
plt.legend(fontsize=8)
plt.tight_layout()
plt.show()

# =====================
# GRAPHIQUE DISPERSION 
# =====================
plt.figure(figsize=(10, 6))

plt.loglog(Ns, std_bad, "o-", color="red", label="LCG_BAD")
plt.loglog(Ns, std_med, "o-", color="darkorange", label="LCG_MED")
plt.loglog(Ns, std_nr,  "o-", color="royalblue", label="LCG_NR")
plt.loglog(Ns, std_pcg, "o-", color="green", label="PCG64")

plt.loglog(Ns, theory, "--", color="black",
           label=r"Référence théorique : $O(N^{-1/2})$")
plt.axvline(256, color="red", linestyle=":", lw=1.5, alpha=0.7,
            label="N = T = 256")

plt.title("Dispersion des estimateurs — diagnostic des générateurs")
plt.xlabel("N")
plt.ylabel(r"$\sigma(\hat{\pi})$")
plt.grid(True, which="both", alpha=0.3)
plt.legend(fontsize=8)
plt.tight_layout()
plt.show()

# ============================================================
# EXPERIENCE 4 — SEUIL DE DÉGRADATION vs π
# ============================================================

nr_gen = LCG(1, *nr_params) 

def compute_z_curve_true(generator_func, true_value, Ns, k=50):
    z_vals = []

    for N in Ns:
        runs = np.array([generator_func(N) for _ in range(k)])

        X = np.mean(runs)   # estimation de la variable
        mu = true_value     # moyenne théorique (π ici)
        sigma = np.std(runs, ddof=1)  # écart-type des X_i

        if sigma == 0:
            z_vals.append(0.0)
        else:
            z = (X - mu) / sigma
            z_vals.append(z)

    return np.array(z_vals)


Ns_z = np.logspace(2, 6, 20, dtype=int)
k_z = 50

def nr_pi(N):
    return monte_carlo_pi(nr_gen, N)

z_curve = compute_z_curve_true(nr_pi, pi, Ns_z, k=k_z)

# ============================================================
# GRAPHIQUE
# ============================================================

plt.figure(figsize=(9, 5))

plt.semilogx(Ns_z, z_curve, "o-", color="royalblue",
             label="LCG_NR vs π")

plt.axhline(0, color="black", linewidth=1)
plt.axhline(2, color="red", linestyle="--", label="±2σ seuil")
plt.axhline(-2, color="red", linestyle="--")

plt.title("Seuil de dégradation — LCG_NR vs π")
plt.xlabel("N")
plt.ylabel("Z-score")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()