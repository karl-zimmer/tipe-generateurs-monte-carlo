"""Générateurs congruentiels linéaires, tests de qualité et estimateurs Monte-Carlo."""

from math import erf, pi, sqrt

import numpy as np
from scipy.stats import chisquare

INTEGRAL_EXACT = sqrt(pi) / 2 * erf(1)

# Paramètres (a, c, m) des trois générateurs étudiés
BAD = (5, 1, 2**8)
MED = (5, 1, 2**32)
NR = (1664525, 1013904223, 2**32)


class LCG:
    """Générateur Congruentiel Linéaire (LCG) : x_{n+1} = (a·x_n + c) mod m."""

    def __init__(self, seed, a, c, m):
        self.x = seed
        self.a = a
        self.c = c
        self.m = m

    def generate(self, N):
        """Renvoie les N valeurs suivantes, ramenées dans [0, 1[."""
        x, a, c, m = self.x, self.a, self.c, self.m
        out = []
        for _ in range(N):
            x = (a * x + c) % m
            out.append(x)
        self.x = x
        return np.array(out) / m


# ============================================================
#  QUALITÉ DES GÉNÉRATEURS
# ============================================================

def verify_period(a, c, m, seed=0):
    """Nombre d'itérations avant de retrouver la graine (None si on n'y revient jamais)."""
    x = seed
    for steps in range(1, m + 1):
        x = (a * x + c) % m
        if x == seed:
            return steps
    return None


def autocorr_fft(x, max_lag):
    """Autocorrélation normalisée pour les décalages 0 à max_lag, calculée par FFT."""
    x = np.asarray(x, dtype=float) - np.mean(x)
    n = len(x)
    ft = np.fft.rfft(x, n=2 * n)
    ac = np.fft.irfft(ft * np.conj(ft))
    if ac[0] == 0:
        return np.zeros(max_lag + 1)
    return ac[:max_lag + 1] / ac[0]


def chi2_uniform_test(generator, N, k_bins=10):
    """Test du khi-deux d'uniformité sur [0, 1[ : renvoie (statistique, p-value)."""
    observed, _ = np.histogram(generator.generate(N), bins=k_bins, range=(0, 1))
    return chisquare(observed)


# ============================================================
#  MONTE-CARLO
# ============================================================

def monte_carlo_pi(generator, N):
    """Estimation de π : proportion de points du carré unité dans le quart de disque."""
    vals = generator.generate(2 * N)
    return 4 * np.mean(vals[0::2]**2 + vals[1::2]**2 <= 1)


def monte_carlo_integral(generator, N):
    """Estimation de ∫₀¹ e^{-x²} dx."""
    return np.mean(np.exp(-generator.generate(N)**2))


def monte_carlo_pi_numpy(N, seed=None):
    """Même estimation de π avec le générateur de référence PCG64 de NumPy."""
    rng = np.random.default_rng(np.random.PCG64(seed))
    return 4 * np.mean(rng.random(N)**2 + rng.random(N)**2 <= 1)


def monte_carlo_integral_numpy(N, seed=None):
    """Même estimation de l'intégrale avec PCG64."""
    rng = np.random.default_rng(np.random.PCG64(seed))
    return np.mean(np.exp(-rng.random(N)**2))


def make_seeds(seed_base, m, k):
    """k graines équiréparties dans [0, m[."""
    step = max(1, m // k)
    return [(seed_base + i * step) % m for i in range(k)]


def repeat(estimator, params, N, k=50):
    """Répète un estimateur avec k graines différentes du même LCG."""
    a, c, m = params
    return np.array([estimator(LCG(s, a, c, m), N) for s in make_seeds(0, m, k)])


def repeat_numpy(estimator, N, k=50):
    """Répète un estimateur PCG64 avec les graines 0 à k-1."""
    return np.array([estimator(N, seed=i) for i in range(k)])


def z_score(runs, true_value):
    """Écart entre la moyenne des répétitions et la vraie valeur, en erreurs standard.

    L'erreur standard d'une moyenne de k répétitions est sigma / sqrt(k).
    """
    standard_error = np.std(runs, ddof=1) / sqrt(len(runs))
    return 0.0 if standard_error == 0 else (np.mean(runs) - true_value) / standard_error
