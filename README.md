# Générateurs pseudo-aléatoires et convergence de simulations Monte-Carlo

TIPE, CPGE MPI (2025-2026). Python, NumPy, SciPy, Matplotlib.

## Objectif
Comparer trois générateurs congruentiels linéaires (LCG) au générateur PCG64
de NumPy et mesurer l'impact du générateur sur la convergence de simulations
Monte-Carlo (estimation de π et de l'intégrale de exp(-x²) sur [0,1]).

## Méthode
- Implémentation de 3 LCG (BAD : a=5, m=2^8 ; MED : a=5, m=2^32 ; NR : a=1664525, c=1013904223, m=2^32).
- Vérification empirique de la période (Hull-Dobell).
- Qualité : diagrammes spectraux 2D/3D, autocorrélation (FFT), test du χ².
- Convergence : erreur et dispersion de l'estimateur en fonction de N, comparées à la référence en O(N^-1/2).

## Limites
- 50 répétitions par configuration, une seule famille de générateurs (LCG).
- Deux problèmes d'estimation seulement (π et une intégrale).
- Test du χ² sensible au nombre de classes pour les petites périodes.
- Un LCG est prévisible : il ne convient pas à la cryptographie.

## Utilisation
pip install -r requirements.txt
python src/tipe_monte_carlo.py
