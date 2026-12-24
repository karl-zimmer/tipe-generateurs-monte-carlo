# Générateurs pseudo-aléatoires et simulations Monte-Carlo

[![tests](https://github.com/karl-zimmer/tipe-generateurs-monte-carlo/actions/workflows/tests.yml/badge.svg)](https://github.com/karl-zimmer/tipe-generateurs-monte-carlo/actions/workflows/tests.yml)

Un mauvais générateur pseudo-aléatoire peut fausser une simulation sans provoquer d'erreur visible. Ce projet compare trois générateurs congruentiels linéaires (LCG) au générateur PCG64 de NumPy, puis mesure leur effet sur deux estimations Monte-Carlo : π et l'intégrale de exp(-x²) sur [0, 1].

TIPE réalisé en CPGE MPI (2025-2026).

## Générateurs étudiés

Un LCG calcule x<sub>n+1</sub> = (a·x<sub>n</sub> + c) mod m.

| Nom | a | c | m | Particularité |
|---|---:|---:|---:|---|
| LCG_BAD | 5 | 1 | 2<sup>8</sup> | Période très courte (256) |
| LCG_MED | 5 | 1 | 2<sup>32</sup> | Longue période, mais multiplicateur trop petit |
| LCG_NR | 1664525 | 1013904223 | 2<sup>32</sup> | Paramètres de *Numerical Recipes* |

## Résultats

### Une longue période ne suffit pas

Chaque point a pour coordonnées deux valeurs successives. Avec a = 5, les points s'alignent sur cinq segments, même avec une période de 2<sup>32</sup> : chaque valeur permet presque de prédire la suivante.

![Valeurs successives des trois LCG](figures/spectral_2d.png)

### Un mauvais générateur converge vers une mauvaise valeur

L'erreur sur π devrait diminuer en O(N<sup>-1/2</sup>). C'est le cas pour LCG_NR et PCG64. Pour LCG_BAD et LCG_MED, elle se stabilise : ajouter des points ne corrige plus rien.

| Générateur | Erreur moyenne sur π (N = 10<sup>6</sup>) | Test du χ² (p-value) |
|---|---:|---:|
| LCG_BAD | 0,0322 | < 0,0001 |
| LCG_MED | 0,0532 | 0,27 |
| LCG_NR | 0,00004 | 0,75 |
| PCG64 | 0,0002 | non testé |

![Erreur sur π en fonction du nombre de points](figures/convergence.png)

L'écart entre LCG_NR et PCG64 n'est pas significatif : les deux erreurs sont de l'ordre de la fluctuation attendue avec 50 répétitions.

## Tester

Il faut Python 3 et Git.

```bash
git clone https://github.com/karl-zimmer/tipe-generateurs-monte-carlo.git
cd tipe-generateurs-monte-carlo
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python experiences.py --rapide
```

Sous Windows, remplacer les lignes 3 et 4 par `python -m venv .venv` puis `.venv\Scripts\activate`.

La version rapide prend une dizaine de secondes et enregistre ses figures dans `figures_rapide/`.

| Commande | Effet |
|---|---|
| `python experiences.py` | Version complète, environ 6 minutes (figures de cette page) |
| `python experiences.py --exp 3` | Une seule expérience, de 1 à 4 |
| `python -m unittest -v` | Tests automatiques |

## Contenu

| Fichier | Rôle |
|---|---|
| [`generateurs.py`](generateurs.py) | LCG, mesure de période, tests de qualité, estimateurs |
| [`experiences.py`](experiences.py) | Les quatre expériences et leurs figures |
| [`test_generateurs.py`](test_generateurs.py) | Tests automatiques |
| [`figures/`](figures) | Figures de la version complète |

## Méthode

- **Période** : mesurée par itération et comparée au théorème de Hull-Dobell.
- **Qualité** : diagrammes 2D et 3D des valeurs successives, autocorrélation par FFT, test du χ² d'uniformité.
- **Convergence** : 50 répétitions par configuration ; erreur et dispersion comparées à la théorie, en O(N<sup>-1/2</sup>).

## Limites

- Une seule famille de générateurs (LCG) et deux problèmes d'estimation.
- Le test du χ² vérifie l'uniformité des valeurs, pas leur indépendance : LCG_MED le réussit malgré ses défauts.
- Un LCG est prévisible : il ne faut jamais l'utiliser en cryptographie.
