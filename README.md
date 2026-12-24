# Générateurs pseudo-aléatoires et simulations Monte-Carlo

[![tests](https://github.com/karl-zimmer/tipe-generateurs-monte-carlo/actions/workflows/tests.yml/badge.svg)](https://github.com/karl-zimmer/tipe-generateurs-monte-carlo/actions/workflows/tests.yml)

Que vaut une simulation quand son générateur de nombres aléatoires est mauvais ? Ce projet en Python estime π avec quatre générateurs et compare les résultats.

**Avec un mauvais générateur, la simulation converge vers une valeur fausse, et ajouter des points n'y change rien.**

Projet de recherche réalisé en classe préparatoire (TIPE, 2025-2026).

## Résultats

Estimation de π avec un million de points, en moyenne sur 50 répétitions :

| Générateur | π estimé | Erreur |
|---|---:|---:|
| LCG_BAD | 3,1094 | 0,0322 |
| LCG_MED | 3,0884 | 0,0532 |
| LCG_NR | 3,1416 | 0,00004 |
| PCG64 | 3,1418 | 0,0002 |

- **LCG_BAD** : générateur congruentiel linéaire (LCG) à période très courte, 256 valeurs.
- **LCG_MED** : LCG à longue période, mais au multiplicateur trop petit.
- **LCG_NR** : LCG aux paramètres tirés de *Numerical Recipes*.
- **PCG64** : générateur par défaut de NumPy, qui sert de référence.

L'erreur devrait suivre la droite théorique en pointillés. Pour LCG_BAD et LCG_MED, elle se stabilise :

![Erreur sur π en fonction du nombre de points](figures/convergence.png)

L'écart entre LCG_NR et PCG64 n'est pas significatif : le hasard seul explique une erreur d'environ 0,0002.

### D'où vient l'erreur

Chaque point a pour coordonnées deux valeurs successives du générateur. Elles devraient remplir le carré au hasard. Pour LCG_BAD et LCG_MED, elles s'alignent sur cinq segments : chaque valeur permet de prédire la suivante.

![Valeurs successives des trois LCG](figures/spectral_2d.png)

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

- `python experiences.py --rapide` prend une dizaine de secondes et enregistre les figures dans `figures_rapide/`.
- `python experiences.py` lance la version complète, en 6 minutes environ. Ses figures sont dans [`figures/`](figures).
- `python -m unittest -v` lance les tests.

## Méthode

Un LCG calcule x<sub>n+1</sub> = (a·x<sub>n</sub> + c) mod m, avec ici :

- LCG_BAD : a = 5, c = 1, m = 2<sup>8</sup>
- LCG_MED : a = 5, c = 1, m = 2<sup>32</sup>
- LCG_NR : a = 1664525, c = 1013904223, m = 2<sup>32</sup>

Les générateurs et les tests de qualité sont dans [`generateurs.py`](generateurs.py), les quatre expériences dans [`experiences.py`](experiences.py) :

1. **Structure** : période comparée au théorème de Hull-Dobell, valeurs successives en 2D et 3D, autocorrélation, test du χ².
2. **Distribution** : 50 estimations de π et de l'intégrale de exp(-x²) sur [0, 1].
3. **Convergence** : erreur et dispersion en fonction du nombre de points, comparées à la théorie en O(N<sup>-1/2</sup>).
4. **Biais de LCG_NR** : écart à π mesuré par un z-score.

## Limites

- Une seule famille de générateurs (LCG) et deux problèmes d'estimation.
- Le test du χ² vérifie que les valeurs sont bien réparties, pas qu'elles sont indépendantes : LCG_MED le réussit malgré ses défauts.
- Un LCG est prévisible : il ne faut jamais l'utiliser en cryptographie.
