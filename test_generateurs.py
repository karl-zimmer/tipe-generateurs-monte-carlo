"""Tests : python -m unittest -v"""

import unittest
from math import pi

import numpy as np

import generateurs as g


class TestLCG(unittest.TestCase):
    def test_premieres_valeurs(self):
        # x1 = 5*1 + 1 = 6, x2 = 5*6 + 1 = 31, x3 = 5*31 + 1 = 156
        np.testing.assert_array_equal(g.LCG(1, *g.BAD).generate(3) * 256, [6, 31, 156])

    def test_deux_appels_prolongent_la_meme_suite(self):
        a, b = g.LCG(1, *g.NR), g.LCG(1, *g.NR)
        np.testing.assert_array_equal(np.concatenate([a.generate(10), a.generate(5)]), b.generate(15))

    def test_valeurs_dans_0_1(self):
        for params in (g.BAD, g.MED, g.NR):
            v = g.LCG(1, *params).generate(5000)
            self.assertTrue((v >= 0).all() and (v < 1).all())


class TestPeriode(unittest.TestCase):
    def test_periode_maximale_si_hull_dobell(self):
        for m in (16, 64, 256, 1024, 4096):
            self.assertEqual(g.verify_period(5, 1, m), m)

    def test_periode_plus_courte_sinon(self):
        # a - 1 = 2 n'est pas divisible par 4 alors que m l'est : condition violée
        self.assertLess(g.verify_period(3, 1, 16), 16)

    def test_graine_jamais_retrouvee(self):
        # 0 -> 1 -> 3 -> 7 -> 15 -> 15 ...
        self.assertIsNone(g.verify_period(2, 1, 16))


class TestQualite(unittest.TestCase):
    def test_autocorrelation_revele_la_periode_de_bad(self):
        self.assertGreater(g.autocorr_fft(g.LCG(1, *g.BAD).generate(4096), 256)[256], 0.9)
        self.assertLess(abs(g.autocorr_fft(g.LCG(1, *g.NR).generate(4096), 256)[256]), 0.1)


class TestMonteCarlo(unittest.TestCase):
    def test_estimations_proches_des_valeurs_exactes(self):
        self.assertAlmostEqual(g.monte_carlo_pi(g.LCG(1, *g.NR), 100_000), pi, delta=0.02)
        self.assertAlmostEqual(g.monte_carlo_integral(g.LCG(1, *g.NR), 100_000), g.INTEGRAL_EXACT, delta=0.005)

    def test_z_score_utilise_l_erreur_standard(self):
        # moyenne 2, écart-type 1, 4 valeurs : erreur standard 0,5, donc z = (2 - 1) / 0,5
        runs = 2 + np.array([-1, -1, 1, 1]) * np.sqrt(3) / 2
        self.assertAlmostEqual(g.z_score(runs, 1), 2.0)


if __name__ == "__main__":
    unittest.main()
