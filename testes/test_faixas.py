"""A porcentagem de pobres tirada da tabela de faixas de rendimento: exemplos à mão.

Dois municípios e três faixas: até R$ 100, de R$ 100 a R$ 200 e mais de R$ 200 (aberta).
    A: 10, 20 e 70 pessoas (100 no total)        acumulado: 10% até R$ 100 e 30% até R$ 200
    B: 50, 0 e 50 pessoas (100 no total)         acumulado: 50% até R$ 100 e 50% até R$ 200
"""
import unittest

import numpy as np
import pandas as pd

from faixas import interp_cdf

PESSOAS = pd.DataFrame([[10, 20, 70], [50, 0, 50]], index=["A", "B"])
LIMITES = [100, 200]


class Faixas(unittest.TestCase):
    def test_linha_no_meio_de_uma_faixa(self):
        # R$ 150 é a metade da segunda faixa. A: 10% + metade de 20% = 20%. B: 50% + metade de 0% = 50%
        np.testing.assert_allclose(interp_cdf(PESSOAS, LIMITES, 150), [20, 50])

    def test_linha_dentro_da_primeira_faixa(self):
        # R$ 25 é um quarto da primeira faixa, que começa em zero. A: 10% / 4 = 2,5%. B: 50% / 4 = 12,5%
        np.testing.assert_allclose(interp_cdf(PESSOAS, LIMITES, 25), [2.5, 12.5])

    def test_linha_no_limite_nao_interpola(self):
        np.testing.assert_allclose(interp_cdf(PESSOAS, LIMITES, 100), [10, 50])
        np.testing.assert_allclose(interp_cdf(PESSOAS, LIMITES, 200), [30, 50])

    def test_com_as_pessoas_sem_rendimento(self):
        # mais 25 pessoas sem rendimento em A e nenhuma em B. A: (25 + 10 + metade de 20) / 125 = 45 / 125 = 36%
        sem_rendimento = pd.Series([25, 0], index=["A", "B"])
        np.testing.assert_allclose(interp_cdf(PESSOAS, LIMITES, 150, sem_rendimento), [36, 50])

    def test_linha_na_faixa_aberta_para(self):
        with self.assertRaises(AssertionError):               # acima de R$ 200 não há limite para interpolar
            interp_cdf(PESSOAS, LIMITES, 250)


if __name__ == "__main__":
    unittest.main()
