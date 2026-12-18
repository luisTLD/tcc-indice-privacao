"""Medidas de comparação dos índices: exemplos à mão."""
import unittest

import numpy as np
import pandas as pd

import medidas
from config import RES_COMPARACAO
from indices import PESOS_IGUAIS, PRIVACOES, censo, privacoes


class Medidas(unittest.TestCase):
    def test_informacao_retida(self):
        """Índice (1; 2; 3) e três privações:
        - (1; 2; 3): correlação 1;
        - (3; 2; 1): correlação -1;
        - (1; 3; 2): produtos dos desvios, (-1)(-1) + 0 * 1 + 1 * 0 = 1, sobre a raiz de 2 * 2 = 2: correlação 0,5.
        Média dos quadrados: (1 + 1 + 0,25) / 3 = 0,75."""
        X = np.array([[1.0, 3, 1], [2, 2, 3], [3, 1, 2]])
        self.assertAlmostEqual(medidas.info_retida([1, 2, 3], X), 0.75)

    def test_discriminante(self):
        """1. Dez valores, um em cada classe: entropia ln 10, dividida por ln 10 = 1.
        2. Metade na primeira classe e metade na última: ln 2 / ln 10 = 0,6931 / 2,3026 = 0,3010.
        3. Três quartos e um quarto: 0,75 * ln(4/3) + 0,25 * ln 4 = 0,2158 + 0,3466 = 0,5623; / 2,3026 = 0,2442."""
        self.assertAlmostEqual(medidas.discriminante(np.linspace(0, 1, 10)), 1.0)
        self.assertAlmostEqual(medidas.discriminante([0, 7, 7, 0]), 0.3010, places=4)
        self.assertAlmostEqual(medidas.discriminante([5, 5, 5, 9]), 0.2442, places=4)

    def test_diferenca_de_posicao(self):
        """Ordens opostas de três: |1 - 3| + |2 - 2| + |3 - 1| = 4; média 4/3.
        Com empate, (10; 10; 20) tem posições 1,5; 1,5; 3, contra 1; 2; 3: (0,5 + 0,5 + 0) / 3 = 1/3."""
        self.assertAlmostEqual(medidas.dif_posicao([1, 2, 3], [3, 2, 1]), 4 / 3)
        self.assertAlmostEqual(medidas.dif_posicao([10, 10, 20], [1, 2, 3]), 1 / 3)

    def test_vetores_sorteados(self):
        """A conta feita para todos os vetores de uma vez é a de compara_par, vetor a vetor; e os próprios pesos iguais não
        trocam nada."""
        X = privacoes(censo(2022))[PRIVACOES]
        W = medidas.sorteia_pesos(8, np.random.default_rng(1))
        W = np.vstack([PESOS_IGUAIS[PRIVACOES], W])
        spearman, trocas = medidas.compara_com_iguais(X.to_numpy(float), W)
        self.assertAlmostEqual(spearman[0], 1)
        self.assertEqual(trocas[0], 0)
        iguais = X @ PESOS_IGUAIS[PRIVACOES]
        for w, s, t in zip(W, spearman, trocas):
            par = medidas.compara_par(iguais, X @ pd.Series(w, PRIVACOES))
            self.assertAlmostEqual(s, par["spearman"])
            self.assertEqual(t, 39 - par["tres_piores_em_comum_de_39"])

    def test_tamanho_da_lista(self):
        """Com 3 por região, as trocas são as do concordancia.csv."""
        t = pd.read_csv(RES_COMPARACAO / "listas_tamanho.csv").query("por_regiao == 3").set_index(["ano", "indice"]).trocas
        c = pd.read_csv(RES_COMPARACAO / "concordancia.csv").query("indice_a == 'iguais'").set_index(["ano", "indice_b"])
        self.assertEqual(t.to_dict(), (39 - c.tres_piores_em_comum_de_39).to_dict())


if __name__ == "__main__":
    unittest.main()
