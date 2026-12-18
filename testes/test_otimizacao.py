"""Pesos otimizados: exemplos à mão do BoD e das funções objetivo, e as restrições dos pesos."""
import unittest

import numpy as np

import pesos_otimizados as po
from config import LIM_DIM, SEMENTE

# três unidades e duas dimensões de um indicador cada; maior = melhor
UNIDADES = np.array([[1.0, 0.5], [0.5, 1.0], [0.4, 0.4]])
DUAS_DIMENSOES = [[0], [1]]


class Bod(unittest.TestCase):
    def test_sem_limite(self):
        """Cada unidade maximiza a1 * w1 + a2 * w2, com w1 + 0,5 * w2 <= 1 e 0,5 * w1 + w2 <= 1 (as duas primeiras unidades).
        Unidade 1: w = (1; 0) dá 1. Unidade 2: w = (0; 1) dá 1. Unidade 3: somando as duas restrições,
        1,5 * (w1 + w2) <= 2, logo w1 + w2 <= 4/3, e o escore é 0,4 * 4/3 = 8/15."""
        ci, _ = po.bod(UNIDADES, UNIDADES, DUAS_DIMENSOES, (0.0, 1.0))
        np.testing.assert_allclose(ci, [1, 1, 8 / 15])

    def test_limite_que_aperta(self):
        """Nenhuma dimensão passa de 60% do escore. Unidade 1, (1; 0,5): w1 <= 0,6 * (w1 + 0,5 * w2) dá w2 >= (4/3) * w1. Na
        restrição 0,5 * w1 + w2 <= 1: (1/2 + 4/3) * w1 = 1, w1 = 6/11 e w2 = 8/11. Escore: 6/11 + 4/11 = 10/11, com 60% da
        primeira dimensão e 40% da segunda."""
        ci, w = po.bod(UNIDADES[:1], UNIDADES, DUAS_DIMENSOES, (0.0, 0.6))
        np.testing.assert_allclose(ci, [10 / 11])
        np.testing.assert_allclose(w, [[6 / 11, 8 / 11]])

    def test_partes_iguais(self):
        """Metade do escore em cada dimensão. Unidade 1: w1 = 0,5 * w2, logo w2 = 2 * w1; 0,5 * w1 + 2 * w1 <= 1 dá w1 = 0,4
        e w2 = 0,8. Escore: 0,4 + 0,5 * 0,8 = 0,8."""
        ci, _ = po.bod(UNIDADES[:1], UNIDADES, DUAS_DIMENSOES, (0.5, 0.5))
        self.assertAlmostEqual(ci[0], 0.8)

    def test_parte_de_cada_dimensao(self):
        """Um município com 0,5 em tudo e pesos 1; 0,2, 0,2, 0,2; 0,2, 0,2. Parcelas do escore: 0,5; 0,1 + 0,1 + 0,1 = 0,3;
        0,1 + 0,1 = 0,2, com escore 1. Com tudo pela metade (0,25), o escore é 0,5 e as partes são as mesmas."""
        A, w = np.array([[0.5] * 6, [0.25] * 6]), np.array([[1, 0.2, 0.2, 0.2, 0.2, 0.2]] * 2)
        partes = po.participacao_das_dimensoes(A, np.array([1, 0.5]), w)
        np.testing.assert_allclose(partes, [[0.5, 0.3, 0.2]] * 2)


class FuncoesObjetivo(unittest.TestCase):
    def test_informacao_retida(self):
        """Duas privações, (1; 2; 3) e (1; 3; 2): variâncias 1 e 1, covariância 0,5.
        Pesos (1; 0): correlações 1 e 0,5; média dos quadrados (1 + 0,25) / 2 = 0,625.
        Pesos (0,5; 0,5): a covariância do índice com cada uma é 0,5 + 0,25 = 0,75, e a variância do índice, 0,75; o quadrado
        da correlação é 0,75^2 / 0,75 = 0,75 nas duas. Com a mesma matriz em dois Censos, a média continua 0,75."""
        C = np.cov(np.array([[1.0, 1], [2, 3], [3, 2]]).T)
        self.assertAlmostEqual(po.info_retida_dos_pesos([1, 0], {2000: C}), 0.625)
        self.assertAlmostEqual(po.info_retida_dos_pesos([0.5, 0.5], {2000: C, 2010: C}), 0.75)

    def test_incerteza(self):
        """Índice com a ordem 1, 2, 3 e duas referências: a ordem oposta, diferença (2 + 0 + 2) / 3 = 4/3, e a mesma ordem,
        diferença 0. Média das duas: 2/3."""
        X = {2000: np.array([[10.0], [20], [30]])}
        oposta, mesma = np.array([3.0, 2, 1]), np.array([1.0, 2, 3])
        self.assertAlmostEqual(po.incerteza([1.0], X, {2000: [oposta]}), 4 / 3)
        self.assertAlmostEqual(po.incerteza([1.0], X, {2000: [oposta, mesma]}), 2 / 3)


class Restricoes(unittest.TestCase):
    def test_respeita_restricoes(self):
        """Pesos na ordem pobres; água, esgoto, lixo; alfabetização, fundamental, com cada dimensão entre 0,2 e 0,5."""
        casos = [([0.2, 0.1, 0.1, 0.1, 0.25, 0.25], True),          # 0,2; 0,3; 0,5: nos dois limites
                 ([0.1, 0.1, 0.1, 0.2, 0.25, 0.25], False),         # renda com 0,1
                 ([0.6, 0.1, 0.05, 0.05, 0.1, 0.1], False),         # renda com 0,6
                 ([0.4, 0.4, -0.1, 0.0, 0.15, 0.15], False),        # somas certas (0,4; 0,3; 0,3), mas um peso negativo
                 ([0.4, 0.1, 0.1, 0.1, 0.2, 0.2], False)]           # soma 1,1
        for w, certo in casos:
            with self.subTest(w=w):
                self.assertEqual(bool(po.respeita_restricoes(w, (0.2, 0.5))), certo)

    def test_sorteio_respeita_as_restricoes(self):
        for limites in (LIM_DIM, (0.3, 0.4), (0.0, 1.0)):
            with self.subTest(limites=limites):
                sorteio = po.sorteia_pesos(500, np.random.default_rng(SEMENTE), limites)
                self.assertEqual(sorteio.shape, (500, 6))
                self.assertTrue(all(po.respeita_restricoes(w, limites) for w in sorteio))


if __name__ == "__main__":
    unittest.main()
