"""Contribuição de cada privação: exemplos à mão e as tabelas gravadas contra as outras tabelas do projeto."""
import unittest

import numpy as np
import pandas as pd

import contribuicao as co
from config import RES_COMPARACAO, RES_INDICES, RES_OTIMIZACAO
from indices import PRIVACOES

# três municípios e duas privações; com pesos 0,5 e 0,5, o índice é (1; 2; 6)
X = np.array([[0.0, 2], [2, 2], [4, 8]])
W = np.array([0.5, 0.5])
# três pontos a distância 1, com a janela em que o vizinho a distância 1 pesa 1/2 (e a distância 2, 1/16)
PONTOS, VALORES, JANELA = np.array([0.0, 1, 2]), np.array([[0.0], [1], [4]]), 1 / np.sqrt(2 * np.log(2))


class AMao(unittest.TestCase):
    def test_parte_do_valor(self):
        """Médias das privações: 2 e 4; com os pesos, 1 e 2, de um índice médio 3: partes 1/3 e 2/3.
        Com populações 1, 1 e 2: médias (0 + 2 + 8) / 4 = 2,5 e (2 + 2 + 16) / 4 = 5: outra vez 1/3 e 2/3.
        Com populações 2, 1 e 1: (0 + 2 + 4) / 4 = 1,5 e (4 + 2 + 8) / 4 = 3,5: partes 0,3 e 0,7."""
        np.testing.assert_allclose(co.parte_do_valor(X, W), [1 / 3, 2 / 3])
        np.testing.assert_allclose(co.parte_do_valor(X, W, [1, 1, 2]), [1 / 3, 2 / 3])
        np.testing.assert_allclose(co.parte_do_valor(X, W, [2, 1, 1]), [0.3, 0.7])

    def test_parte_da_variacao(self):
        """Desvios da primeira privação: -2, 0, 2; da segunda: -2, -2, 4; do índice: -2, -1, 3.
        Produtos com o índice: 4 + 0 + 6 = 10 e 4 + 2 + 12 = 18; o índice com ele mesmo: 4 + 1 + 9 = 14.
        Partes: 0,5 * 10 / 14 = 5/14 e 0,5 * 18 / 14 = 9/14, que somam 1."""
        np.testing.assert_allclose(co.parte_da_variacao(X, W), [5 / 14, 9 / 14])

    def test_parte_da_variacao_negativa(self):
        """Privações (0; 2) e (3; 0), pesos 0,5: índice (1,5; 1). Desvios: -1 e 1; 1,5 e -1,5; índice: 0,25 e -0,25.
        Produtos: -0,5 e 0,75; índice com ele mesmo: 0,125. Partes: -0,25 / 0,125 = -2 e 0,375 / 0,125 = 3."""
        np.testing.assert_allclose(co.parte_da_variacao(np.array([[0.0, 3], [2, 0]]), W), [-2, 3])

    def test_s_linear(self):
        """Com os mesmos desvios: 10^2 / (8 * 14) = 100/112 e 18^2 / (24 * 14) = 324/336."""
        indice = (X @ W)[:, None]
        self.assertAlmostEqual(co.s_linear(X[:, 0], indice)[0], 100 / 112)
        self.assertAlmostEqual(co.s_linear(X[:, 1], indice)[0], 324 / 336)

    def test_curva_local(self):
        """No ponto 1, os pesos são 1/2, 1, 1/2, simétricos: a reta passa na média, (0 + 1 + 2) / 2 = 1,5.
        No ponto 0, os pesos são 1, 1/2, 1/16. Somas: S0 = 25/16, S1 = 5/8, S2 = 3/4, T0 = 3/4, T1 = 1. Valor da reta em 0:
        (S2 * T0 - S1 * T1) / (S0 * S2 - S1^2) = (-1/16) / (25/32) = -0,08.
        No ponto 2, com as distâncias contadas a partir dele: T0 = 4,5 e T1 = -0,5; (3,375 - 0,3125) / (25/32) = 3,92."""
        np.testing.assert_allclose(co.curva_local(PONTOS, VALORES, JANELA)[:, 0], [-0.08, 1.5, 3.92])

    def test_deixar_um_de_fora(self):
        """Sem o próprio ponto sobram dois, e a reta passa por eles: em 0, a reta por (1; 1) e (2; 4) dá -2; em 1, a média de
        0 e 4 dá 2; em 2, a reta por (0; 0) e (1; 1) dá 2. Erros 2, -1 e 2: média dos quadrados (4 + 1 + 4) / 3 = 3."""
        np.testing.assert_allclose(co.curva_local(PONTOS, VALORES, JANELA, sem_o_proprio=True)[:, 0], [-2, 2, 2])
        self.assertAlmostEqual(co.escolhe_janela(PONTOS, VALORES, [JANELA])[1][0, 0], 3)

    def test_um_vizinho_so(self):
        """Pontos 0, 1 e 100 com janela 0,1: sem ele mesmo, o ponto 0 só enxerga o 1, o 1 só enxerga o 0, e o 100 só o 1.
        Não há reta possível, e vale o valor do vizinho."""
        curva = co.curva_local(np.array([0.0, 1, 100]), np.array([[5.0], [7], [9]]), 0.1, sem_o_proprio=True)
        np.testing.assert_allclose(curva[:, 0], [7, 5, 7])

    def test_razoes(self):
        """Pesos 0,4; 0,4; 0,2 e importâncias 0,3; 0,6; 0,9. Empate no maior peso: a referência é a segunda, de maior
        importância. Razões dos pesos: 1; 1; 0,5; das importâncias: 0,5; 1; 1,5. Diferenças 0,5; 0; 1."""
        ref, razao_peso, razao_s = co.razoes([0.4, 0.4, 0.2], [0.3, 0.6, 0.9])
        self.assertEqual(ref, 1)
        np.testing.assert_allclose(razao_peso, [1, 1, 0.5])
        np.testing.assert_allclose(razao_s, [0.5, 1, 1.5])


class CurvaConhecida(unittest.TestCase):
    """Índice = x^2 em pontos espaçados por igual de -10 a 10: x explica tudo (S = 1), mas a correlação é 0. Com a janela
    muito larga a curva vira a reta, e o S não linear, o linear."""

    def test_parabola(self):
        x = np.linspace(-10, 10, 201)
        s, _ = co.s_nao_linear(x, (x ** 2)[:, None])
        self.assertAlmostEqual(co.s_linear(x, (x ** 2)[:, None])[0], 0)
        self.assertGreater(s[0], 0.99)

    def test_janela_larga(self):
        x = np.linspace(0, 10, 101)
        y = (x ** 2)[:, None]
        self.assertAlmostEqual(co.s_da_curva(co.curva_local(x, y, 1e5)[:, 0], y[:, 0]), co.s_linear(x, y)[0], places=6)


class TabelasGravadas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = pd.read_csv(RES_COMPARACAO / "contribuicao.csv")
        cls.somas = cls.t[cls.t.indice.isin(list(co.SOMAS))]

    def test_somas(self):
        """As partes do valor e da variação somam 1; no TOPSIS e no BoD, que não são soma com pesos comuns, ficam vazias."""
        for coluna in ("peso", "parte_do_valor", "parte_do_valor_pela_populacao", "parte_da_variacao"):
            somas = self.somas.groupby(["ano", "indice"])[coluna].sum()
            self.assertEqual(len(somas), 12)
            np.testing.assert_allclose(somas, 1, rtol=0, atol=1e-12)
            self.assertTrue(self.t[~self.t.indice.isin(list(co.SOMAS))][coluna].isna().all())

    def test_media_dos_s_lineares_e_a_informacao_retida(self):
        media = self.t.groupby(["indice", "ano"]).s_linear.mean()
        gravada = pd.read_csv(RES_COMPARACAO / "qualidade.csv").set_index(["indice", "ano"]).info_retida
        self.assertEqual(len(media), 18)
        np.testing.assert_allclose(media, gravada[media.index], rtol=0, atol=1e-12)

    def test_parte_do_valor_de_minas_gerais(self):
        """Com a população, é a contribuição que a etapa 3 grava: em 2022, o ensino fundamental responde por 47%."""
        mg = pd.read_csv(RES_INDICES / "indice_pesos_iguais_mg.csv").set_index("ano")
        iguais = self.t[self.t.indice == "iguais"].set_index(["ano", "privacao"]).parte_do_valor_pela_populacao
        for ano in mg.index:
            for p in PRIVACOES:
                self.assertAlmostEqual(100 * iguais[ano, p], mg.loc[ano, f"contrib_{p}"], places=10)
        self.assertEqual(round(100 * iguais[2022, "sem_fund"]), 47)

    def test_distancia(self):
        razoes = pd.read_csv(RES_COMPARACAO / "contribuicao_razoes.csv")
        maior = razoes.groupby(["ano", "indice", "versao"]).diferenca.max()
        d = pd.read_csv(RES_COMPARACAO / "contribuicao_distancia.csv").set_index(["ano", "indice", "versao"]).d_m
        self.assertEqual(len(d), 24)
        np.testing.assert_allclose(maior[d.index], d)

    def test_bod_de_uma_privacao_so_na_renda(self):
        """A renda tem uma privação só: a parcela dela é a da dimensão, que a etapa 4 grava."""
        chaves = ["q1", "mediana", "q3"]
        b = pd.read_csv(RES_COMPARACAO / "contribuicao_bod.csv")
        p = pd.read_csv(RES_OTIMIZACAO / "bod_participacao.csv")
        np.testing.assert_allclose(b[b.privacao == "pobres"].set_index("ano")[chaves],
                                   p[p.dimensao == "renda"].set_index("ano")[chaves], rtol=0, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
