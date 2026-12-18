"""TOPSIS, índice de pesos iguais e listas dos três piores: exemplos à mão, extremos e a mesma conta por outro caminho."""
import unittest

import numpy as np
import pandas as pd

from indices import ANOS, MUN, PESOS_IGUAIS, censo, indice_pesos_iguais, privacoes, topsis, tres_piores

TRES_MUNICIPIOS = np.array([[3.0, 4.0], [4.0, 3.0], [0.0, 0.0]])


def topsis_lento(X, w, ref, norma="vetorial"):
    """A conta do TOPSIS um município e um critério por vez."""
    X, ref = np.asarray(X, float), np.asarray(ref, float)
    out = []
    for i in range(len(X)):
        ideal = anti = 0.0
        for j in range(X.shape[1]):
            menor, maior = min(ref[:, j]), max(ref[:, j])
            div = {"vetorial": sum(r ** 2 for r in ref[:, j]) ** 0.5, "minmax": maior - menor, "nenhuma": 1.0}[norma]
            v = X[i, j] / div * w[j]
            ideal += (v - menor / div * w[j]) ** 2
            anti += (v - maior / div * w[j]) ** 2
        out.append(ideal ** 0.5 / (ideal ** 0.5 + anti ** 0.5))
    return np.array(out)


class Topsis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X = {a: privacoes(censo(a)) for a in ANOS}
        cls.referencia = pd.concat(list(cls.X.values()))

    def test_exemplo_a_mao(self):
        """Três municípios, dois critérios de peso 0,5: (3; 4), (4; 3) e (0; 0).
        1. divisor de cada critério: raiz de 3^2 + 4^2 + 0^2 = 5;
        2. dividido por 5 e vezes 0,5: (0,3; 0,4), (0,4; 0,3) e (0; 0);
        3. ideal = (0; 0); anti-ideal = (0,4; 0,4);
        4. primeiro município: distância ao ideal = raiz de 0,09 + 0,16 = 0,5; ao anti-ideal = 0,1;
        5. nota = 0,5 / (0,5 + 0,1) = 5/6. O segundo é igual, por simetria; o terceiro é o próprio ideal, nota 0."""
        np.testing.assert_allclose(topsis(TRES_MUNICIPIOS, [0.5, 0.5], TRES_MUNICIPIOS), [5 / 6, 5 / 6, 0])

    def test_o_peso_entra_na_conta(self):
        """Os mesmos três, com pesos 1 e 0: só vale o primeiro critério, que fica 0,6; 0,8; 0. A nota é a distância a zero
        sobre 0,8: 0,6 / 0,8 = 0,75; 1; 0."""
        np.testing.assert_allclose(topsis(TRES_MUNICIPIOS, [1, 0], TRES_MUNICIPIOS), [0.75, 1, 0])

    def test_as_tres_normalizacoes_a_mao(self):
        """Três municípios, (0; 0), (15; 20) e (36; 15), pesos 0,5. O ideal é o primeiro. A nota do segundo:
        - sem normalizar: anti-ideal (36; 20). Distâncias, fora o peso: raiz de 15^2 + 20^2 = 25 e 36 - 15 = 21; nota 25/46;
        - mín-máx, divisores 36 e 20: (5/12; 1) e anti-ideal (1; 1). Distâncias 13/12 e 7/12; nota 13/20;
        - vetorial, divisores raiz de 15^2 + 36^2 = 39 e raiz de 20^2 + 15^2 = 25: (5/13; 4/5) e anti-ideal (12/13; 4/5).
          Distâncias: raiz de (25/65)^2 + (52/65)^2 = 57,698/65 e 35/65; nota 57,698 / 92,698 = 0,6224."""
        tres = np.array([[0.0, 0], [15, 20], [36, 15]])
        for norma, nota in (("nenhuma", 25 / 46), ("minmax", 13 / 20), ("vetorial", 3329 ** 0.5 / (3329 ** 0.5 + 35))):
            with self.subTest(norma=norma):
                self.assertAlmostEqual(topsis(tres, [0.5, 0.5], tres, norma)[1], nota)
        self.assertAlmostEqual(nota, 0.6224, places=4)

    def test_ideal_da_zero_e_anti_ideal_da_um(self):
        extremos = np.vstack([self.referencia.min().to_numpy(), self.referencia.max().to_numpy()])
        np.testing.assert_allclose(topsis(extremos, PESOS_IGUAIS, self.referencia), [0.0, 1.0])

    def test_segunda_conta_em_40_municipios(self):
        x, w, ref = self.X[2022].to_numpy()[:40], PESOS_IGUAIS.to_numpy(), self.referencia.to_numpy()
        for norma in ("vetorial", "minmax", "nenhuma"):
            with self.subTest(norma=norma):
                np.testing.assert_allclose(topsis(x, w, ref, norma), topsis_lento(x, w, ref, norma))

    def test_normalizacao_desconhecida_da_erro(self):
        with self.assertRaises(ValueError):
            topsis(np.eye(2), [0.5, 0.5], np.eye(2), norma="outra")


class PesosIguaisEListas(unittest.TestCase):
    def test_indice_de_pesos_iguais(self):
        """Pobres 30; sem água 100 - 90 = 10, sem esgoto 100 - 60 = 40, sem lixo 100 - 80 = 20; não alfabetizados
        100 - 90 = 10, sem fundamental 100 - 50 = 50. Dimensões: 30; (10 + 40 + 20) / 3 = 70/3; (10 + 50) / 2 = 30.
        Índice: (30 + 70/3 + 30) / 3 = 250/9 = 27,78."""
        v = pd.DataFrame({"pct_pobres_linha_fixa": [30.0], "pct_dom_agua_rede": [90.0], "pct_dom_esgoto_rede": [60.0],
                          "pct_dom_lixo_coletado": [80.0], "taxa_alfabetizacao_15mais": [90.0],
                          "pct_25mais_fund_completo": [50.0]}, index=[MUN.index[0]])
        self.assertAlmostEqual(float(indice_pesos_iguais(v).iloc[0]), 250 / 9)
        self.assertAlmostEqual(float(privacoes(v).iloc[0] @ PESOS_IGUAIS), 250 / 9)

    def test_tres_piores_de_cada_regiao(self):
        """Nota 5 a três municípios de cada região, os de código mais alto, e 1 aos outros: a lista são eles, 13 * 3 = 39."""
        escolhidos = {c for _, g in MUN.groupby("cod_intermediaria") for c in sorted(g.index)[-3:]}
        self.assertEqual(len(escolhidos), 39)
        nota = pd.Series(1.0, MUN.index)
        nota[list(escolhidos)] = 5.0
        self.assertEqual(tres_piores(nota), escolhidos)

    def test_empate_vai_para_o_menor_codigo(self):
        menores = {c for _, g in MUN.groupby("cod_intermediaria") for c in sorted(g.index)[:3]}
        self.assertEqual(tres_piores(pd.Series(1.0, MUN.index)), menores)


if __name__ == "__main__":
    unittest.main()
