"""Sensibilidade aos limites das dimensões: a leitura das conclusões com números inventados, e as tabelas gravadas."""
import unittest

import numpy as np
import pandas as pd

import limites as li
from config import LIM_DIM, RES_COMPARACAO
from indices import DIMENSAO, PRIVACOES

NOMES = ("pesos", "bod", "medidas", "estabilidade", "otimizacao", "conclusoes")


def inventadas(renda_maxir=0.2, spearman_bod=0.91, lista_bod=23, menor_soma=0.995, mediana=0.5, tempo=0.95):
    """As tabelas de um par de limites, só com o que as conclusões leem."""
    maxs, maxir = [0.35, 0.11, 0.10, 0.10, 0.20, 0.14], [renda_maxir, 0.1, 0.1, 0.1, 0.25, 0.45 - renda_maxir]
    pesos = [{"metodo": m, "privacao": p, "peso": x} for m, w in (("MaxS", maxs), ("MaxIR", maxir)) for p, x in zip(PRIVACOES, w)]
    medidas = [("iguais", None, None), ("AHP", 0.997, 37), ("TOPSIS", 0.98, 31), ("BoD", spearman_bod, lista_bod),
               ("MaxS", 0.999, 38), ("MaxIR", menor_soma, 36)]
    return {"pesos": pd.DataFrame(pesos),
            "medidas": pd.DataFrame(medidas, columns=["indice", "spearman_com_iguais", "tres_piores_em_comum_com_iguais_de_39"])
            .assign(ano=2022),
            "bod": pd.DataFrame({"ano": [2022], "dimensao": ["renda"], "mediana": [mediana]}),
            "estabilidade": pd.DataFrame({"indice": ["iguais", "BoD"], "de": [2010, 2000], "para": [2022, 2022],
                                          "spearman": [0.97, tempo]})}


def resultados(limites=(0.2, 0.5), **mudanca):
    return li.conclusoes(limites, inventadas(**mudanca)).set_index("numero")


class AMao(unittest.TestCase):
    def test_encosta(self):
        """Com limites 0,2 e 0,5 e folga de 0,0001: 0,20009 encosta embaixo, 0,2002 não; 0,49991 encosta em cima, 0,4959 não."""
        for valor, onde in ((0.20009, "inferior"), (0.2002, "não"), (0.49991, "superior"), (0.4959, "não")):
            self.assertEqual(li.encosta(valor, (0.2, 0.5)), onde)

    def test_todas_valem(self):
        r = resultados()
        self.assertEqual(r.resultado.tolist(), ["vale"] * 6 + ["não se aplica"])

    def test_soma_das_diferencas(self):
        """MaxS contra (1/3; 1/9, 1/9, 1/9; 1/6, 1/6): 1/60 + 1/900 + 1/90 + 1/90 + 1/30 + 2/75 = 0,1.
        MaxIR, (0,2; 0,1, 0,1, 0,1; 0,25, 0,25): 2/15 + 3 * 1/90 + 2 * 1/12 = 1/3."""
        self.assertEqual(resultados().numeros[4], "soma das diferenças: MaxS 0,100; MaxIR 0,333")

    def test_cada_uma_deixa_de_valer(self):
        for numero, mudanca in ((1, {"menor_soma": 0.9899}), (2, {"spearman_bod": 0.981}), (2, {"lista_bod": 32}),
                                (2, {"lista_bod": 31}),              # empate com o TOPSIS: não é "o que mais" troca
                                (3, {"renda_maxir": 0.21}), (5, {"mediana": 0.4}), (6, {"tempo": 0.9})):
            with self.subTest(numero=numero, mudanca=mudanca):
                r = resultados(**mudanca).resultado
                self.assertEqual(r[numero], "não vale")
                self.assertEqual((r == "não vale").sum(), 1)

    def test_a_setima_so_com_limite_inferior_menor(self):
        self.assertEqual(resultados((0.1, 0.5), renda_maxir=0.1).resultado[7], "vale")
        self.assertEqual(resultados((0.1, 0.5), renda_maxir=0.2).resultado[7], "não vale")
        self.assertEqual(resultados((0.3, 0.5), renda_maxir=0.3).resultado[7], "não se aplica")


class TabelasGravadas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = {n: pd.read_csv(RES_COMPARACAO / f"limites_{n}.csv") for n in NOMES}

    def de(self, limites):
        return {n: t[(t.limite_inferior == limites[0]) & (t.limite_superior == limites[1])].drop(columns=li.CHAVE)
                for n, t in self.t.items()}

    def test_os_limites_do_trabalho_repetem_as_outras_tabelas(self):
        li.confere_limites_do_trabalho(self.de(LIM_DIM))

    def test_pesos_dentro_dos_limites(self):
        for limites in li.LIMITES:
            for metodo, w in self.de(limites)["pesos"].groupby("metodo"):
                with self.subTest(limites=limites, metodo=metodo):
                    self.assertEqual(w.privacao.tolist(), PRIVACOES)
                    self.assertAlmostEqual(w.peso.sum(), 1, places=9)
                    dimensoes = w.groupby(w.privacao.map(DIMENSAO)).peso.sum()
                    self.assertTrue(dimensoes.between(limites[0] - 1e-7, limites[1] + 1e-7).all())

    def test_mais_liberdade_nunca_piora_a_maxir(self):
        """Limites mais largos aceitam todos os pesos dos mais apertados: a informação retida não pode cair."""
        o = self.t["otimizacao"]
        valor = o[o.metodo == "MaxIR"].set_index(li.CHAVE).valor
        for a in li.LIMITES:
            for b in li.LIMITES:
                if b[0] <= a[0] and a[1] <= b[1]:
                    self.assertGreaterEqual(valor[b], valor[a] - 1e-9, (a, b))

    def test_conclusoes_refeitas_das_tabelas(self):
        for limites in li.LIMITES:
            t = self.de(limites)
            with self.subTest(limites=limites):
                pd.testing.assert_frame_equal(li.conclusoes(limites, t), t["conclusoes"].reset_index(drop=True))
        self.assertEqual(len(self.t["conclusoes"]), 7 * 8)
        self.assertTrue(np.isfinite(self.t["otimizacao"].valor).all())


if __name__ == "__main__":
    unittest.main()
