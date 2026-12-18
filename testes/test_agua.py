"""Efeito da definição de água nos índices: exemplos à mão e as tabelas gravadas contra o Censo e os outros resultados."""
import unittest

import numpy as np
import pandas as pd

import agua as ag
from config import RES_COMPARACAO, RES_OTIMIZACAO
from indices import ANOS, MUN, PESOS_IGUAIS, PRIVACOES, censo, privacoes
from medidas import INDICES


class AMao(unittest.TestCase):
    def test_troca_so_a_agua(self):
        """Cobertura de 90% ligada e 81% principal: a falta de água vai de 10 a 19 e o índice sobe 9 / 9 = 1."""
        codigo = MUN.index[0]
        d = pd.DataFrame({"pct_pobres_linha_fixa": [30.0], "pct_dom_agua_rede": [90.0], "pct_dom_agua_rede_principal": [81.0],
                          "pct_dom_esgoto_rede": [60.0], "pct_dom_lixo_coletado": [70.0], "taxa_alfabetizacao_15mais": [80.0],
                          "pct_25mais_fund_completo": [40.0]}, index=[codigo])
        antes, depois = privacoes(d).loc[codigo], privacoes(ag.com_a_rede_principal({2022: d})[2022]).loc[codigo]
        self.assertEqual(antes.tolist(), [30, 10, 40, 30, 20, 60])
        self.assertEqual(depois.tolist(), [30, 19, 40, 30, 20, 60])
        self.assertAlmostEqual(depois @ PESOS_IGUAIS - antes @ PESOS_IGUAIS, 1)
        self.assertEqual(d.pct_dom_agua_rede.item(), 90)              # a tabela original não muda

    def test_maior_diferenca_de_posicao(self):
        """Posições 1, 2, 3, 4 e 4, 1, 2, 3: as diferenças são 3, 1, 1, 1."""
        self.assertEqual(ag.maior_dif_posicao([10, 20, 30, 40], [9, 1, 2, 3]), 3)


class TabelasGravadas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = {n: pd.read_csv(RES_COMPARACAO / f"{n}.csv") for n in ("agua", "agua_pesos", "agua_bod", "agua_municipios")}

    def test_em_2000_e_2010_as_duas_definicoes_sao_iguais(self):
        for a in (2000, 2010):
            c = censo(a)
            self.assertTrue((c[ag.LIGADA] == c[ag.PRINCIPAL]).all())
        fixos = self.t["agua"].query("ano != 2022 and indice in ['iguais', 'AHP']")
        self.assertLess(fixos.maior_mudanca_do_valor.max(), 1e-12)
        self.assertEqual(fixos.maior_dif_posicao.max(), 0)

    def test_pesos_iguais_sobem_a_diferenca_dividida_por_9(self):
        m, c = self.t["agua_municipios"].set_index("cod_ibge"), censo(2022)
        esperado = (c[ag.LIGADA] - c[ag.PRINCIPAL]).reindex(m.index) / 9
        np.testing.assert_allclose(m.indice_principal - m.indice_ligada, esperado, rtol=0, atol=1e-9)

    def test_a_coluna_ligada_e_a_dos_outros_resultados(self):
        gravados, populacao = pd.read_csv(RES_OTIMIZACAO / "indices.csv"), {a: censo(a).populacao.reindex(MUN.index) for a in ANOS}
        t = self.t["agua"].set_index(["ano", "indice"])
        self.assertEqual(len(t), 18)
        for a in ANOS:
            g = gravados[gravados.ano == a].set_index("cod_ibge").loc[MUN.index]
            for k in INDICES:
                self.assertAlmostEqual(t.mg_ligada[a, k], np.average(g[k], weights=populacao[a]), places=9)
                self.assertAlmostEqual(t.media_ligada[a, k], g[k].mean(), places=9)

    def test_medidas_da_tabela_de_municipios(self):
        """A diferença média e a maior, de 2022, refeitas com as posições de cada município."""
        m, t = self.t["agua_municipios"], self.t["agua"].query("ano == 2022").set_index("indice")
        self.assertEqual(len(m), 853)
        for k in INDICES:
            self.assertAlmostEqual(m[f"mudanca_{k}"].abs().mean(), t.dif_media_posicao[k], places=9)
            self.assertEqual(m[f"mudanca_{k}"].abs().max(), t.maior_dif_posicao[k])

    def test_pesos_somam_1_e_os_fixos_nao_mudam(self):
        p = self.t["agua_pesos"]
        self.assertEqual(sorted(p.metodo.unique()), ["AHP", "MaxIR", "MaxS", "iguais"])
        for metodo, w in p.groupby("metodo"):
            self.assertEqual(w.privacao.tolist(), PRIVACOES)
            self.assertAlmostEqual(w.peso_ligada.sum(), 1, places=9)
            self.assertAlmostEqual(w.peso_principal.sum(), 1, places=9)
            if metodo in ("iguais", "AHP"):
                np.testing.assert_allclose(w.peso_ligada, w.peso_principal, rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
