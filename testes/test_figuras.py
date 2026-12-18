"""Figuras (src/7_figuras/): os números de cada uma contra os resultados de onde vêm, e o tamanho. Nada é desenhado aqui."""
import re
import unittest

import pandas as pd
from config import RAIZ, RES_COMPARACAO, RES_FIGURAS, RES_OTIMIZACAO, RESULTADOS
from indices import DIMENSAO, PRIVACOES, tres_piores

METODOS = ["iguais", "AHP", "TOPSIS", "BoD", "MaxS", "MaxIR"]
NOMES = ["etapas", "mapa_indice_2022", "mapa_listas_2022", "pesos_metodos", "pesos_e_variacao"]


class Numeros(unittest.TestCase):
    def test_mapa_do_indice(self):
        d = pd.read_csv(RES_OTIMIZACAO / "indices.csv").query("ano == 2022").iguais
        c = pd.read_csv(RES_FIGURAS / "mapa_classes.csv")
        self.assertEqual(c.municipios.sum(), 853)
        for i, classe in c.iterrows():                 # o município no limite fica na classe de cima
            dentro = (d >= classe.de) & ((d <= classe.ate) if i == 4 else (d < classe.ate))
            self.assertEqual(dentro.sum(), classe.municipios)

    def test_mapa_das_listas(self):
        t = pd.read_csv(RES_FIGURAS / "mapa_listas.csv").set_index("cod_ibge")
        d = pd.read_csv(RES_OTIMIZACAO / "indices.csv").query("ano == 2022").set_index("cod_ibge")
        c = pd.read_csv(RES_COMPARACAO / "concordancia.csv").query("ano == 2022 and indice_a == 'iguais'").set_index("indice_b")
        for m in METODOS:
            self.assertEqual(set(t.index[t[m] == 1]), set(tres_piores(d[m])))
            if m != "iguais":
                self.assertEqual((t[m] * t.iguais).sum(), c.tres_piores_em_comum_de_39[m])
        self.assertTrue((t.listas == t[METODOS].sum(axis=1)).all())
        self.assertEqual(t.grupo.value_counts().to_dict(),
                         {"nas seis listas": (t.listas == 6).sum(), "só na lista de outros métodos": (t.iguais == 0).sum(),
                          "na lista dos pesos iguais, mas não nas seis": 39 - (t.listas == 6).sum()})

    def test_pesos(self):
        t = pd.read_csv(RES_FIGURAS / "pesos_e_variacao.csv")
        p = pd.read_csv(RES_OTIMIZACAO / "pesos.csv")
        c = pd.read_csv(RES_COMPARACAO / "contribuicao.csv").query("ano == 2022")
        self.assertEqual(len(t), 4 * 6)
        for x in t.itertuples():
            do_metodo = p[(p.metodo == x.metodo) & (p.privacao == x.privacao) & p.base.isin(["fixo", "3 Censos"])]
            self.assertEqual(list(do_metodo.peso), [x.peso])
            self.assertEqual(list(c.parte_da_variacao[(c.indice == x.metodo) & (c.privacao == x.privacao)]), [x.parte_da_variacao])
            self.assertEqual(x.dimensao, DIMENSAO[x.privacao])
        so_pesos = pd.read_csv(RES_FIGURAS / "pesos_metodos.csv")
        pd.testing.assert_frame_equal(so_pesos, t[so_pesos.columns])
        self.assertEqual(list(t.privacao[:6]), list(PRIVACOES))
        b = pd.read_csv(RES_FIGURAS / "pesos_bod.csv").set_index("dimensao")
        o = pd.read_csv(RES_OTIMIZACAO / "bod_participacao.csv").query("ano == 2022").set_index("dimensao")
        pd.testing.assert_frame_equal(b, o.loc[b.index, b.columns])


class Desenhos(unittest.TestCase):
    def test_cada_seta_e_uma_leitura(self):
        """A seta de uma etapa para outra existe se a de chegada abriu um arquivo que a de partida grava. As listas do que
        cada programa abriu não vão para o repositório: sem rodar as etapas 1 a 6, o teste é pulado."""
        lidos = RESULTADOS / "arquivos_lidos"
        if any(not list(lidos.glob(f"{n}_*.txt")) for n in "3456"):
            self.skipTest("sem resultados/arquivos_lidos/, feito pelo rodar_tudo.py")
        grava = {"1_censo": ["dados/tratados/alvos_censo.csv"], "2_satelite": ["dados/tratados/explicativas_anuais.csv"]}
        e = pd.read_csv(RES_FIGURAS / "etapas.csv", keep_default_na=False)
        self.assertEqual(list(e.pasta), sorted(p.name for p in (RAIZ / "src").glob("[1-6]_*")))
        for x in e.itertuples():
            abertos = "\n".join(p.read_text(encoding="utf-8") for p in lidos.glob(f"{x.pasta}__*.txt")).replace("\\", "/")
            for de in filter(None, x.recebe_de.split("; ")):
                self.assertTrue(any(a in abertos for a in grava.get(de, [f"resultados/{de}/"])), (de, x.pasta))
        so_indices = "\n".join(p.read_text(encoding="utf-8") for n in "345" for p in lidos.glob(f"{n}_*.txt"))
        self.assertNotRegex(so_indices, r"explicativas|2_satelite|6_estimacao")      # o satélite não entra nos índices

    def test_pdf_com_15_cm_e_sem_data(self):
        for nome in NOMES:
            pdf = (RES_FIGURAS / f"{nome}.pdf").read_bytes()
            largura = float(re.search(rb"/MediaBox \[ ?0 0 ([\d.]+)", pdf).group(1))
            self.assertAlmostEqual(largura / 72 * 2.54, 15, places=2, msg=nome)
            self.assertNotIn(b"CreationDate", pdf, nome)
            self.assertTrue((RES_FIGURAS / f"{nome}.png").exists())


if __name__ == "__main__":
    unittest.main()
