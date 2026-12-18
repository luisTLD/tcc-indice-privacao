"""As Tabelas 1, 2, 3 e 5 do artigo, copiadas como foram publicadas, contra os arquivos de resultados/; os arquivos das
Tabelas 1 e 2 contra a conta refeita a partir do Censo e dos índices gravados; e os nomes da Tabela 9, quando o texto do
artigo estiver junto."""
import unittest

import numpy as np
import pandas as pd

import medidas
import pesos_otimizados as po
from config import LIM_DIM, RAIZ, RES_COMPARACAO, RES_OTIMIZACAO, SEMENTE, TESTE
from indices import ANOS, DIMENSAO, DIMENSOES, MUN, PESOS_IGUAIS, PRIVACOES, br, censo, privacoes, topsis

# Tabela 1: pesos iguais, AHP, MaxS e MaxIR; nas dimensões, também a mediana do BoD em 2022
TABELA_1 = {
    "pobres":     "0,333 0,333 0,352 0,200",
    "sem_agua":   "0,111 0,133 0,115 0,106",
    "sem_esgoto": "0,111 0,133 0,101 0,069",
    "sem_lixo":   "0,111 0,067 0,098 0,129",
    "analf":      "0,167 0,250 0,219 0,285",
    "sem_fund":   "0,167 0,083 0,115 0,211",
    "renda":      "0,333 0,333 0,352 0,200 0,50",
    "serviços":   "0,333 0,333 0,314 0,304 0,20",
    "educação":   "0,333 0,333 0,334 0,496 0,30"}
# Tabela 2: informação retida, poder discriminante e incerteza em 2022; Spearman e lista contra os pesos iguais em 2022;
# Spearman e lista de 2010 para 2022
TABELA_2 = {
    "iguais": "0,654 0,903 31,0 - - 0,969 20",
    "AHP":    "0,643 0,909 36,8 0,997 37 0,965 23",
    "TOPSIS": "0,635 0,889 42,1 0,982 31 0,954 17",
    "BoD":    "0,590 0,796 74,7 0,912 23 0,948 24",
    "MaxS":   "0,654 0,905 29,7 0,999 38 0,969 20",
    "MaxIR":  "0,662 0,896 37,8 0,993 36 0,976 23"}
# Tabela 3: repetir 2010, convergência, RF, SVM, GB e média das 3. "+": em negrito (erra menos do que a convergência);
# "x": em itálico (erra mais)
TABELA_3 = {
    "renda_pc_real":             "231 153 203x 286x 190x 221x",
    "pct_pobres_linha_fixa":     "8,99 3,05 3,08 2,83+ 3,03 2,97",
    "pct_dom_agua_rede":         "8,25 4,52 4,74x 4,66x 4,62 4,65",
    "pct_dom_esgoto_rede":       "8,86 7,65 6,92+ 6,34+ 6,85+ 6,55+",
    "pct_dom_lixo_coletado":     "10,52 5,02 4,57+ 4,77 4,42+ 4,50+",
    "taxa_alfabetizacao_15mais": "3,83 0,99 1,00 0,99 1,00 0,99",
    "pct_25mais_fund_completo":  "17,03 4,25 3,74+ 4,55 3,94 4,03",
    "moradores_por_domicilio":   "0,54 0,10 0,11x 0,10 0,11x 0,11"}
# Tabela 5: por par de limites, o peso dos pobres na MaxS e na MaxIR e, contra os pesos iguais em 2022, o menor Spearman das
# somas, o do BoD, o maior número de trocas das somas e o do BoD
TABELA_5 = {
    (0.0, 1.0):   "0,348 0,163 0,992 0,841 6 29",
    (0.1, 0.6):   "0,354 0,163 0,992 0,899 6 18",
    (0.1, 0.5):   "0,355 0,183 0,993 0,904 3 18",
    (0.15, 0.55): "0,350 0,163 0,992 0,908 6 16",
    (0.2, 0.6):   "0,348 0,200 0,993 0,907 3 16",
    (0.2, 0.5):   "0,352 0,200 0,993 0,912 3 16",
    (0.25, 0.45): "0,347 0,250 0,994 0,914 3 16",
    (0.3, 0.4):   "0,347 0,300 0,995 0,914 2 16"}
COLUNAS_1 = [("iguais", "fixo"), ("AHP", "fixo"), ("MaxS", "3 Censos"), ("MaxIR", "3 Censos")]
TECNICAS_3 = ["Random Forest", "SVM poli", "Gradient Boosting", "Média dos 3"]


class Tabela1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pesos = pd.read_csv(RES_OTIMIZACAO / "pesos.csv")
        cls.otimizacao = pd.read_csv(RES_OTIMIZACAO / "otimizacao.csv").set_index(["metodo", "base"])
        cls.indices = pd.read_csv(RES_OTIMIZACAO / "indices.csv")
        cls.X = {a: privacoes(censo(a)).to_numpy(float) for a in ANOS}
        cls.V = {a: cls.indices[cls.indices.ano == a].set_index("cod_ibge").loc[MUN.index] for a in ANOS}

    def vetor(self, metodo, base):
        d = self.pesos[(self.pesos.metodo == metodo) & (self.pesos.base == base)].set_index("privacao").peso
        return d[PRIVACOES].to_numpy(float)

    def test_publicada(self):
        bod = pd.read_csv(RES_OTIMIZACAO / "bod_participacao.csv")
        bod = bod[bod.ano == 2022].set_index("dimensao").mediana
        for linha, publicados in TABELA_1.items():
            quais = [j for j, p in enumerate(PRIVACOES) if linha in (p, DIMENSAO[p])]
            valores = [br(self.vetor(*c)[quais].sum(), 3) for c in COLUNAS_1]
            if linha in DIMENSOES:
                valores.append(br(bod[linha], 2))
            with self.subTest(linha=linha):
                self.assertEqual(" ".join(valores), publicados)

    def test_todos_os_pesos_somam_1_e_os_otimizados_respeitam_os_limites(self):
        conjuntos = self.pesos.groupby(["metodo", "base"])
        self.assertEqual(len(conjuntos), 2 + 2 * 4)                 # dois fixos; MaxS e MaxIR nos 3 Censos e em cada um
        for (metodo, base), _ in conjuntos:
            w = self.vetor(metodo, base)
            with self.subTest(metodo=metodo, base=base):
                self.assertAlmostEqual(w.sum(), 1, places=9)
                self.assertTrue((w >= 0).all())
                for dimensao in (w[:1], w[1:4], w[4:]):
                    self.assertTrue(LIM_DIM[0] - 1e-7 <= dimensao.sum() <= LIM_DIM[1] + 1e-7)

    def test_os_pesos_gravados_dao_o_valor_gravado_do_objetivo(self):
        refs = {a: [self.V[a][r].rank().to_numpy() for r in po.REFERENCIAS_MAXS] for a in ANOS}
        self.assertAlmostEqual(po.incerteza(self.vetor("MaxS", "3 Censos"), self.X, refs),
                               self.otimizacao.loc[("MaxS", "3 Censos"), "valor"], places=9)
        w = self.vetor("MaxIR", "3 Censos")
        retida = np.mean([medidas.info_retida(self.X[a] @ w, self.X[a]) for a in ANOS])
        self.assertAlmostEqual(retida, self.otimizacao.loc[("MaxIR", "3 Censos"), "valor"], places=9)

    def test_os_indices_gravados_saem_dos_pesos(self):
        todos = np.vstack(list(self.X.values()))
        for a in ANOS:
            for metodo, base in COLUNAS_1:
                np.testing.assert_allclose(self.V[a][metodo], self.X[a] @ self.vetor(metodo, base))
            np.testing.assert_allclose(self.V[a].TOPSIS, topsis(self.X[a], PESOS_IGUAIS, todos))

    def test_bod_refeito_em_20_municipios(self):
        A = 100 - np.vstack(list(self.X.values()))
        gravado = 1 - np.concatenate([self.V[a].BoD for a in ANOS])
        linhas = np.random.default_rng(SEMENTE).choice(len(A), 20, replace=False)
        escore, w = po.bod(A[linhas], A, po.GRUPOS, LIM_DIM)
        np.testing.assert_allclose(escore, gravado[linhas], atol=1e-7)
        self.assertLessEqual((A @ w.T).max(), 1 + 1e-7)             # com os pesos de um, nenhum município passa de 1


class Tabela2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tabelas = {n: pd.read_csv(RES_COMPARACAO / f"{n}.csv") for n in ("qualidade", "concordancia", "estabilidade")}

    def test_publicada(self):
        q, c, e = (self.tabelas[n] for n in ("qualidade", "concordancia", "estabilidade"))
        q = q[q.ano == 2022].set_index("indice")
        c = c[(c.ano == 2022) & (c.indice_a == "iguais")].set_index("indice_b")
        e = e[(e.de == 2010) & (e.para == 2022)].set_index("indice")
        lista = "tres_piores_em_comum_de_39"
        for k, publicados in TABELA_2.items():
            valores = [br(q.info_retida[k], 3), br(q.discriminante[k], 3), br(q.incerteza_ordem[k], 1)]
            valores += ["-", "-"] if k == "iguais" else [br(c.spearman[k], 3), str(c[lista][k])]
            valores += [br(e.spearman[k], 3), str(e[lista][k])]
            with self.subTest(indice=k):
                self.assertEqual(" ".join(valores), publicados)

    def test_medidas_refeitas_a_partir_dos_indices(self):
        d = pd.read_csv(RES_OTIMIZACAO / "indices.csv")
        V = {a: d[d.ano == a].set_index("cod_ibge").loc[MUN.index, medidas.INDICES] for a in ANOS}
        X = {a: privacoes(censo(a)).to_numpy(float) for a in ANOS}
        for nome, refeita in medidas.calcula_medidas(V, X).items():
            with self.subTest(tabela=nome):
                pd.testing.assert_frame_equal(refeita, self.tabelas[nome], rtol=1e-9)


class Tabela3(unittest.TestCase):
    def test_publicada(self):
        erros = pd.read_csv(TESTE / "teste_erros.csv").set_index(["alvo", "tecnica"])
        self.assertEqual(set(erros.index.get_level_values(0)), set(TABELA_3))
        for alvo, publicados in TABELA_3.items():
            casas = 0 if alvo == "renda_pc_real" else 2
            d = erros.loc[alvo]
            valores = [br(d.teste_mae_persistencia.iloc[0], casas), br(d.teste_mae_convergencia.iloc[0], casas)]
            for t in TECNICAS_3:
                marca = ("+" if d.teste_hab_convergencia_lo95[t] > 0 else "x" if d.teste_hab_convergencia_hi95[t] < 0 else "")
                valores.append(br(d.teste_mae[t], casas) + marca)
            with self.subTest(indicador=alvo):
                self.assertEqual(" ".join(valores), publicados)


class Tabela5(unittest.TestCase):
    def test_publicada(self):
        par = ["limite_inferior", "limite_superior"]
        pesos = pd.read_csv(RES_COMPARACAO / "limites_pesos.csv").query("privacao == 'pobres'").set_index([*par, "metodo"]).peso
        m = pd.read_csv(RES_COMPARACAO / "limites_medidas.csv").query("ano == 2022").set_index([*par, "indice"]).sort_index()
        self.assertEqual(set(m.index.droplevel("indice")), set(TABELA_5))
        somas = ["AHP", "MaxS", "MaxIR"]
        for limites, publicados in TABELA_5.items():
            d = m.loc[limites]
            troca = 39 - d.tres_piores_em_comum_com_iguais_de_39
            valores = [br(pesos[(*limites, k)], 3) for k in ("MaxS", "MaxIR")]
            valores += [br(d.spearman_com_iguais[somas].min(), 3), br(d.spearman_com_iguais["BoD"], 3)]
            valores += [str(int(troca[somas].max())), str(int(troca["BoD"]))]
            with self.subTest(limites=limites):
                self.assertEqual(" ".join(valores), publicados)


@unittest.skipUnless((RAIZ / "artigo" / "overleaf" / "artigo.tex").exists(), "sem a pasta artigo/: a Tabela 9 não foi conferida")
class Tabela9(unittest.TestCase):
    def test_publicada(self):
        """Os nomes da Tabela 9 contra as listas refeitas dos índices gravados: em negrito, quem está nas seis."""
        tex = (RAIZ / "artigo" / "overleaf" / "artigo.tex").read_text(encoding="utf-8")
        tabela = tex[tex.index("\\label{tab:9}"):].split("\\midrule")[1].split("\\bottomrule")[0]
        publicada = [[c.strip() for c in linha.split(" & ")] for linha in tabela.strip().removesuffix("\\\\").split(" \\\\\n")]
        nomes = ["iguais", "AHP", "TOPSIS", "BoD", "MaxS", "MaxIR"]
        d = pd.read_csv(RES_OTIMIZACAO / "indices.csv").query("ano == 2022").assign(nome=lambda x: x.cod_ibge.map(MUN.nome))
        esperada = []
        for regiao, g in d.groupby("regiao"):
            listas = {k: set(g.sort_values([k, "cod_ibge"], ascending=[False, True])[:3].nome) for k in nomes}
            todas, iguais = set.intersection(*listas.values()), listas["iguais"]
            entram = sorted(set.union(*listas.values()) - iguais)
            esperada.append([regiao, ", ".join(f"\\textbf{{{m}}}" if m in todas else m for m in sorted(iguais)),
                             "; ".join(f"{m} ({', '.join(k for k in nomes if m in listas[k])})" for m in entram) or "nenhum"])
        self.assertEqual(publicada, esperada)


if __name__ == "__main__":
    unittest.main()
