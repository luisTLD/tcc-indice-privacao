"""Estimação entre Censos: exemplos à mão das escalas, das regras e das medidas de erro; e os erros do teste refeitos a
partir das previsões gravadas, município a município."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import definicoes
import svm_iteracoes
import teste
from config import CONFERENCIAS, SEM_SATELITE, SEMENTE, TESTE, VALIDACAO
from definicoes import ALVOS, MEDIA_DAS_3, TECNICAS, habilidade_boot, mede_erros, partes_por_regiao
from motor import escala, original
from regras_simples import preve_regra


class Escalas(unittest.TestCase):
    def test_logit_e_logaritmo(self):
        """50%: ln(0,5 / 0,5) = 0. 75%: ln(0,75 / 0,25) = ln 3. Zero vira 0,5%: ln(0,005 / 0,995) = -ln 199."""
        np.testing.assert_allclose(escala([50, 75, 0], "pct_dom_agua_rede"), [0, np.log(3), -np.log(199)], atol=1e-12)
        np.testing.assert_allclose(original([0, np.log(3)], "pct_dom_agua_rede"), [50, 75])
        np.testing.assert_allclose(escala([1, np.e], "renda_pc_real"), [0, 1])
        np.testing.assert_allclose(escala([3.2], "moradores_por_domicilio"), [3.2])


class Regras(unittest.TestCase):
    """Três municípios que partiram de 0, 1 e 2 e mudaram 3, 2 e 1 por ano: a reta é 3 - z0 e a média é 2. A previsão é
    para um município que parte de 0 (ou de outro valor, na convergência), dois anos à frente."""
    def preve(self, regra, regiao_nova="A", partida=0.0):
        z0, dz, regiao = np.array([0.0, 1, 2]), np.array([3.0, 2, 1]), np.array(["A", "A", "B"])
        return preve_regra(regra, z0, dz, regiao, np.array([partida]), np.array([regiao_nova]), 2)[0]

    def test_convergencia(self):
        self.assertAlmostEqual(self.preve("Convergência"), 6)                 # 0 + 2 * (3 - 0)
        self.assertAlmostEqual(self.preve("Convergência", partida=2.0), 4)    # 2 + 2 * (3 - 2)

    def test_tendencias(self):
        self.assertAlmostEqual(self.preve("Tendência comum"), 4)              # 0 + 2 * 2
        self.assertAlmostEqual(self.preve("Tendência regional", "A"), 5)      # média de A: (3 + 2) / 2 = 2,5
        self.assertAlmostEqual(self.preve("Tendência regional", "B"), 2)      # média de B: 1
        self.assertAlmostEqual(self.preve("Tendência regional", "C"), 4)      # região sem treino: a média de todos


class Erros(unittest.TestCase):
    def test_erro_e_r2(self):
        """Dois municípios: de 10 para 20, previsto 16; de 20 para 40, previsto 38. Erros 4 e 2: média 3; quadrados 16 + 4 =
        20. Nível: desvios de (20, 40) em volta de 30, 100 + 100 = 200; R^2 = 1 - 20/200 = 0,9. Mudança: desvios de
        (10, 20) em volta de 15, 25 + 25 = 50; R^2 = 1 - 20/50 = 0,6."""
        e = mede_erros("pct_dom_agua_rede", np.array([10.0, 20]), np.array([20.0, 40]), np.array([16.0, 38]))
        self.assertAlmostEqual(e["mae"], 3)
        self.assertAlmostEqual(e["r2_nivel"], 0.9)
        self.assertAlmostEqual(e["r2_mudanca"], 0.6)

    def test_erro_da_renda_em_porcentagem(self):
        """Pelo logaritmo: previsões e^0,1 vez e e^(-0,3) vez o valor real dão erros de 0,1 e 0,3, média 0,2, ou 20%."""
        real = np.array([100.0, 200])
        e = mede_erros("renda_pc_real", np.array([90.0, 90]), real, real * np.exp([0.1, -0.3]))
        self.assertAlmostEqual(e["mae_pct"], 20)

    def test_habilidade(self):
        """Modelo com erros 1 e 3, regra com erros 2 e 6, uma região para cada: redução de 1 - 4/8 = 0,5. Qualquer sorteio
        de regiões dá a mesma razão, e o intervalo é o próprio 0,5."""
        np.testing.assert_allclose(habilidade_boot(np.zeros(2), [1, 3], [2, 6], [1, 2], n=50), [0.5, 0.5, 0.5])

    def test_partes_com_regioes_inteiras(self):
        regioes = np.repeat(np.arange(10), 4)                       # 10 regiões de 4 municípios
        partes = partes_por_regiao(regioes, 5)
        for treino, fora in partes:
            self.assertFalse(set(regioes[treino]) & set(regioes[fora]))
        self.assertEqual(sorted(np.concatenate([fora for _, fora in partes])), list(range(40)))


class RegistroDaValidacao(unittest.TestCase):
    """O teste do modelo só abre se a tabela da validação for, byte a byte, a que foi registrada antes dele. Cada caso usa
    uma cópia numa pasta temporária."""
    def confere(self, muda_tabela=lambda b: b, com_registro=True):
        with tempfile.TemporaryDirectory() as pasta:
            pasta = Path(pasta)
            (pasta / "escolhas_validacao.csv").write_bytes(muda_tabela((VALIDACAO / "escolhas_validacao.csv").read_bytes()))
            if com_registro:
                (pasta / "escolhas_validacao.sha256").write_bytes((VALIDACAO / "escolhas_validacao.sha256").read_bytes())
            with mock.patch.object(teste, "VALIDACAO", pasta), contextlib.redirect_stdout(io.StringIO()) as saida:
                teste.confere_registro()
        return saida.getvalue()

    def test_tabela_registrada_abre(self):
        self.assertIn("confere com o registrado", self.confere())

    def test_sem_registro_para_e_diz_o_que_rodar(self):
        with self.assertRaises(SystemExit) as parada:
            self.confere(com_registro=False)
        self.assertIn("rodar_tudo.py --de registra_escolha.py", str(parada.exception))

    def test_outra_quebra_de_linha_nao_abre(self):
        """O que o git faria sem o .gitattributes: os mesmos valores, outros bytes."""
        with self.assertRaisesRegex(AssertionError, "o teste não abre"):
            self.confere(lambda b: b.replace(b"\r\n", b"\n") if b"\r\n" in b else b.replace(b"\n", b"\r\n"))


class TesteRefeito(unittest.TestCase):
    """O erro de 2022 de cada indicador e técnica, refeito direto de teste_previsoes.csv com contas escritas aqui."""
    @classmethod
    def setUpClass(cls):
        cls.erros = pd.read_csv(TESTE / "teste_erros.csv").set_index(["alvo", "tecnica"])
        cls.previsoes = pd.read_csv(TESTE / "teste_previsoes.csv")

    def grupos(self):
        grupos = list(self.previsoes.groupby(["alvo", "tecnica"]))
        self.assertEqual({chave for chave, _ in grupos}, {(a, t) for a in ALVOS for t in [*TECNICAS, MEDIA_DAS_3]})
        for chave, d in grupos:
            self.assertEqual(d.cod_ibge.nunique(), 853)
            self.assertEqual(len(d), 853)
            with self.subTest(indicador=chave[0], tecnica=chave[1]):
                yield self.erros.loc[chave], d

    def test_erro_absoluto_medio(self):
        for gravado, d in self.grupos():
            self.assertAlmostEqual(sum(abs(d.p_frente - d.y1)) / 853, gravado.teste_mae, places=9)
            for regra in ("persistencia", "convergencia", "tendencia_comum", "tendencia_regional"):
                self.assertAlmostEqual(sum(abs(d[f"p_{regra}"] - d.y1)) / 853, gravado[f"teste_mae_{regra}"], places=9)

    def test_r2(self):
        for gravado, d in self.grupos():
            erro2 = sum((d.y1 - d.p_frente) ** 2)
            mudanca = d.y1 - d.y0
            self.assertAlmostEqual(1 - erro2 / sum((mudanca - mudanca.mean()) ** 2), gravado.teste_r2_mudanca, places=9)
            self.assertAlmostEqual(1 - erro2 / sum((d.y1 - d.y1.mean()) ** 2), gravado.teste_r2_nivel, places=9)

    def test_repetir_2010_e_o_valor_de_2010(self):
        np.testing.assert_allclose(self.previsoes.p_persistencia, self.previsoes.y0)

    def test_intervalos_contra_as_regras(self):
        for gravado, d in self.grupos():
            for regra in ("persistencia", "convergencia"):
                refeito = habilidade_boot(d.y1.to_numpy(), d.p_frente, d[f"p_{regra}"], d.cod_imediata)
                np.testing.assert_allclose(refeito, [gravado[f"teste_hab_{regra}{s}"] for s in ("", "_lo95", "_hi95")],
                                           atol=1e-9)

    def test_modelo_completo_e_o_mesmo_do_teste(self):
        """A previsão "completa" da comparação sem o satélite tem de ser a do teste."""
        d = pd.read_csv(SEM_SATELITE / "sem_satelite_previsoes.csv").query("periodo == 'teste'")
        junto = d.merge(self.previsoes, on=["alvo", "tecnica", "cod_ibge"], suffixes=("_s", "_t"), validate="1:1")
        self.assertEqual(len(junto), 8 * 4 * 853)
        np.testing.assert_allclose(junto.p_completo, junto.p_frente, rtol=1e-9)


class IteracoesDoSVM(unittest.TestCase):
    """A contagem das iterações (src/6_estimacao/svm_iteracoes.py): para no limite dado, e não muda a previsão."""

    @classmethod
    def setUpClass(cls):
        sorteio = np.random.default_rng(SEMENTE)
        cls.X = sorteio.normal(size=(60, 3))
        cls.y = cls.X[:, 0] ** 2 + sorteio.normal(scale=0.1, size=60)
        cls.params = {"C": 1.0, "epsilon": 0.05, "degree": 2, "coef0": 1.0, "gamma": 0.1}

    def preve(self):
        return definicoes.nova_tecnica("SVM poli", self.params).fit(self.X, self.y).predict(self.X)

    def test_para_no_limite_so_se_ele_for_pequeno(self):
        with svm_iteracoes.conta_iteracoes(5) as poucos:
            self.preve()
        with svm_iteracoes.conta_iteracoes(svm_iteracoes.limite_do_modelo()) as muitos:
            self.preve()
        self.assertEqual(poucos, [(5, True)])
        self.assertEqual(len(muitos), 1)
        self.assertGreater(muitos[0][0], 5)
        self.assertFalse(muitos[0][1])

    def test_contar_nao_muda_a_previsao(self):
        with svm_iteracoes.conta_iteracoes(svm_iteracoes.limite_do_modelo()):
            contando = self.preve()
        np.testing.assert_array_equal(contando, self.preve())

    def test_tabela_gravada(self):
        """Em cada indicador, 12 combinações em 5 partes e o ajuste final: 61 treinos, 488 nos oito."""
        t = pd.read_csv(CONFERENCIAS / "svm_iteracoes.csv")
        limite = svm_iteracoes.limite_do_modelo()
        self.assertEqual(list(zip(t.variante, t.limite_de_iteracoes)),
                         [(v, n) for n in (limite, 10 * limite) for v in ("completo", "sem_satelite")])
        self.assertEqual(set(t.treinos), {len(ALVOS) * (len(definicoes.grade("SVM poli", 12)) * 5 + 1)})
        self.assertTrue(((t.maior_numero_de_iteracoes == t.limite_de_iteracoes) == (t.pararam_no_limite > 0)).all())


if __name__ == "__main__":
    unittest.main()
