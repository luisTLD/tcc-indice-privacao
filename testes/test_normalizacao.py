"""Normalização e forma de agregar: exemplos à mão e as tabelas gravadas contra as outras tabelas do projeto."""
import unittest

import numpy as np
import pandas as pd

import normalizacao as no
from config import RES_COMPARACAO
from indices import ANOS, PESOS_IGUAIS, censo, privacoes

# divisores: vetorial, raiz de 15^2 + 36^2 = 39 e raiz de 20^2 + 15^2 = 25; mín-máx, 36 e 20
TRES_MUNICIPIOS, W = np.array([[0.0, 0], [15, 20], [36, 15]]), [0.5, 0.5]


def soma_lenta(X, w, ref, norma):
    """A soma um município e uma privação por vez."""
    out = []
    for linha in X:
        total = 0.0
        for j, x in enumerate(linha):
            coluna = [float(r) for r in ref[:, j]]
            if norma == "vetorial":
                x = x / sum(r ** 2 for r in coluna) ** 0.5
            elif norma == "minmax":
                x = (x - min(coluna)) / (max(coluna) - min(coluna))
            total += w[j] * x
        out.append(total)
    return out


class AMao(unittest.TestCase):
    def test_soma(self):
        """O segundo município, (15; 20), com pesos 0,5. Sem normalizar: 7,5 + 10 = 17,5. Vetorial: (15/39 + 20/25) / 2 =
        (25/65 + 52/65) / 2 = 77/130. Mín-máx: (15/36 + 1) / 2 = 17/24."""
        for norma, valor in (("nenhuma", 17.5), ("vetorial", 77 / 130), ("minmax", 17 / 24)):
            with self.subTest(norma=norma):
                self.assertAlmostEqual(no.soma(TRES_MUNICIPIOS, W, TRES_MUNICIPIOS, norma)[1], valor)

    def test_o_menor_valor_vira_zero_so_no_minmax(self):
        """Coluna 10, 20, 30, peso 1: no mín-máx, 0; 0,5; 1. Na vetorial, o 10 vira 10 / raiz de 1400, e não 0."""
        coluna = np.array([[10.0], [20], [30]])
        np.testing.assert_allclose(no.soma(coluna, [1], coluna, "minmax"), [0, 0.5, 1])
        self.assertAlmostEqual(no.soma(coluna, [1], coluna, "vetorial")[0], 10 / 1400 ** 0.5)

    def test_peso_equivalente(self):
        """Vetorial: 0,5/39 e 0,5/25, na proporção 25 para 39: 25/64 e 39/64. Mín-máx: 1/36 e 1/20, 5 para 9: 5/14 e 9/14."""
        np.testing.assert_allclose(no.peso_equivalente(W, TRES_MUNICIPIOS, "vetorial"), [25 / 64, 39 / 64])
        np.testing.assert_allclose(no.peso_equivalente(W, TRES_MUNICIPIOS, "minmax"), [5 / 14, 9 / 14])
        np.testing.assert_allclose(no.peso_equivalente(W, TRES_MUNICIPIOS, "nenhuma"), W)

    def test_normalizacao_desconhecida_da_erro(self):
        with self.assertRaises(ValueError):
            no.soma(TRES_MUNICIPIOS, W, TRES_MUNICIPIOS, "outra")

    def test_o_que_muda(self):
        self.assertEqual(no.o_que_muda("soma | nenhuma", "soma | vetorial"), "normalização")
        self.assertEqual(no.o_que_muda("soma | vetorial", "distância | vetorial"), "forma de agregar")
        self.assertEqual(no.o_que_muda("soma | nenhuma", "distância | vetorial"), "as duas")


class ComOsDados(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X = {a: privacoes(censo(a)).to_numpy(float) for a in ANOS}
        cls.ref, cls.w = np.vstack(list(cls.X.values())), PESOS_IGUAIS.to_numpy(float)
        cls.gravadas = {n: pd.read_csv(RES_COMPARACAO / f"normalizacao_{n}.csv")
                        for n in ("pares", "medidas", "estabilidade", "pesos")}

    def test_soma_por_outro_caminho_em_40_municipios(self):
        for norma in no.NORMAS:
            with self.subTest(norma=norma):
                np.testing.assert_allclose(no.soma(self.X[2022][:40], self.w, self.ref, norma),
                                           soma_lenta(self.X[2022][:40], self.w, self.ref, norma))

    def test_soma_normalizada_e_uma_soma_com_outros_pesos(self):
        """As duas só diferem por uma constante somada e outra multiplicada: correlação 1."""
        for norma in no.NORMAS:
            outra = self.X[2022] @ no.peso_equivalente(self.w, self.ref, norma)
            self.assertAlmostEqual(np.corrcoef(outra, no.soma(self.X[2022], self.w, self.ref, norma))[0, 1], 1, places=12)

    def test_os_dois_cantos_do_artigo(self):
        """A soma sem normalizar e a distância vetorial são os pesos iguais e o TOPSIS das outras tabelas."""
        cantos = {"iguais": ("soma", "nenhuma"), "TOPSIS": ("distância", "vetorial")}
        publicas = {n: pd.read_csv(RES_COMPARACAO / f"{n}.csv") for n in ("qualidade", "concordancia", "estabilidade")}
        medidas = ["spearman", "dif_media_posicao", "tres_piores_em_comum_de_39"]
        c, p = publicas["concordancia"], self.gravadas["pares"]
        p = p[(p.forma_a == "soma") & (p.normalizacao_a == "nenhuma")
              & (p.forma_b == "distância") & (p.normalizacao_b == "vetorial")]
        c = c[(c.indice_a == "iguais") & (c.indice_b == "TOPSIS")]
        self.assertEqual(len(p), 3)
        np.testing.assert_allclose(p.set_index("ano")[medidas], c.set_index("ano")[medidas], rtol=0, atol=1e-12)
        for indice, (forma, norma) in cantos.items():
            for minha, publica, chaves, colunas in (("medidas", "qualidade", ["ano"], ["info_retida", "discriminante"]),
                                                    ("estabilidade", "estabilidade", ["de", "para"], medidas)):
                a, b = self.gravadas[minha], publicas[publica]
                a = a[(a.forma == forma) & (a.normalizacao == norma)].set_index(chaves)[colunas]
                b = b[b.indice == indice].set_index(chaves)[colunas]
                with self.subTest(indice=indice, tabela=publica):
                    self.assertEqual(len(a), 3)
                    np.testing.assert_allclose(a, b.loc[a.index], rtol=0, atol=1e-12)

    def test_tabelas_gravadas_iguais_a_conta_refeita(self):
        for nome, refeita in no.tabelas(self.X, self.w).items():
            with self.subTest(tabela=nome):
                pd.testing.assert_frame_equal(refeita, self.gravadas[nome.removeprefix("normalizacao_")], rtol=1e-9)


if __name__ == "__main__":
    unittest.main()
