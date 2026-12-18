"""Tempos (src/comum/mede_tempos.py): a leitura do log, a contagem dos treinos e as tabelas gravadas. Nada é medido aqui."""
import unittest

import mede_tempos as mt
import pandas as pd

LOG = """
===== rodar_tudo 01/02/2026 10:00:00 etapas: censo, indices (a partir de municipios.py)
ok  src/1_censo/municipios.py  5 s
FALHOU  src/3_indices/topsis.py (código 1)

===== rodar_tudo 03/02/2026 10:00:00 etapas: indices (a partir de topsis.py)
ok  src/3_indices/topsis.py  3 s
ok  src/3_indices/topsis.py  4 s
===== fim: 0.1 min
"""


class Contas(unittest.TestCase):
    def test_vale_a_ultima_rodada_que_terminou(self):
        self.assertEqual(mt.tempos_do_log(LOG), {"src/1_censo/municipios.py": (5, "01/02/2026"),
                                                 "src/3_indices/topsis.py": (4, "03/02/2026")})

    def test_treinos_por_busca(self):
        # 12 + 8 + 10 combinações; em 3 partes, 30 * 3 = 90, e mais um ajuste final por técnica
        self.assertEqual(mt.treinos_por_busca(3), 93)
        self.assertEqual(mt.treinos_por_busca(5), 153)


class Gravadas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tempos = pd.read_csv(mt.TEMPOS / "tempos.csv").set_index("conta")
        cls.medicoes = pd.read_csv(mt.TEMPOS / "medicoes.csv")
        cls.programas = pd.read_csv(mt.TEMPOS / "programas.csv").set_index("programa")

    def test_mediana_das_tres_repeticoes(self):
        for conta, m in self.medicoes.groupby("conta"):
            menor, meio, maior = sorted(m.segundos)
            t = self.tempos.loc[conta]
            self.assertEqual((t.menor, t.segundos, t.maior, t.repeticoes), (menor, meio, maior, 3), conta)

    def test_um_tempo_por_programa_do_rodar_tudo(self):
        self.assertEqual(list(self.programas.index), [p for _, p, *_ in mt.PASSOS])
        inteiros = self.tempos[self.tempos.programa.notna()]
        self.assertEqual(list(inteiros.segundos), list(self.programas.segundos[inteiros.programa]))

    def test_outra_rodada_tem_todos_os_programas_menos_o_do_artigo(self):
        outra = pd.read_csv(mt.TEMPOS / "outra_rodada.csv")
        self.assertEqual(list(outra.programa), [p for etapa, p, *_ in mt.PASSOS if etapa != "artigo"])
        self.assertEqual(set(outra.medido_em), {"13/12/2026"})

    def test_maquina_so_com_o_combinado(self):
        itens = list(pd.read_csv(mt.TEMPOS / "maquina.csv").item)
        self.assertEqual(itens, ["processador", "núcleos físicos", "processadores lógicos", "memória (GB)", "sistema",
                                 "Python", *mt.BIBLIOTECAS, "lido em"])


if __name__ == "__main__":
    unittest.main()
