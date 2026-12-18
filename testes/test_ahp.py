"""AHP: exemplos à mão, segunda conta, leitor do arquivo de julgamentos e matriz do grupo."""
import io
import unittest

import numpy as np

import ahp
from indices import PESOS_IGUAIS

EXEMPLO = np.array([[1, 2, 3], [1 / 2, 1, 2], [1 / 3, 1 / 2, 1]])
# o exemplo escrito como arquivo, com um par em ordem trocada, e um segundo julgador oposto ao primeiro nas dimensões
ARQUIVO = ",".join(ahp.COLUNAS) + "\n" + "\n".join([
    "J1,01/01/2000,dimensões,renda,serviços,renda,2", "J1,01/01/2000,dimensões,educação,renda,renda,3",
    "J1,01/01/2000,dimensões,serviços,educação,serviços,2", "J1,01/01/2000,serviços,água,esgoto,igual,",
    "J1,01/01/2000,serviços,água,lixo,igual,1", "J1,01/01/2000,serviços,esgoto,lixo,igual,",
    "J1,01/01/2000,educação,alfabetização,fundamental,igual,",
    "J2,01/01/2000,dimensões,renda,serviços,serviços,2", "J2,01/01/2000,dimensões,renda,educação,educação,3",
    "J2,01/01/2000,dimensões,serviços,educação,educação,2", "J2,01/01/2000,serviços,água,esgoto,igual,",
    "J2,01/01/2000,serviços,água,lixo,igual,", "J2,01/01/2000,serviços,esgoto,lixo,igual,",
    "J2,01/01/2000,educação,alfabetização,fundamental,igual,"])


def pesos_por_potencias(A, voltas=500):
    """O autovetor principal por iteração de potências."""
    w = np.ones(len(A)) / len(A)
    for _ in range(voltas):
        w = A @ w
        w = w / w.sum()
    return w


class Ahp(unittest.TestCase):
    def test_exemplo_a_mao(self):
        """A vale 2 contra B e 3 contra C; B vale 2 contra C. Na matriz de 3, o autovetor é a média geométrica das linhas:
        1. raiz cúbica de 1 * 2 * 3 = 1,8171; de 1/2 * 1 * 2 = 1; de 1/3 * 1/2 * 1 = 0,5503; soma 3,3674;
        2. pesos: 0,5396; 0,2970; 0,1634;
        3. lambda máx, pela primeira linha: (0,5396 + 2 * 0,2970 + 3 * 0,1634) / 0,5396 = 1,6238 / 0,5396 = 3,009;
        4. IC = 0,009 / 2 = 0,0046; RC = 0,0046 / 0,58 = 0,008."""
        w, lambda_max, ic, rc = ahp.pesos_ahp(EXEMPLO)
        np.testing.assert_allclose(w, [0.5396, 0.2970, 0.1634], atol=5.1e-5)
        self.assertAlmostEqual(lambda_max, 3.009, delta=5e-4)
        self.assertAlmostEqual(ic, 0.0046, delta=1e-4)
        self.assertAlmostEqual(rc, 0.008, delta=5e-4)

    def test_segunda_conta(self):
        np.testing.assert_allclose(ahp.pesos_ahp(EXEMPLO)[0], pesos_por_potencias(EXEMPLO))

    def test_os_julgamentos_do_trabalho(self):
        """Dimensões iguais: 1/3 cada. Água e esgoto valem 2 contra o lixo: 2/5, 2/5 e 1/5 dos serviços. Alfabetização vale
        3 contra o fundamental: 3/4 e 1/4 da educação. Pesos finais de pobres, água, esgoto, lixo, alfabetização e
        fundamental: 1/3; 2/15; 2/15; 1/15; 1/4; 1/12, ou 0,333; 0,133; 0,133; 0,067; 0,250; 0,083."""
        do_grupo = ahp.matriz_do_grupo(ahp.le_julgamentos(ahp.ENTRADA))
        np.testing.assert_allclose(ahp.pesos_finais(do_grupo), [1 / 3, 2 / 15, 2 / 15, 1 / 15, 1 / 4, 1 / 12])

    def test_julgamentos_iguais_dao_os_pesos_iguais(self):
        um = {nome: np.ones((len(c), len(c))) for nome, c in ahp.MATRIZES.items()}
        np.testing.assert_allclose(ahp.pesos_finais(um), PESOS_IGUAIS)

    def test_matriz_sem_contradicao(self):
        """Cada comparação é a razão entre 0,5, 0,3 e 0,2: os pesos voltam, lambda máx = 3 e a razão de consistência é 0."""
        conhecidos = np.array([0.5, 0.3, 0.2])
        w, lambda_max, _, rc = ahp.pesos_ahp(conhecidos[:, None] / conhecidos[None, :])
        np.testing.assert_allclose(w, conhecidos)
        self.assertAlmostEqual(lambda_max, 3, places=9)
        self.assertLess(rc, 1e-9)

    def test_dois_criterios_sao_sempre_consistentes(self):
        w, _, _, rc = ahp.pesos_ahp([[1, 4], [1 / 4, 1]])           # 4 contra 1: 4/5 e 1/5
        np.testing.assert_allclose(w, [0.8, 0.2])
        self.assertEqual(rc, 0.0)

    def test_leitor_e_grupo(self):
        lido = ahp.le_julgamentos(io.StringIO(ARQUIVO))
        np.testing.assert_allclose(lido["J1"]["dimensões"], EXEMPLO)
        np.testing.assert_allclose(lido["J2"]["dimensões"], EXEMPLO.T)
        # J1: serviços iguais (1/3 da dimensão cada um) e educação igual (1/2 cada um)
        np.testing.assert_allclose(ahp.pesos_finais(lido["J1"]),
                                   [0.5396, 0.2970 / 3, 0.2970 / 3, 0.2970 / 3, 0.1634 / 2, 0.1634 / 2], atol=5.1e-5)
        np.testing.assert_allclose(ahp.pesos_finais(ahp.matriz_do_grupo(lido)), PESOS_IGUAIS)   # opostos se anulam

    def test_pesos_iguais_reproduzem_o_topsis_gravado(self):
        ahp.confere_com_topsis()
        concordancia, _ = ahp.compara_com_pesos_iguais(PESOS_IGUAIS)
        np.testing.assert_allclose(concordancia.spearman[:2], 1)
        self.assertTrue((concordancia.tres_piores_em_comum_de_39[:2] == 39).all())


if __name__ == "__main__":
    unittest.main()
