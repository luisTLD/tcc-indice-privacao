"""O que separa o TOPSIS do índice de pesos iguais: a normalização ou a forma de agregar? Censos de 2000, 2010 e 2022.

O TOPSIS do trabalho difere do índice de pesos iguais em duas coisas ao mesmo tempo: divide cada privação pela raiz da
soma dos quadrados (normalização vetorial) e, no lugar de somar, mede a distância ao melhor e ao pior caso. Para ver o
efeito de cada uma, este programa calcula as combinações, sempre com os pesos iguais:

                  sem normalizar            vetorial              mín-máx (extra)
    soma          índice de pesos iguais    soma vetorial         soma mín-máx
    distância     TOPSIS sem normalizar     TOPSIS do trabalho    TOPSIS mín-máx

Duas versões da mesma linha só diferem na normalização; duas da mesma coluna, só na forma de agregar. O efeito de uma
depende de onde a outra está, e os dois não se somam.
O zero e o divisor de cada privação, e os pontos ideal e anti-ideal, saem dos três Censos juntos.

Numa soma, dividir uma privação por um número é o mesmo que mudar o peso dela: a soma normalizada ordena os municípios
como uma soma sem normalizar com pesos w_j / divisor_j. O programa mostra esses pesos equivalentes.

As medidas são as do medidas.py. Lê dados/tratados/alvos_censo.csv e resultados/4_otimizacao/indices.csv (só para conferir).
Grava, em resultados/5_comparacao/:
- normalizacao_pares.csv         o quanto cada duas versões ordenam igual, em cada Censo, e o que muda entre elas
- normalizacao_medidas.csv       a informação retida e o poder discriminante de cada versão
- normalizacao_estabilidade.csv  o quanto a ordem de cada versão se mantém entre os Censos
- normalizacao_pesos.csv         o divisor de cada privação e o peso equivalente numa soma sem normalizar
"""
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import RES_COMPARACAO, RES_OTIMIZACAO                                              # noqa: E402
from indices import ANOS, MUN, PESOS_IGUAIS, PRIVACOES, censo, escala, privacoes, topsis       # noqa: E402
from medidas import calcula_medidas                                                           # noqa: E402

NORMAS = ["nenhuma", "vetorial", "minmax"]


def soma(X, w, ref, norma):
    """Soma ponderada das privações normalizadas, com o zero e o divisor tirados da referência ref."""
    zero, divisor = escala(ref, norma)
    return (np.asarray(X, float) - zero) / divisor @ np.asarray(w, float)


FORMAS = {"soma": soma, "distância": topsis}
VERSOES = {f"{forma} | {norma}": (forma, norma) for forma, norma in product(FORMAS, NORMAS)}


def peso_equivalente(w, ref, norma):
    """Os pesos de uma soma sem normalizar que ordena igual à soma normalizada; somam 1."""
    p = np.asarray(w, float) / escala(ref, norma)[1]
    return p / p.sum()


def o_que_muda(a, b):
    (forma_a, norma_a), (forma_b, norma_b) = VERSOES[a], VERSOES[b]
    if forma_a == forma_b:
        return "normalização"
    return "forma de agregar" if norma_a == norma_b else "as duas"


def separa_nome(tabela, coluna, fim=""):
    """Troca a coluna com o nome da versão por duas: forma de agregar e normalização."""
    i = tabela.columns.get_loc(coluna)
    tabela.insert(i, f"forma{fim}", [VERSOES[v][0] for v in tabela[coluna]])
    tabela.insert(i + 1, f"normalizacao{fim}", [VERSOES[v][1] for v in tabela[coluna]])
    return tabela.drop(columns=coluna)


def calcula_versoes(X, w):
    """{Censo: tabela municípios por 6 versões}, com a referência nos Censos de X juntos."""
    ref = np.vstack(list(X.values()))
    return {a: pd.DataFrame({v: FORMAS[forma](x, w, ref, norma) for v, (forma, norma) in VERSOES.items()}, index=MUN.index)
            for a, x in X.items()}


def tabelas(X, w):
    m = calcula_medidas(calcula_versoes(X, w), X)
    pares = m["concordancia"]
    pares.insert(1, "o_que_muda", [o_que_muda(a, b) for a, b in zip(pares.indice_a, pares.indice_b)])
    ref = np.vstack(list(X.values()))
    pesos = [{"normalizacao": norma, "privacao": p, "peso": w[j], "divisor": escala(ref, norma)[1][j],
              "peso_equivalente": peso_equivalente(w, ref, norma)[j]} for norma in NORMAS for j, p in enumerate(PRIVACOES)]
    return {"normalizacao_pares": separa_nome(separa_nome(pares, "indice_a", "_a"), "indice_b", "_b"),
            # a incerteza da ordem fica de fora: calculada entre estas versões, não se compara com a dos seis índices
            "normalizacao_medidas": separa_nome(m["qualidade"].drop(columns="incerteza_ordem"), "indice"),
            "normalizacao_estabilidade": separa_nome(m["estabilidade"], "indice"),
            "normalizacao_pesos": pd.DataFrame(pesos)}


if __name__ == "__main__":
    RES_COMPARACAO.mkdir(parents=True, exist_ok=True)
    X = {a: privacoes(censo(a))[PRIVACOES].to_numpy(float) for a in ANOS}
    w = PESOS_IGUAIS[PRIVACOES].to_numpy(float)
    gravados, versoes = pd.read_csv(RES_OTIMIZACAO / "indices.csv"), calcula_versoes(X, w)
    for a in ANOS:                                    # dois dos quatro cantos são os índices que o trabalho já usa
        g = gravados[gravados.ano == a].set_index("cod_ibge").loc[MUN.index]
        assert np.allclose(versoes[a]["soma | nenhuma"], g.iguais, rtol=0, atol=1e-9)
        assert np.allclose(versoes[a]["distância | vetorial"], g.TOPSIS, rtol=0, atol=1e-12)
    for nome, tabela in tabelas(X, w).items():
        tabela.to_csv(RES_COMPARACAO / f"{nome}.csv", index=False)
        print(f"\n== {nome}.csv")
        print(tabela.round(4).to_string(index=False))
