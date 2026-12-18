"""Medidas para comparar os índices nos Censos de 2000, 2010 e 2022. Nenhum índice é declarado o melhor.

- Informação retida (medida ave de Libório et al. 2026, eq. 12): média de corr(índice, privação)^2, Pearson, nas 6
  privações;
- Poder discriminante (adaptação da eq. 13 do mesmo artigo): índice reescalado para [0, 1] no Censo (mín-máx), entropia
  de Shannon da contagem em 10 classes de mesma largura, dividida por ln 10 (0 = todos na mesma classe; 1 = espalhados
  por igual);
- Incerteza da ordem (Libório et al. 2026, eq. 10): para cada índice, a média, sobre os outros 5, da diferença média de
  posição entre os dois;
- Concordância: Spearman entre cada par de índices, diferença média de posição e quantos dos 39 "três piores de cada
  região intermediária" coincidem;
- Estabilidade no tempo: as mesmas três contas entre 2000 e 2010, 2010 e 2022, 2000 e 2022, para cada índice (parte da
  mudança é real: não é medida de erro);
- Tamanho da lista: quantos municípios cada índice troca na lista dos pesos iguais com 1, 3, 5 ou 10 por região;
- Pesos sorteados: o quanto a ordem e a lista mudam com 20.000 vetores de pesos comuns dentro dos limites, os mesmos que
  conferem a MaxS e a MaxIR. Mostra o que pesos comuns quaisquer fazem, e não só os do AHP, da MaxS e da MaxIR.
Lê resultados/4_otimizacao/indices.csv e dados/tratados/alvos_censo.csv. Grava, em resultados/5_comparacao/:
qualidade.csv (as três primeiras), concordancia.csv, estabilidade.csv, listas_tamanho.csv e pesos_sorteados.csv.
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC / "comum"), str(SRC / "4_otimizacao")]
from config import RES_COMPARACAO, RES_OTIMIZACAO, SEMENTE      # noqa: E402
from indices import (ANOS, MUN, PESOS_IGUAIS, PRIVACOES, censo, piores_por_regiao, privacoes, tres_piores)   # noqa: E402
from pesos_otimizados import N_SORTEIO, sorteia_pesos           # noqa: E402

INDICES = ["iguais", "AHP", "TOPSIS", "BoD", "MaxS", "MaxIR"]
TAMANHOS = (1, 3, 5, 10)                               # municípios por região nas listas; o trabalho usa 3


def info_retida(v, X):
    """Média dos quadrados das correlações entre o índice v e cada coluna de X."""
    return float(np.mean([np.corrcoef(v, X[:, j])[0, 1] ** 2 for j in range(X.shape[1])]))


def discriminante(v, classes=10):
    """Entropia de Shannon do índice v em classes de mesma largura, de 0 a 1."""
    v = np.asarray(v, float)
    u = (v - v.min()) / (v.max() - v.min())
    n, _ = np.histogram(u, bins=classes, range=(0, 1))
    p = n[n > 0] / n.sum()
    return float(-(p * np.log(p)).sum() / np.log(classes))


def dif_posicao(u, v):
    """Diferença média de posição entre as ordens de u e de v."""
    return float(np.mean(np.abs(rankdata(u) - rankdata(v))))


def compara_par(x, y):
    """Spearman, diferença média de posição e municípios em comum entre os 39 piores."""
    return {"spearman": spearmanr(x, y).statistic, "dif_media_posicao": dif_posicao(x, y),
            "tres_piores_em_comum_de_39": len(tres_piores(x) & tres_piores(y))}


def calcula_medidas(V, X):
    """Todas as medidas. V: {Censo: tabela municípios por índices, pelo código do município}; X: {Censo: matriz
    municípios por privações, na mesma ordem}. Devolve as tabelas qualidade, concordancia e estabilidade."""
    anos, nomes = list(V), list(V[next(iter(V))].columns)
    qualidade, concordancia, estabilidade = [], [], []
    for a in anos:
        for k in nomes:
            v = V[a][k].to_numpy(float)
            dos_outros = [dif_posicao(v, V[a][o]) for o in nomes if o != k]
            qualidade.append({"indice": k, "ano": a, "info_retida": info_retida(v, X[a]),
                              "discriminante": discriminante(v), "incerteza_ordem": float(np.mean(dos_outros))})
        for k1, k2 in combinations(nomes, 2):
            concordancia.append({"ano": a, "indice_a": k1, "indice_b": k2, **compara_par(V[a][k1], V[a][k2])})
    for k in nomes:
        for de, para in [(2000, 2010), (2010, 2022), (2000, 2022)]:
            estabilidade.append({"indice": k, "de": de, "para": para, **compara_par(V[de][k], V[para][k])})
    return {"qualidade": pd.DataFrame(qualidade), "concordancia": pd.DataFrame(concordancia),
            "estabilidade": pd.DataFrame(estabilidade)}


def trocas_por_tamanho(V, tamanhos=TAMANHOS):
    """Municípios que cada índice troca na lista dos pesos iguais, com n municípios por região em vez de 3."""
    linhas = []
    for a in V:
        for n in tamanhos:
            base = piores_por_regiao(V[a]["iguais"], n)
            linhas += [{"ano": a, "por_regiao": n, "vagas": len(base), "indice": k,
                        "trocas": len(base - piores_por_regiao(V[a][k], n))} for k in V[a].columns if k != "iguais"]
    return pd.DataFrame(linhas)


def compara_com_iguais(X, W):
    """Spearman com os pesos iguais e municípios trocados nas 39 vagas, para cada vetor de pesos (linha) de W. X: matriz
    municípios por privações de um Censo, na ordem de MUN. É a conta de compara_par, feita para todos os vetores de uma vez."""
    iguais, notas = X @ PESOS_IGUAIS[PRIVACOES].to_numpy(float), X @ W.T
    p, q = rankdata(iguais), rankdata(notas, axis=0)
    p, q = p - p.mean(), q - q.mean(axis=0)
    spearman = p @ q / np.sqrt((p ** 2).sum() * (q ** 2).sum(axis=0))
    em_comum = np.zeros(len(W), int)
    for linhas in MUN.reset_index().groupby("cod_intermediaria").indices.values():
        linhas = linhas[np.argsort(MUN.index[linhas])]                       # empate pelo menor código
        base = np.argsort(-iguais[linhas], kind="stable")[:3]
        em_comum += np.isin(np.argsort(-notas[linhas], axis=0, kind="stable")[:3], base).sum(axis=0)
    return spearman, 39 - em_comum


def resume_sorteio(V, X, W):
    """Uma linha por Censo: o quanto os vetores de pesos sorteados (linhas de W) se afastam dos pesos iguais, ao lado do
    BoD. As partes vão de 0 a 1."""
    linhas = []
    for a in X:
        spearman, trocas = compara_com_iguais(X[a], W)
        bod = compara_par(V[a]["iguais"], V[a]["BoD"])
        linhas.append({"ano": a, "vetores": len(W), "spearman_mediana": np.median(spearman), "spearman_menor": spearman.min(),
                       "parte_099_ou_mais": np.mean(spearman >= 0.99), "parte_mais_longe_que_bod": np.mean(spearman < bod["spearman"]),
                       "trocas_mediana": np.median(trocas), "trocas_maior": trocas.max(),
                       "parte_troca_como_bod_ou_mais": np.mean(trocas >= 39 - bod["tres_piores_em_comum_de_39"])})
    return pd.DataFrame(linhas)


if __name__ == "__main__":
    RES_COMPARACAO.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(RES_OTIMIZACAO / "indices.csv")
    assert list(d.columns[-len(INDICES):]) == INDICES and len(d) == 3 * 853
    V = {a: d[d.ano == a].set_index("cod_ibge").reindex(MUN.index)[INDICES] for a in ANOS}
    X = {a: privacoes(censo(a))[PRIVACOES].to_numpy(float) for a in ANOS}
    for a in ANOS:                                                           # todos com maior = pior
        assert all(np.corrcoef(V[a][k], X[a][:, 0])[0, 1] > 0 for k in INDICES)
        assert np.allclose(V[a]["iguais"], X[a] @ PESOS_IGUAIS[PRIVACOES].to_numpy(float))
    sorteio = sorteia_pesos(N_SORTEIO, np.random.default_rng(SEMENTE + 1))   # os mesmos da conferência da MaxS e da MaxIR
    tabelas = {**calcula_medidas(V, X), "listas_tamanho": trocas_por_tamanho(V), "pesos_sorteados": resume_sorteio(V, X, sorteio)}
    for nome, tabela in tabelas.items():
        tabela.to_csv(RES_COMPARACAO / f"{nome}.csv", index=False)
        print(f"\n== {nome}.csv")
        print(tabela.round(3).to_string(index=False))
