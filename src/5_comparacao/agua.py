"""Quanto os índices mudam com a outra definição de água do Censo de 2022. Leva cerca de 6 minutos (quase tudo é a MaxS).

O Censo de 2022 separa ter ligação à rede de água (a definição do trabalho, pct_dom_agua_rede) e usar a rede como forma
principal (pct_dom_agua_rede_principal, sempre igual ou menor). Em 2000 e 2010 as duas são a mesma. Este programa troca
a primeira pela segunda, refaz os seis índices e compara cada um com ele mesmo na definição do trabalho:
- pesos iguais e AHP: os mesmos pesos, com a privação "sem água" nova;
- TOPSIS, BoD, MaxS e MaxIR: refeitos por inteiro, com os limites e as sementes do trabalho. Como os quatro usam os três
  Censos juntos, 2000 e 2010 também mudam um pouco.
Nos pesos iguais a água pesa 1/9: o índice de cada município sobe (cobertura ligada - cobertura principal) / 9.

Não confundir com a conta da água de src/6_estimacao/confere_estimacao.py (agua_definicao.csv): aquela compara as
previsões do modelo com as duas definições. Esta é sobre os índices e não usa o modelo.

As medidas são as do medidas.py. Lê dados/tratados/alvos_censo.csv, resultados/3_indices/ahp_pesos.csv e, em
resultados/4_otimizacao/, indices.csv, pesos.csv e bod_participacao.csv (a definição do trabalho). Grava, em
resultados/5_comparacao/:
- agua.csv             em cada Censo e índice: Minas Gerais, média dos municípios e o quanto a ordem muda
- agua_pesos.csv       os pesos de cada método nas duas definições
- agua_bod.csv         a participação mediana de cada dimensão no BoD e os municípios na fronteira
- agua_municipios.csv  em 2022, a cobertura, o índice de pesos iguais e a posição em cada índice, nas duas definições
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

RAIZ_SRC = Path(__file__).resolve().parents[1]
for pasta in ("comum", "4_otimizacao"):
    sys.path.insert(0, str(RAIZ_SRC / pasta))
from config import RES_COMPARACAO, RES_INDICES, RES_OTIMIZACAO                     # noqa: E402
from indices import ANOS, DIMENSAO, MUN, PESOS_IGUAIS, PRIVACOES, censo, privacoes   # noqa: E402
from medidas import INDICES, compara_par                                           # noqa: E402
import pesos_otimizados as po                                                      # noqa: E402

LIGADA, PRINCIPAL = "pct_dom_agua_rede", "pct_dom_agua_rede_principal"


def com_a_rede_principal(dados):
    """Os mesmos indicadores, com a rede como forma principal no lugar da ligação à rede."""
    return {a: d.assign(**{LIGADA: d[PRINCIPAL]}) for a, d in dados.items()}


def matrizes(dados):
    return {a: privacoes(d)[PRIVACOES].to_numpy(float) for a, d in dados.items()}


def maior_dif_posicao(u, v):
    """A maior diferença de posição de um município entre as ordens de u e de v."""
    return float(np.abs(rankdata(u) - rankdata(v)).max())


def tabela_medidas(antes, depois, populacao):
    """Uma linha por Censo e índice: cada índice contra ele mesmo. antes e depois: {Censo: tabela municípios por índices}."""
    linhas = []
    for a in antes:
        for k in antes[a].columns:
            x, y = antes[a][k], depois[a][k]
            linhas.append({"ano": a, "indice": k,
                           "mg_ligada": np.average(x, weights=populacao[a]), "mg_principal": np.average(y, weights=populacao[a]),
                           "media_ligada": x.mean(), "media_principal": y.mean(),
                           "maior_mudanca_do_valor": (y - x).abs().max(), **compara_par(x, y),
                           "maior_dif_posicao": maior_dif_posicao(x, y)})
    return pd.DataFrame(linhas)


def tabela_municipios(antes, depois, dados):
    """Em 2022, um município por linha. Posição 1 = maior privação; mudanca_: posições que ele sobe na lista dos piores."""
    ligada, principal = (dados[2022][c].reindex(MUN.index) for c in (LIGADA, PRINCIPAL))
    t = pd.DataFrame({"municipio": MUN.nome, "regiao": MUN.intermediaria, "agua_ligada": ligada, "agua_principal": principal,
                      "diferenca": ligada - principal, "indice_ligada": antes[2022]["iguais"],
                      "indice_principal": depois[2022]["iguais"]}, index=MUN.index)
    for k in antes[2022].columns:
        t[f"posicao_{k}_ligada"], t[f"posicao_{k}_principal"] = rankdata(-antes[2022][k]), rankdata(-depois[2022][k])
        t[f"mudanca_{k}"] = t[f"posicao_{k}_ligada"] - t[f"posicao_{k}_principal"]
    return t.rename_axis("cod_ibge").reset_index()


if __name__ == "__main__":
    RES_COMPARACAO.mkdir(parents=True, exist_ok=True)
    dados = {a: censo(a) for a in ANOS}
    assert all((dados[a][LIGADA] == dados[a][PRINCIPAL]).all() for a in (2000, 2010))
    X, X_novo = matrizes(dados), matrizes(com_a_rede_principal(dados))
    ahp = pd.read_csv(RES_INDICES / "ahp_pesos.csv")
    pesos_fixos = {"iguais": PESOS_IGUAIS[PRIVACOES].to_numpy(float),
                   "AHP": ahp[ahp.julgador == "grupo"].set_index("privacao").peso_ahp[PRIVACOES].to_numpy(float)}

    # a definição do trabalho sai dos resultados gravados; a outra é calculada aqui, do mesmo jeito
    gravados = pd.read_csv(RES_OTIMIZACAO / "indices.csv")
    antes = {a: gravados[gravados.ano == a].set_index("cod_ibge").reindex(MUN.index)[INDICES] for a in ANOS}
    r = po.calcula_indices(X_novo, pesos_fixos, por_censo=False)
    depois = {a: pd.DataFrame(r["indices"][a], index=MUN.index)[INDICES] for a in ANOS}
    sem_agua = PRIVACOES.index("sem_agua")
    for a in ANOS:                                        # nas somas com pesos fixos, a mudança é a da água vezes o peso dela
        subiu = (dados[a][LIGADA] - dados[a][PRINCIPAL]).reindex(MUN.index)
        for k, w in pesos_fixos.items():
            assert np.allclose(antes[a][k], X[a] @ w, rtol=0, atol=1e-9)
            assert np.allclose(depois[a][k] - antes[a][k], subiu * w[sem_agua], rtol=0, atol=1e-9)

    chave = ["metodo", "base", "privacao", "dimensao"]
    pesos = (pd.read_csv(RES_OTIMIZACAO / "pesos.csv").query("base in ['fixo', '3 Censos']")
             .merge(po.tabela_pesos(r["pesos"]), on=chave, suffixes=("_ligada", "_principal"), validate="one_to_one"))
    assert len(pesos) == 4 * len(PRIVACOES) and (pesos.privacao.map(DIMENSAO) == pesos.dimensao).all()
    bod = (pd.read_csv(RES_OTIMIZACAO / "bod_participacao.csv")
           .merge(po.tabela_bod(r["bod"]), on=["ano", "dimensao"], suffixes=("_ligada", "_principal"), validate="one_to_one"))
    bod = bod[["ano", "dimensao", "mediana_ligada", "mediana_principal", "municipios_ligada", "municipios_principal"]]
    populacao = {a: dados[a].populacao.reindex(MUN.index) for a in ANOS}
    medidas, por_municipio = tabela_medidas(antes, depois, populacao), tabela_municipios(antes, depois, dados)
    for nome, tabela in (("agua", medidas), ("agua_pesos", pesos.drop(columns="base")), ("agua_bod", bod),
                         ("agua_municipios", por_municipio)):
        tabela.to_csv(RES_COMPARACAO / f"{nome}.csv", index=False)
        if nome != "agua_municipios":
            print(f"\n== {nome}.csv")
            print(tabela.round(4).to_string(index=False))
    print("\nFunções objetivo com a rede como forma principal:")
    print(pd.DataFrame(r["otimizacao"])[["metodo", "valor", "melhor_do_sorteio", "evolucao_diferencial", "sucesso"]]
          .round(6).to_string(index=False))
    print("\nOs 10 municípios que mais mudam de posição nos pesos iguais em 2022:")
    maiores = por_municipio.loc[por_municipio.mudanca_iguais.abs().sort_values(ascending=False, kind="stable").index[:10]]
    print(maiores[["municipio", "agua_ligada", "agua_principal", "posicao_iguais_ligada", "posicao_iguais_principal",
                   "mudanca_iguais"]].round(2).to_string(index=False))
