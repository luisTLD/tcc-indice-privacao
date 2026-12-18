"""Funções comuns dos índices de privação: municípios, Censo, as 6 privações, pesos iguais, TOPSIS e listas dos piores.

Usado pelas etapas 3 (índices), 4 (otimização), 5 (comparação) e 7 (figuras). Lê só dados/tratados/alvos_censo.csv; não
grava nada e não depende do satélite nem da estimação.

As 6 privações, em % (maior = pior), com os pesos iguais entre as 3 dimensões e, dentro de cada uma, entre os itens:
  renda: pobres (1/3);
  serviços: sem água da rede, sem esgoto na rede, sem lixo coletado (1/9 cada);
  educação: analfabetos de 15 anos ou mais, 25 anos ou mais sem o fundamental completo (1/6 cada).

TOPSIS (Technique for Order of Preference by Similarity to Ideal Solution): cada município é um ponto no espaço dos
critérios; a nota mede a distância ao melhor ponto (ideal) em relação à distância ao pior (anti-ideal).
  1. normalização vetorial: cada critério dividido pela raiz da soma dos quadrados na referência;
  2. multiplicação pelo peso do critério;
  3. ideal = menor valor de cada critério na referência; anti-ideal = maior;
  4. d_ideal e d_anti = distâncias euclidianas ao ideal e ao anti-ideal;
  5. nota = d_ideal / (d_ideal + d_anti): 0 = melhor situação, 1 = pior.
"""
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from config import TRATADOS

ANOS = (2000, 2010, 2022)
DIMENSOES = ["renda", "serviços", "educação"]
_PRIVACOES = {"pobres": ("renda", 1 / 3), "sem_agua": ("serviços", 1 / 9), "sem_esgoto": ("serviços", 1 / 9),
              "sem_lixo": ("serviços", 1 / 9), "analf": ("educação", 1 / 6), "sem_fund": ("educação", 1 / 6)}
PRIVACOES = list(_PRIVACOES)
DIMENSAO = {j: dimensao for j, (dimensao, _) in _PRIVACOES.items()}
PESOS_IGUAIS = pd.Series({j: peso for j, (_, peso) in _PRIVACOES.items()})


def municipios():
    """Nome e regiões dos 853 municípios, pelo código do IBGE."""
    a = pd.read_csv(TRATADOS / "alvos_censo.csv")
    m = (a[a.ano == 2022][["cod_ibge", "nome", "cod_intermediaria", "intermediaria", "cod_imediata", "imediata"]]
         .set_index("cod_ibge"))
    for c in ("intermediaria", "imediata"):             # a API do IBGE grafa "Juíz de Fora"; o nome certo é sem acento
        m[c] = m[c].str.replace("Juíz de Fora", "Juiz de Fora", regex=False)
    return m


MUN = municipios()


def censo(ano):
    """Os indicadores de um Censo, pelo código do município."""
    a = pd.read_csv(TRATADOS / "alvos_censo.csv")
    return a[a.ano == ano].set_index("cod_ibge")


def privacoes(v):
    """As 6 privações (%) a partir dos indicadores, na ordem dos municípios de MUN."""
    return pd.DataFrame({"pobres": v["pct_pobres_linha_fixa"], "sem_agua": 100 - v["pct_dom_agua_rede"],
                         "sem_esgoto": 100 - v["pct_dom_esgoto_rede"], "sem_lixo": 100 - v["pct_dom_lixo_coletado"],
                         "analf": 100 - v["taxa_alfabetizacao_15mais"], "sem_fund": 100 - v["pct_25mais_fund_completo"]},
                        index=v.index).reindex(MUN.index)


def indice_pesos_iguais(v):
    """Índice de privação de pesos iguais (0 a 100) direto dos indicadores do Censo: a média das 3 dimensões."""
    return (np.asarray(v["pct_pobres_linha_fixa"], float)
            + (300 - v["pct_dom_agua_rede"] - v["pct_dom_esgoto_rede"] - v["pct_dom_lixo_coletado"]) / 3
            + (200 - v["taxa_alfabetizacao_15mais"] - v["pct_25mais_fund_completo"]) / 2) / 3


def escala(ref, norma):
    """O zero e o divisor de cada coluna: normalizar é calcular (x - zero) / divisor. Os dois saem da referência ref.

    norma: "vetorial" (divide pela raiz da soma dos quadrados), "minmax" (o menor valor vira 0 e o maior, 1) ou
    "nenhuma" (não muda nada).
    """
    ref = np.asarray(ref, float)
    if norma == "vetorial":
        return np.zeros(ref.shape[1]), np.sqrt((ref ** 2).sum(axis=0))
    if norma == "minmax":
        return ref.min(axis=0), ref.max(axis=0) - ref.min(axis=0)
    if norma == "nenhuma":
        return np.zeros(ref.shape[1]), np.ones(ref.shape[1])
    raise ValueError(f"normalização desconhecida: {norma}")


def topsis(X, w, ref, norma="vetorial"):
    """Nota de privação do TOPSIS (0 = melhor, 1 = pior) das linhas de X, com a referência ref (mesmas colunas).

    norma: "vetorial" (a usada no índice), "minmax" ou "nenhuma" (ver escala).
    """
    X, ref, w = np.asarray(X, float), np.asarray(ref, float), np.asarray(w, float)
    zero, divisor = escala(ref, norma)
    V, R = (X - zero) / divisor * w, (ref - zero) / divisor * w
    ideal, anti = R.min(axis=0), R.max(axis=0)        # todos os critérios são "maior = pior"
    d_ideal = np.sqrt(((V - ideal) ** 2).sum(axis=1))
    d_anti = np.sqrt(((V - anti) ** 2).sum(axis=1))
    return d_ideal / (d_ideal + d_anti)


def piores_por_regiao(nota, n):
    """Os n municípios de maior nota em cada uma das 13 regiões intermediárias (empate pelo menor código)."""
    out = set()
    for _, g in MUN.groupby("cod_intermediaria"):
        cods = g.index.to_numpy()
        out |= set(cods[np.lexsort((cods, -nota.reindex(cods).to_numpy()))][:n])
    return out


def tres_piores(nota):
    """Os 3 municípios de maior nota em cada região intermediária: 39, a lista usada no trabalho."""
    return piores_por_regiao(nota, 3)


def quinto_pior(nota):
    """Os 171 municípios de maior nota: um quinto dos 853."""
    return set(nota.sort_values(ascending=False, kind="stable").index[:171])


def compara_ordens(nome, x, y):
    """Uma linha de tabela com o quanto duas notas ordenam os municípios do mesmo jeito."""
    return {"comparacao": nome, "spearman": spearmanr(x, y).statistic, "kendall": kendalltau(x, y).statistic,
            "tres_piores_em_comum_de_39": len(tres_piores(x) & tres_piores(y)),
            "quinto_pior_em_comum_de_171": len(quinto_pior(x) & quinto_pior(y))}


def br(x, casas=1):
    """Número escrito à brasileira: 1.234,5; vazio vira traço."""
    if pd.isna(x):
        return "–"
    s = f"{x:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return s.replace("-", "−")
