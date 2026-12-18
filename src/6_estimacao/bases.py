"""Monta as matrizes da estimação: os dois pares de Censos e as séries anuais de satélite, só com as variáveis usadas.

Lê: dados/tratados/alvos_censo.csv e explicativas_anuais.csv (o Censo e o satélite já tratados).
Grava em dados/tratados/estimacao/:
- par_2000_2010.csv (treino) e par_2010_2022.csv (teste), uma linha por município: identificação e regiões; h (anos do
  par); y0__, y1__ e dy__ dos 8 indicadores (valor no início, no fim e mudança por ano; renda em log); C__<indicador>
  (o Censo de partida); <variável>__t0 (nível no ano de partida) e <variável>__d (variação por ano) de cada variável
  de satélite de definicoes.TRANSF, já transformada;
- anual_desde_2010.csv (2010 a 2022, para o ano_a_ano.py) e anual_desde_2022.csv (2022 a 2025, para o estimativas.py):
  as mesmas variáveis de satélite, transformadas, por município e ano.
Nenhuma entrada usa o Censo de chegada nem a população. Para com erro se uma conferência do fim falhar.

Uso: python -X utf8 src/6_estimacao/bases.py  (cerca de 12 segundos)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import BASES, TRATADOS                     # noqa: E402
from definicoes import (ALVOS, ANOS_EST, REGIOES_MG, TRANSF, checa_entradas, checa_par, escala_do_par,    # noqa: E402
                        transforma)

IDENTIFICACAO = ["cod_ibge", "nome", "no_recorte", "cod_imediata", "cod_intermediaria"]


def satelite(painel, ano):
    """As variáveis de satélite do ano, transformadas (índice = município)."""
    d = painel[painel.ano == ano].set_index("cod_ibge")
    return pd.DataFrame({v: transforma(d[v], tipo) for v, tipo in TRANSF.items()})


def par(censo, painel, t0, t1):
    """Uma linha por município: o Censo de t0 e o de t1, a mudança por ano e o satélite entre os dois."""
    h = t1 - t0
    sat0, sat1 = satelite(painel, t0), satelite(painel, t1)
    c0, c1 = (censo[censo.ano == t].set_index("cod_ibge") for t in (t0, t1))
    identificacao = painel[painel.ano == 2022][IDENTIFICACAO].set_index("cod_ibge")
    cols, partida = {"h": pd.Series(h, index=identificacao.index)}, {}
    for a in ALVOS:
        y0, y1 = pd.Series(escala_do_par(c0[a], a), c0.index), pd.Series(escala_do_par(c1[a], a), c1.index)
        cols[f"y0__{a}"], cols[f"y1__{a}"], cols[f"dy__{a}"] = y0, y1, (y1 - y0) / h
        partida[f"C__{a}"] = y0
    df = pd.concat([identificacao, pd.DataFrame(cols), pd.DataFrame(partida)], axis=1)
    for v in TRANSF:
        df[f"{v}__t0"] = sat0[v]
        df[f"{v}__d"] = (sat1[v] - sat0[v]) / h
    return df.reset_index()


def serie_anual(painel, anos):
    assert set(anos) <= set(painel.ano), "ano sem dado de satélite não é estimado"
    return pd.concat([satelite(painel, t).assign(ano=t).reset_index() for t in anos], ignore_index=True)


def confere(p1, p2, anual10, anual22):
    checa_par(p1, 10)
    checa_par(p2, 12)
    assert set(p1.cod_intermediaria) == set(REGIOES_MG), "as 13 regiões intermediárias de MG"
    checa_entradas([c for c in p1.columns if c.endswith(("__t0", "__d")) or c.startswith("C__")])
    for df in (p1, p2):
        assert df[[f"dy__{a}" for a in ALVOS]].notna().all().all(), "indicador vazio"
    fim, teste = anual10[anual10.ano == 2022].set_index("cod_ibge"), p2.set_index("cod_ibge")
    for v in TRANSF:                                   # a série anual em 2022 é o fim do par de teste
        assert np.allclose(fim[v], teste[f"{v}__t0"] + teste[f"{v}__d"] * 12, equal_nan=True), v


if __name__ == "__main__":
    censo = pd.read_csv(TRATADOS / "alvos_censo.csv")
    painel = pd.read_csv(TRATADOS / "explicativas_anuais.csv").sort_values(["cod_ibge", "ano"]).reset_index(drop=True)
    p1, p2 = par(censo, painel, 2000, 2010), par(censo, painel, 2010, 2022)
    anual10, anual22 = serie_anual(painel, range(2010, 2023)), serie_anual(painel, [2022, *ANOS_EST])
    confere(p1, p2, anual10, anual22)
    BASES.mkdir(parents=True, exist_ok=True)
    for df, nome in ((p1, "par_2000_2010"), (p2, "par_2010_2022"),
                     (anual10, "anual_desde_2010"), (anual22, "anual_desde_2022")):
        df.to_csv(BASES / f"{nome}.csv", index=False)
        print(f"{nome}.csv: {df.shape[0]} linhas, {df.shape[1]} colunas")
    vazios = p1.filter(like="__").isna().mean()
    print("colunas com vazio no treino:", vazios[vazios > 0].round(3).to_dict())
