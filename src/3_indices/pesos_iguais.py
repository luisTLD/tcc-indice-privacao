"""Índice de privação de pesos iguais em Minas Gerais e a contribuição de cada privação, nos Censos de 2000, 2010 e 2022.

As 6 privações e os pesos estão em src/comum/indices.py. O índice de um município é a soma ponderada das privações, em %.
Valor de Minas Gerais: média dos municípios ponderada pela população. Contribuição de uma privação: peso * % / índice
(Alkire et al. 2015, p. 165-166).
Lê dados/tratados/alvos_censo.csv. Grava resultados/3_indices/indice_pesos_iguais_mg.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import RES_INDICES                         # noqa: E402
from indices import ANOS, MUN, PESOS_IGUAIS, PRIVACOES, censo, privacoes   # noqa: E402


def media_pela_populacao(x, populacao):
    return float(np.average(x, weights=populacao))


def indice_e_contribuicoes(ano):
    """O índice de Minas Gerais no Censo e a parte dele, em %, que vem de cada privação."""
    c = censo(ano)
    populacao, x = c.populacao.reindex(MUN.index), privacoes(c)
    indice = x.mul(PESOS_IGUAIS).sum(axis=1)
    total = media_pela_populacao(indice, populacao)
    return {"ano": ano, "IMP": total,
            **{f"contrib_{j}": 100 * PESOS_IGUAIS[j] * media_pela_populacao(x[j], populacao) / total for j in PRIVACOES}}


if __name__ == "__main__":
    RES_INDICES.mkdir(parents=True, exist_ok=True)
    tabela = pd.DataFrame([indice_e_contribuicoes(ano) for ano in ANOS])
    tabela.to_csv(RES_INDICES / "indice_pesos_iguais_mg.csv", index=False)
    print(tabela.round(2).to_string())
