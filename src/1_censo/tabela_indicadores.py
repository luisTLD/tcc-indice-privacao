"""Tabela dos indicadores do Censo com as regiões de cada município: a base de todos os índices e da estimação. Leva 2 s.

Lê dados/tratados/municipios_mg.csv e dados/tratados/por_fonte/censo.csv. Grava dados/tratados/alvos_censo.csv: 853
municípios x 2000, 2010 e 2022. Não usa nada do satélite.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import POR_FONTE, TRATADOS                 # noqa: E402
from fontes import ANOS_CENSO, municipios_mg           # noqa: E402

mg = municipios_mg()
base = mg[["cod_ibge", "nome", "cod_intermediaria", "intermediaria", "cod_imediata", "imediata", "no_recorte"]]

alvos = base.merge(pd.read_csv(POR_FONTE / "censo.csv"), on="cod_ibge", how="right", validate="1:m")
assert len(alvos) == 853 * 3 and set(alvos.ano) == set(ANOS_CENSO)
TRATADOS.mkdir(parents=True, exist_ok=True)
alvos.to_csv(TRATADOS / "alvos_censo.csv", index=False, encoding="utf-8-sig")
print(f"alvos {alvos.shape}")
