"""Lista dos 853 municípios de Minas Gerais com as regiões do IBGE e os contornos deles. Leva cerca de 4 s.

A coluna no_recorte marca 250 municípios de 5 regiões intermediárias (Uberlândia, Uberaba, Patos de Minas, Montes
Claros e Belo Horizonte), mais 3 da Região Metropolitana de Belo Horizonte (RMBH) que ficam na região de Divinópolis.
Ela só entra em conferências dos dados; os índices e os modelos usam os 853.

Lê, em dados/brutos/: ibge_localidades/ (API de localidades) e ibge_malhas/ (malha municipal); em dados/apoio/:
rmbh_municipios.csv (os 34 da RMBH).
Grava, em dados/tratados/:
- municipios_mg.csv    os 853 municípios, com as regiões novas (intermediária e imediata) e a mesorregião antiga
- municipios_mg.gpkg   contornos dos 853, com as mesmas colunas
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import APOIO, BRUTOS, TRATADOS             # noqa: E402
from fontes import get_json                            # noqa: E402

REGIOES = {3111: "Uberlândia", 3110: "Uberaba", 3112: "Patos de Minas", 3102: "Montes Claros", 3101: "Belo Horizonte"}

# 1. Municípios de MG com as duas divisões regionais (API de Localidades do IBGE)
js = get_json("https://servicodados.ibge.gov.br/api/v1/localidades/estados/31/municipios",
              BRUTOS / "ibge_localidades" / "mg_municipios.json")
lin = []
for m in js:
    ri = m["regiao-imediata"]
    meso = m["microrregiao"]["mesorregiao"]
    lin.append({"cod_ibge": m["id"], "nome": m["nome"],
                "cod_intermediaria": ri["regiao-intermediaria"]["id"], "intermediaria": ri["regiao-intermediaria"]["nome"],
                "cod_imediata": ri["id"], "imediata": ri["nome"],
                "cod_mesorregiao": meso["id"], "mesorregiao": meso["nome"]})
mg = pd.DataFrame(lin).sort_values("cod_ibge").reset_index(drop=True)
assert len(mg) == 853 and mg.cod_ibge.is_unique, len(mg)

# 2. Marca dos 250 municípios (coluna no_recorte)
rmbh = set(pd.read_csv(APOIO / "rmbh_municipios.csv", usecols=["cod_ibge"]).cod_ibge)
assert len(rmbh) == 34
mg["rmbh"] = mg.cod_ibge.isin(rmbh)
mg["no_recorte"] = mg.cod_intermediaria.isin(REGIOES) | mg.rmbh
mg["grupo"] = np.where(mg.cod_intermediaria.isin(REGIOES), mg.cod_intermediaria.map(REGIOES),
                       np.where(mg.rmbh, "RMBH (região de Divinópolis)", "fora do recorte"))
rec = mg[mg.no_recorte]
fora_ri = rec[~rec.cod_intermediaria.isin(REGIOES)]
assert len(rec) == 250, len(rec)
assert sorted(fora_ri.nome) == ["Itaguara", "Itatiaiuçu", "Rio Manso"], list(fora_ri.nome)
TRATADOS.mkdir(parents=True, exist_ok=True)
mg.to_csv(TRATADOS / "municipios_mg.csv", index=False, encoding="utf-8-sig")

# 3. Contornos (malha municipal do IBGE)
geo = gpd.read_file(BRUTOS / "ibge_malhas" / "mg_municipios.geojson").rename(columns={"codarea": "cod_ibge"})
geo["cod_ibge"] = geo.cod_ibge.astype(int)
geo = geo.merge(mg, on="cod_ibge", how="left", validate="1:1")
assert geo.nome.notna().all() and len(geo) == 853
geo.to_file(TRATADOS / "municipios_mg.gpkg", driver="GPKG")

print(rec.groupby("grupo").size().to_string())
print("total no recorte:", len(rec), "| fora:", int((~mg.no_recorte).sum()))
