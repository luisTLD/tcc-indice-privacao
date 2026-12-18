"""Uso e cobertura do solo anual de 2000 a 2025 por município de MG: estatística oficial do MapBiomas, Coleção 11.
Leva cerca de 40 s.

Fonte: MapBiomas, estatísticas de cobertura por bioma, estado e município, Coleção 11 (área em hectares por classe e ano)
https://brasil.mapbiomas.org/en/estatisticas/  ->  MAPBIOMAS_BRAZIL-COL.11-BIOME_STATE_MUNICIPALITY.zip (aba COVERAGE_11,
colunas y1985..y2025). Fica em dados/brutos/bases_prontas/ (src/comum/baixa_brutos.py baixa, se faltar).
O MapBiomas classifica imagens Landsat (30 m) e suaviza a série no tempo: mesmo método em todos os anos.

Método:
- um município que cruza dois biomas aparece em duas linhas por classe: as áreas são somadas;
- as classes da legenda são juntadas em 10 grupos (colunas mb_pct_*); % = área do grupo / área total do município na
  estatística (soma de todas as classes);
- mb_urbano_km2 = área da classe 24 (área urbanizada) em km^2.

Checagens (impressas na execução):
- soma dos grupos = 100% (classes sem grupo listadas);
- área total da estatística x área do contorno do IBGE (gpkg em Albers de área igual);
- 2022 nos 34 municípios da Região Metropolitana de Belo Horizonte (RMBH) x a contagem de pixels no Earth Engine, que é
  outro caminho para o mesmo número (dados/apoio/rmbh_municipios.csv);
- quedas da área urbana de um ano para o outro (a área urbana não deveria encolher);
- área construída do GHSL (JRC, Comissão Europeia; 2000, 2010 e 2020) no Earth Engine: independente do MapBiomas;
- BH com urbano alto.

Saída: dados/tratados/por_fonte/mapbiomas.csv (cod_ibge x ano, 2000 a 2025) e mapbiomas_dicionario.csv.
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import openpyxl
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import APOIO, BRUTOS, RAIZ, TRATADOS       # noqa: E402
from fontes import ANOS, municipios_mg, salvar         # noqa: E402

ZIP = BRUTOS / "bases_prontas" / "MAPBIOMAS_BRAZIL-COL.11-BIOME_STATE_MUNICIPALITY.zip"
# Grupos de classes do MapBiomas (códigos da legenda da Coleção 11)
GRUPOS = {"urbano": [24], "mineracao": [30], "floresta": [3, 4, 5, 6, 49], "campo_natural": [11, 12, 13, 29, 32, 50],
          "pastagem": [15], "agricultura": [18, 19, 20, 35, 36, 39, 40, 41, 46, 47, 48, 62], "silvicultura": [9],
          "mosaico_usos": [21], "agua": [26, 31, 33], "outra_area_nao_veg": [22, 23, 25, 75]}
NOME_G = {"urbano": "área urbanizada", "mineracao": "mineração", "floresta": "floresta (formação florestal, savânica, "
          "mangue, alagável, restinga arborizada)", "campo_natural": "formação natural não florestal (campo, área úmida, "
          "afloramento rochoso, apicum, restinga herbácea)", "pastagem": "pastagem", "agricultura": "agricultura (lavouras "
          "temporárias e perenes)", "silvicultura": "silvicultura (eucalipto, pinus)", "mosaico_usos": "mosaico de usos",
          "agua": "água (rio, lago, aquicultura)", "outra_area_nao_veg": "outra área não vegetada (praia, outras)"}
BH = 3106200
QUEDA = 0.05  # queda anual da área urbana acima de 5% é marcada

mg = municipios_mg().set_index("cod_ibge")
cols = [f"y{a}" for a in ANOS]

# 1. Leitura da estatística (só MG; soma os biomas)
with zipfile.ZipFile(ZIP) as zf, zf.open(zf.namelist()[0]) as f:
    ws = openpyxl.load_workbook(io.BytesIO(f.read()), read_only=True)["COVERAGE_11"]
    it = ws.iter_rows(values_only=True)
    cab = next(it)
    ig, ic, ib = cab.index("geocode"), cab.index("class"), cab.index("biome")
    iy = [cab.index(c) for c in cols]
    lin = [(int(r[ig]), r[ib], int(r[ic]), *[r[i] or 0.0 for i in iy]) for r in it
           if r[ig] is not None and str(r[ig]).startswith("31")]
bruto = pd.DataFrame(lin, columns=["cod_ibge", "bioma", "classe", *ANOS])
biomas = bruto.groupby("cod_ibge").bioma.nunique()
print(f"Linhas de MG: {len(bruto)}; municípios: {bruto.cod_ibge.nunique()}; em 2 biomas ou mais: {int((biomas > 1).sum())} "
      f"({bruto.bioma.value_counts().to_dict()})")
assert set(bruto.cod_ibge) == set(mg.index), "MapBiomas: municípios não batem com os 853 de MG"
ha = (bruto.drop(columns="bioma").groupby(["cod_ibge", "classe"]).sum()
      .melt(ignore_index=False, var_name="ano", value_name="ha").reset_index()
      .pivot_table(index=["cod_ibge", "ano"], columns="classe", values="ha", fill_value=0.0))

# 2. Variáveis
tot = ha.sum(axis=1)
com_grupo = {c for cl in GRUPOS.values() for c in cl}
sem_grupo = sorted(set(ha.columns) - com_grupo)
mb = pd.DataFrame({f"mb_pct_{g}": ha.reindex(columns=cl, fill_value=0).sum(axis=1) / tot * 100 for g, cl in GRUPOS.items()})
mb["mb_urbano_km2"] = ha[24] / 100
mb = mb.reset_index()

# 3. Checagens
soma = mb.filter(like="mb_pct_").sum(axis=1)
pct_sem = (ha.reindex(columns=sem_grupo, fill_value=0).sum(axis=1) / tot * 100)
print(f"\nSoma dos grupos: mín {soma.min():.4f}%, máx {soma.max():.4f}%; classes sem grupo: {sem_grupo} "
      f"(área máx {pct_sem.max():.4f}%, {int((pct_sem > 0).sum())} linhas com área > 0, em "
      f"{sorted(mg.nome[pct_sem[pct_sem > 0].index.get_level_values('cod_ibge').unique()])})")

# área total x contorno do IBGE (Albers de área igual)
geo = gpd.read_file(TRATADOS / "municipios_mg.gpkg")
a_ibge = (geo.to_crs("ESRI:102033").set_index("cod_ibge").area / 1e6)
a_mb = tot.groupby(level="cod_ibge").agg(["min", "max"]) / 100
var_area = (a_mb["max"] / a_mb["min"] - 1) * 100
dif = (a_mb["max"] / a_ibge - 1) * 100
print(f"Área MapBiomas x IBGE: diferença mediana {dif.abs().median():.2f}%, p95 {dif.abs().quantile(.95):.2f}%, "
      f"máx {dif.abs().max():.2f}% ({mg.nome[dif.abs().idxmax()]}, {a_ibge[dif.abs().idxmax()]:.1f} km²); "
      f"municípios com > 1%: {int((dif.abs() > 1).sum())}; área muda entre anos até {var_area.max():.4f}%")

# 2022 x contagem de pixels no Earth Engine com os contornos do IBGE (34 da RMBH)
rmbh = pd.read_csv(APOIO / "rmbh_municipios.csv").set_index("cod_ibge")
m22 = mb[mb.ano == 2022].set_index("cod_ibge").loc[rmbh.index]
comp_rmbh = []
for g in GRUPOS:
    a, b = m22[f"mb_pct_{g}"], rmbh[f"mb_pct_{g}"]
    d = (a - b).abs()
    comp_rmbh.append({"grupo": g, "corr": a.corr(b) if b.std() > 0 else np.nan, "dif_media_pp": d.mean(),
                      "dif_max_pp": d.max(), "onde": rmbh.nome[d.idxmax()]})
comp_rmbh = pd.DataFrame(comp_rmbh)
print("\n2022 x contagem de pixels (34 da RMBH):"); print(comp_rmbh.round(3).to_string(index=False))

# quedas da área urbana
u = mb.pivot(index="cod_ibge", columns="ano", values="mb_urbano_km2")
rz = u / u.shift(axis=1)
quedas = (rz < 1 - QUEDA) & (u.shift(axis=1) >= 0.5)  # só onde havia pelo menos 0,5 km^2 urbanos
qmun = quedas.any(axis=1)
print(f"\nÁrea urbana: municípios com alguma queda anual > {QUEDA:.0%} (base >= 0,5 km²): {int(qmun.sum())}; "
      f"casos: {int(quedas.values.sum())}; por ano: {quedas.sum()[quedas.sum() > 0].to_dict()}")
pior = (rz.where(u.shift(axis=1) >= 0.5)).stack().nsmallest(5)
print("   piores:", [(mg.nome[c], a, round(v, 3), round(u.loc[c, a - 1], 2)) for (c, a), v in pior.items()])
liq = (u[2025] / u[2000])
print(f"   urbano 2025 / 2000 (mediana dos municípios): {liq.median():.2f}; municípios com 2025 < 2000: {int((liq < 1).sum())}; "
      f"total MG 2000 {u[2000].sum():.0f} km², 2010 {u[2010].sum():.0f}, 2022 {u[2022].sum():.0f}, 2025 {u[2025].sum():.0f}")

# total de MG por grupo e ano: saltos simultâneos (troca de método ou efeito de borda da suavização no último ano)
a_mun = mb.cod_ibge.map(a_ibge)
est = mb.filter(like="mb_pct_").mul(a_mun, axis=0).groupby(mb.ano).sum().div(a_mun.groupby(mb.ano).sum(), axis=0)
var_est = est.diff().abs()
print("\n% de MG por grupo (anos selecionados):"); print(est.loc[[2000, 2010, 2022, 2023, 2024, 2025]].round(2).to_string())
print("maior variação anual do % de MG (p.p.) e o ano:",
      {g.replace("mb_pct_", ""): (round(var_est[g].max(), 2), int(var_est[g].idxmax())) for g in est})

# GHSL área construída (JRC P2023A, 100 m): independente do MapBiomas. Cache em dados/brutos/ghsl_built_s/
gh_p = BRUTOS / "ghsl_built_s" / "ghsl_built_s_mg.csv"
if not gh_p.exists():
    import ee
    ee.Initialize(project=(RAIZ / "ee_project.txt").read_text().strip())
    g = geo[["cod_ibge", "geometry"]].to_crs("EPSG:4326")
    g["geometry"] = g.simplify(0.0005)
    img = ee.Image.cat([ee.Image(f"JRC/GHSL/P2023A/GHS_BUILT_S/{a}").select("built_surface").rename(f"ghsl_{a}")
                        for a in (2000, 2010, 2020)]).divide(1e6)  # m^2 para km^2
    feats = []
    for i in range(0, len(g), 100):  # em lotes: o Earth Engine limita o tamanho do pedido a 10 MB
        fc = ee.FeatureCollection(json.loads(g.iloc[i:i + 100].to_json()))
        feats += img.reduceRegions(collection=fc, reducer=ee.Reducer.sum(), scale=100, tileScale=4).getInfo()["features"]
    gh_p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([f["properties"] for f in feats]).to_csv(gh_p, index=False)
gh = pd.read_csv(gh_p).set_index("cod_ibge").reindex(u.index)
sp = lambda a, b: a.rank().corr(b.rank())
comp_gh = {a: {"spearman": sp(u[a], gh[f"ghsl_{a}"]), "pearson_log": np.log1p(u[a]).corr(np.log1p(gh[f"ghsl_{a}"])),
               "razao_mediana_mb_ghsl": (u[a] / gh[f"ghsl_{a}"]).median()} for a in (2000, 2010, 2020)}
for a0, a1 in ((2000, 2020), (2000, 2010), (2010, 2020)):
    big = (u[a0] >= 1) & (gh[f"ghsl_{a0}"] >= 0.5)
    comp_gh[f"variacao {a0}->{a1}"] = {"spearman": sp(np.log(u[a1] / u[a0])[big], np.log(gh[f"ghsl_{a1}"] / gh[f"ghsl_{a0}"])[big]),
                                       "pearson_log": np.nan, "razao_mediana_mb_ghsl": np.nan}
comp_gh = pd.DataFrame(comp_gh).T
print("\nMapBiomas urbano km² x GHSL área construída km²:"); print(comp_gh.round(3).to_string())

bh = mb[mb.cod_ibge == BH].set_index("ano")
print(f"\nBH: urbano {bh.loc[2000, 'mb_pct_urbano']:.1f}% (2000), {bh.loc[2022, 'mb_pct_urbano']:.1f}% (2022); "
      f"{bh.loc[2022, 'mb_urbano_km2']:.1f} km² em 2022; posto em % urbano 2022: "
      f"{int(mb[mb.ano == 2022].mb_pct_urbano.rank(ascending=False)[mb[mb.ano == 2022].cod_ibge == BH].iloc[0])} de 853")
top = mb[mb.ano == 2022].nlargest(5, "mb_pct_urbano")
print("   maiores % urbano 2022:", [(mg.nome[c], round(v, 1)) for c, v in zip(top.cod_ibge, top.mb_pct_urbano)])
print("   mediana do % urbano em MG: 2000", round(mb[mb.ano == 2000].mb_pct_urbano.median(), 2), "| 2022",
      round(mb[mb.ano == 2022].mb_pct_urbano.median(), 2))

# 4. Saída
fonte = "MapBiomas Coleção 11, estatística por município (MAPBIOMAS_BRAZIL-COL.11-BIOME_STATE_MUNICIPALITY, COVERAGE_11)"
dic = [{"variavel": f"mb_pct_{g}", "descricao": f"% da área do município em {NOME_G[g]} (classes {cl})", "unidade": "%",
        "fonte": fonte, "anos": "2000–2025"} for g, cl in GRUPOS.items()]
dic.append({"variavel": "mb_urbano_km2", "descricao": "Área urbanizada (classe 24)", "unidade": "km²", "fonte": fonte,
            "anos": "2000–2025"})
salvar(mb, "mapbiomas", dic, completo=True)
