"""Luz noturna anual de 2000 a 2025 por município de MG: série harmonizada NPP-VIIRS-like de Chen et al., versão 2.
Leva cerca de 7 min com os recortes de Minas já em dados/brutos/.

Fonte: Chen, Z. et al. (2021, ESSD 13:889), "An extended time series (2000-2018) of global NPP-VIIRS-like nighttime light
data", atualizada até 2025. Harvard Dataverse doi:10.7910/DVN/YGIVCD (versão 10.1, licença CC0).
Um GeoTIFF global por ano (float32, cerca de 500 m, WGS84, nW/cm^2/sr, escala do VIIRS).
Os anos até 2012 são simulados a partir do DMSP-OLS; de 2013 em diante vêm do VIIRS.

Lê os recortes de Minas, dados/brutos/luz_noturna_chen_v2/chen_v2_{ano}_mg.tif, que src/comum/baixa_brutos.py baixa e
recorta. A versão é fixa porque os autores revisam a série: dados/apoio/luz_noturna_arquivos.csv guarda, de cada ano,
o número do arquivo, o nome, o tamanho, o MD5, a versão do conjunto e a data em que foi baixado.

Método por município (contornos do IBGE em dados/tratados/municipios_mg.gpkg):
- registro: o georreferenciamento declarado erra até cerca de 2 pixels; cada ano é alinhado ao VIIRS anual do EOG 2022
  por correlação cruzada, em 3 faixas norte-sul, e a grade corrigida substitui a declarada;
- cada pixel entra com a fração da sua área que cai no município (grade 5 vezes mais fina, 25 pontos por pixel);
- a área de cada pixel vem da latitude, no elipsoide WGS84;
- o fundo (radiância <= LIMIAR) é zerado em todos os anos: só existe nos anos simulados do DMSP;
- luz_soma = soma de radiância * área dos pixels acesos (nW/cm^2/sr * km^2); luz_media = luz_soma / área;
- luz_frac_acesa = fração da área com radiância > LIMIAR;
- luz_sensib_1px = quanto a luz_soma muda (fração) se a grade andar 1 pixel: sinal de cautela, não é preditor.

Checagens (impressas na execução):
(a) total de MG por ano e razão ano a ano mediana entre municípios, para achar saltos (DMSP para VIIRS em 2012/2013);
(b) Banco Mundial, Black Marble (dados/brutos/bases_prontas/ntl_adm2_annual.csv, 2012 a 2024): correlação de postos;
(c) DMSP-OLS (NOAA V4, 2000 e 2010) e CCNL (DMSP corrigido, 2000 a 2013) no Earth Engine, por município;
(d) BH com o maior total; municípios pequenos e rurais com pouca luz;
(e) VIIRS anual do EOG (V2.1 2014 a 2021 e V2.2 2022 a 2024) no Earth Engine: é a matéria-prima de Chen de 2013 em
    diante, então mostra se os saltos vêm da origem ou do processamento de Chen;
(f) efeito do registro: mesma conta com a grade declarada e com a corrigida, contra CCNL, EOG e Black Marble.

Saída: dados/tratados/por_fonte/luz_noturna.csv (cod_ibge x ano, 2000 a 2025) e luz_noturna_dicionario.csv.
"""
import json
import sys
import unicodedata
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine
from pyproj import Geod
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import BRUTOS, RAIZ, TRATADOS              # noqa: E402
from fontes import ANOS, municipios_mg, salvar         # noqa: E402

DIR = BRUTOS / "luz_noturna_chen_v2"
DOI = "doi:10.7910/DVN/YGIVCD"
VERSAO = "10.1"       # versão do conjunto de dados no Harvard Dataverse
FINO = 5              # subdivisões por lado do pixel para a fração de área
LIMIAR = 1.0          # nW/cm^2/sr: pixel aceso. De 2013 em diante não há valor entre 0 e 1 (fundo zerado na
                      # origem), então 1 é o menor corte que vale igual antes e depois da junção
BH = 3106200

geo = gpd.read_file(TRATADOS / "municipios_mg.gpkg").to_crs("EPSG:4326").sort_values("cod_ibge")
geo = geo.reset_index(drop=True)
mg = municipios_mg().set_index("cod_ibge")


# ---------------------------------------------------------------- 1. leitura dos recortes
def ler(ano):
    with rasterio.open(DIR / f"chen_v2_{ano}_mg.tif") as r:
        v = r.read(1).astype("float64")
        return np.where(v < -1e30, np.nan, v), r.transform


# ---------------------------------------------------------------- 2. registro (alinhamento) dos anos
# O georreferenciamento declarado nos arquivos erra no nível de 1 pixel (cerca de 0,5 km):
# - a origem da grade muda entre 2000-2021, 2022 e 2023-2025, e em 2023-2025 ela está errada em cerca de 0,5 pixel;
# - em vários anos (2001, 2004 a 2008, 2010, 2011, 2013 a 2021) a faixa de MG entre as linhas 338 e 1122 do recorte
#   (latitude de cerca de 15,6 graus S a 19,2 graus S) está deslocada 1 pixel norte-sul em relação ao resto;
#   em 2002, 2003 e 2009 o degrau fica só na linha 338;
# - os anos simulados do DMSP têm ainda deslocamento próprio de até cerca de 2 pixels.
# Correção: cada ano é alinhado ao VIIRS anual do EOG de 2022 (V2.2, reamostrado na grade do recorte) por correlação
# cruzada com precisão de 0,01 pixel, em 3 faixas de linhas separadas nessas emendas (norte, meio, sul). Cada faixa
# ganha a sua grade corrigida (só translação), usada no cálculo dos pesos. A referência tem incerteza de cerca de 0,3
# pixel (as versões V2.1 e V2.2 do EOG diferem nisso).
FAIXAS = (0, 338, 1122, None)   # linhas do recorte; emendas achadas por correlação linha a linha (2013 a 2021)


def _prep(x):
    x = np.log1p(np.nan_to_num(np.clip(x, 0, None)))
    x -= x.mean()
    return x * np.outer(np.hanning(x.shape[0]), np.hanning(x.shape[1]))  # janela: tira o efeito da borda


def _dft(X, sl, sc):
    """Correlação cruzada nos deslocamentos sl x sc (pixels), por DFT com matriz (Guizar-Sicairos et al. 2008)."""
    N, M = X.shape
    kl, kc = np.fft.fftfreq(N) * N, np.fft.fftfreq(M) * M
    return np.real(np.exp(2j * np.pi * np.outer(sl, kl) / N) @ X @ np.exp(2j * np.pi * np.outer(kc, sc) / M))


def desloc(ref, img):
    """(dl, dc) em pixels tal que img[p] ~ ref[p + d]: busca em 0,1 px e refina em 0,01 px."""
    X = np.fft.fft2(_prep(ref)) * np.conj(np.fft.fft2(_prep(img)))
    g = np.arange(-4, 4.001, 0.1)
    i, j = np.unravel_index(_dft(X, g, g).argmax(), (len(g), len(g)))
    gl, gc = np.arange(g[i] - 0.1, g[i] + 0.1001, 0.01), np.arange(g[j] - 0.1, g[j] + 0.1001, 0.01)
    i, j = np.unravel_index(_dft(X, gl, gc).argmax(), (len(gl), len(gc)))
    return gl[i], gc[j]


v0, G = ler(ANOS[0])                                         # grade de referência: a declarada de 2000 a 2021
H, W = v0.shape
eog_tif = DIR / "referencias" / "eog_viirs_2022_grade_recorte.tif"
if not eog_tif.exists():  # VIIRS anual do EOG 2022 (V2.2) reamostrado (bilinear) na grade G, pelo Earth Engine
    import ee
    import requests
    ee.Initialize(project=(RAIZ / "ee_project.txt").read_text().strip())
    im = (ee.ImageCollection("NOAA/VIIRS/DNB/ANNUAL_V22").filterDate("2022-01-01", "2023-01-01").first()
          .select("average_masked").unmask(0).resample("bilinear"))
    url = im.getDownloadURL({"crs": "EPSG:4326", "crs_transform": list(G)[:6], "format": "GEO_TIFF",
                             "dimensions": f"{W}x{H}"})
    eog_tif.parent.mkdir(exist_ok=True)
    eog_tif.write_bytes(requests.get(url, timeout=600).content)
with rasterio.open(eog_tif) as r:
    ref_eog = r.read(1).astype("float64")
    assert r.shape == (H, W) and r.transform.almost_equals(G)

faixas = [(a, b or H) for a, b in zip(FAIXAS[:-1], FAIXAS[1:])]
grade_decl, grade_corr, reg = {}, {}, []
for ano in ANOS:
    v, T = ler(ano)
    assert v.shape == (H, W), f"{ano}: recorte de tamanho diferente"
    grade_decl[ano] = tuple((r0, r1, T) for r0, r1 in faixas)
    bandas = []
    for k, (r0, r1) in enumerate(faixas):
        dl, dc = desloc(ref_eog[r0:r1], v[r0:r1])
        Tb = G * Affine.translation(dc, dl)                 # pixel p do ano fica onde está o pixel p + d da referência
        bandas.append((r0, r1, Tb))
        reg.append({"ano": ano, "faixa": ("norte", "meio", "sul")[k], "linhas_px": (T.f - Tb.f) / T.e,
                    "colunas_px": (T.c - Tb.c) / T.a})
    grade_corr[ano] = tuple(bandas)
reg = pd.DataFrame(reg).pivot(index="ano", columns="faixa", values=["linhas_px", "colunas_px"])
print("Registro contra o VIIRS do EOG 2022: erro do georreferenciamento declarado, em pixels (~0,5 km), por faixa:")
print(reg.round(2).to_string())

# ---------------------------------------------------------------- 3. pesos e variáveis por município e ano
area_ibge = geo.to_crs("ESRI:102033").area.to_numpy() / 1e6
GEOD = Geod(ellps="WGS84")


def pesos(grade):
    """Matriz esparsa município x pixel com os km^2 de cada pixel dentro de cada município; uma grade por faixa."""
    partes = []
    for r0, r1, T in grade:
        Tf = T * Affine.translation(0, r0) * Affine.scale(1 / FINO)
        idx = rasterize(((g, i + 1) for i, g in enumerate(geo.geometry)), out_shape=((r1 - r0) * FINO, W * FINO),
                        transform=Tf, fill=0, dtype="int16", all_touched=False)
        lin_f, col_f = np.nonzero(idx)
        pix = (r0 + lin_f // FINO) * W + (col_f // FINO)    # pixel grosso de cada ponto fino
        mun = idx[lin_f, col_f].astype(np.int64) - 1
        lat = T.f + T.e * np.arange(r0, r1 + 1)             # bordas das linhas da faixa
        a_lin = np.array([abs(GEOD.polygon_area_perimeter([T.c, T.c + T.a, T.c + T.a, T.c], [la, la, lb, lb])[0])
                          for la, lb in zip(lat[:-1], lat[1:])]) / 1e6  # km^2 de um pixel em cada linha, no elipsoide
        partes.append((mun, pix, a_lin[lin_f // FINO] / FINO**2))
    mun, pix, km2 = (np.concatenate(x) for x in zip(*partes))
    A = sparse.coo_matrix((km2, (mun, pix)), shape=(len(geo), H * W)).tocsr()
    assert (np.diff(A.indptr) > 0).all(), "município sem pixel"
    return A, np.asarray(A.sum(axis=1)).ravel(), np.asarray(A.sum(axis=0)).ravel() > 0


def variaveis(grades, sensib=False):
    """Variáveis por município e ano para as grades dadas (uma por ano). Pesos guardados por grade distinta."""
    linhas = []
    for ano in ANOS:
        v, _ = ler(ano)
        chave = tuple((r0, round(T.c, 7), round(T.f, 7)) for r0, _, T in grades[ano])
        if chave not in _pesos:
            _pesos[chave] = pesos(grades[ano])
        A, area, usado = _pesos[chave]
        assert np.nanmin(v) >= 0 and not np.isnan(v.ravel()[usado]).any(), f"{ano}: valores inválidos"
        acesa = np.nan_to_num(v) > LIMIAR
        luz = np.where(acesa, v, 0.0)                       # fundo (<= LIMIAR) zerado em todos os anos
        soma = A @ luz.ravel()
        d = {"cod_ibge": geo.cod_ibge.to_numpy(), "ano": ano, "luz_soma": soma, "luz_media": soma / area,
             "luz_frac_acesa": (A @ acesa.ravel().astype(float)) / area}
        if sensib:  # quanto a soma muda se a grade andar 1 pixel em cada direção
            dif = np.max([np.abs(A @ np.roll(luz, k, axis=e).ravel() - soma) for k in (-1, 1) for e in (0, 1)], axis=0)
            d["luz_sensib_1px"] = np.where(soma > 0, dif / np.where(soma > 0, soma, 1), (dif > 0) * 1.0)
        linhas.append(pd.DataFrame(d))
        tudo = A @ np.nan_to_num(v).ravel()
        dist[ano] = {"pixels_zero": (v.ravel()[usado] == 0).mean(),
                     "pixels_0_a_limiar": ((v.ravel()[usado] > 0) & (v.ravel()[usado] <= LIMIAR)).mean(),
                     "parte_mediana_da_soma_no_fundo": np.median(np.where(tudo > 0, 1 - soma / np.where(tudo > 0, tudo, 1), 0))}
    return pd.concat(linhas, ignore_index=True)


_pesos, dist = {}, {}
luz_decl = variaveis(grade_decl)  # mesma conta com a grade declarada nos arquivos, só para medir o efeito do registro
luz = variaveis(grade_corr, sensib=True)
print(f"grades distintas: {len(_pesos)}")
# fundo entre 0 e LIMIAR: existe só nos anos simulados; quanto ele pesaria na soma se não fosse zerado
print("\nPixels de MG por faixa de radiância e parte mediana da soma que viria do fundo (zerado):")
print(pd.DataFrame(dist).T.round(3).to_string())

# ---------------------------------------------------------------- 4. checagens
sp = lambda a, b: a.rank().corr(b.rank())  # correlação de postos (Spearman)
wide = {c: luz.pivot(index="cod_ibge", columns="ano", values=c) for c in ("luz_soma", "luz_media", "luz_frac_acesa")}

# (a) saltos: total de MG e razão ano/ano mediana entre municípios (só os que têm luz no ano anterior)
s = wide["luz_soma"]
tot = s.sum()
rz = pd.DataFrame({a: (s[a] / s[a - 1]).where(s[a - 1] > 1) for a in ANOS[1:]})
saltos = pd.DataFrame({"total_MG": tot, "razao_total": tot / tot.shift(), "razao_mediana_mun": rz.median(),
                       "frac_mun_subiu": (rz > 1).mean(), "frac_acesa_MG": (wide["luz_frac_acesa"].mul(area_ibge, axis=0).sum()
                                                                            / area_ibge.sum())})
med = saltos.razao_mediana_mun
saltos["spearman_ano_anterior"] = {a: sp(s[a], s[a - 1]) for a in ANOS[1:]}  # reembaralha a ordem dos municípios?
# suspeito: salto simultâneo > 10 p.p. fora do normal da série, ou ordem dos municípios muito mexida (postos < 0,93)
saltos["suspeito"] = ((med - med.median()).abs() > 0.10) | (saltos.spearman_ano_anterior < 0.93)
print("\n(a) Saltos ano a ano:"); print(saltos.round(3).to_string())

# (b) Banco Mundial (Black Marble), por nome do município
norm = lambda x: (unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode().lower()
                  .replace("-", " ").replace("'", "").replace(" d ", " d").strip())
wbp = BRUTOS / "bases_prontas" / "ntl_adm2_annual.csv"
wb = pd.concat(c[(c.ISO_A3 == "BRA") & (c.NAM_1 == "Minas Gerais")]
               for c in pd.read_csv(wbp, usecols=["ISO_A3", "NAM_1", "NAM_2", "year", "ntl_sum", "ntl_mean"],
                                    chunksize=200_000))
# grafias diferentes no Banco Mundial (conferidas uma a uma)
GRAFIA_WB = {"barao do monte alto": "barao de monte alto", "brazopolis": "brasopolis", "gouveia": "gouvea",
             "itabirinha": "itabirinha de mantena", "piumhi": "piui", "queluzito": "queluzita",
             "sao tome das letras": "sao thome das letras"}
wb["chave"] = wb.NAM_2.map(norm)
chave = mg.nome.map(norm).replace(GRAFIA_WB)
casa = chave[chave.isin(set(wb.chave))]
print(f"\n(b) Banco Mundial: {len(casa)} de 853 municípios casados pelo nome; sem par: "
      f"{sorted(mg.nome[~chave.isin(set(wb.chave))])}")
wbs = wb.pivot_table(index="chave", columns="year", values="ntl_sum").reindex(casa.values)
wbs.index = casa.index
wbm = wb.pivot_table(index="chave", columns="year", values="ntl_mean").reindex(casa.values)
wbm.index = casa.index
comp_wb = pd.DataFrame({"spearman_soma": {a: sp(s.loc[casa.index, a], wbs[a]) for a in wbs.columns if a in ANOS},
                        "spearman_media": {a: sp(wide["luz_media"].loc[casa.index, a], wbm[a]) for a in wbm.columns if a in ANOS},
                        "pearson_log_soma": {a: np.log1p(s.loc[casa.index, a]).corr(np.log1p(wbs[a])) for a in wbs.columns if a in ANOS}})
print(comp_wb.round(3).to_string())
var_wb = {}
for a0, a1 in ((2013, 2022), (2013, 2018), (2018, 2022), (2012, 2013), (2022, 2024)):
    ch, cw = np.log(s.loc[casa.index, a1] / s.loc[casa.index, a0]), np.log(wbs[a1] / wbs[a0])
    ok = np.isfinite(ch) & np.isfinite(cw)
    var_wb[f"{a0}->{a1}"] = {"spearman": sp(ch[ok], cw[ok]), "n": int(ok.sum()), "mediana_chen": float(np.exp(ch[ok].median())),
                             "mediana_bm": float(np.exp(cw[ok].median()))}
    # só municípios com luz visível nos dois (soma no BM > 50) para tirar o ruído dos quase escuros
    ok2 = ok & (wbs[a0] > 50) & (wbs[a1] > 50)
    var_wb[f"{a0}->{a1}"]["spearman_luz>50"] = sp(ch[ok2], cw[ok2])
var_wb = pd.DataFrame(var_wb).T
print("Variação (razão) Chen x Black Marble:"); print(var_wb.round(3).to_string())
sc = s.loc[casa.index]
anual = pd.DataFrame({"mediana_chen": {a: (sc[a] / sc[a - 1]).where(sc[a - 1] > 1).median() for a in range(2013, 2025)},
                      "mediana_bm": {a: (wbs[a] / wbs[a - 1]).where(wbs[a - 1] > 1).median() for a in range(2013, 2025)},
                      "spearman_variacao": {a: sp(np.log(sc[a] / sc[a - 1]), np.log(wbs[a] / wbs[a - 1])) for a in range(2013, 2025)}})
print("Variação de um ano para o outro, Chen x Black Marble:"); print(anual.round(3).to_string())

# (c) DMSP-OLS e CCNL no Earth Engine (cache em dados/brutos/luz_noturna_chen_v2/referencias/)
REF = DIR / "referencias"
ref_p = REF / "dmsp_ccnl_mg.csv"
if not ref_p.exists():
    import ee
    ee.Initialize(project=(RAIZ / "ee_project.txt").read_text().strip())
    g = geo[["cod_ibge", "geometry"]].copy()
    g["geometry"] = g.simplify(0.001)  # ~100 m: basta para pixels de ~1 km
    imgs = {"dmsp_2000": ee.Image("NOAA/DMSP-OLS/NIGHTTIME_LIGHTS/F152000").select("stable_lights"),
            "dmsp_2010": ee.Image("NOAA/DMSP-OLS/NIGHTTIME_LIGHTS/F182010").select("stable_lights")}
    for a in range(2000, 2014):
        imgs[f"ccnl_{a}"] = ee.Image(f"BNU/FGS/CCNL/v1/DMSP{a}v1").select("b1")
    img = ee.Image.cat([i.rename(k) for k, i in imgs.items()])
    feats = []
    for i in range(0, len(g), 150):  # em lotes: o Earth Engine limita o tamanho do pedido a 10 MB
        fc = ee.FeatureCollection(json.loads(g.iloc[i:i + 150].to_json()))
        feats += img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=927.67, tileScale=4).getInfo()["features"]
    REF.mkdir(exist_ok=True)
    pd.DataFrame([f["properties"] for f in feats]).to_csv(ref_p, index=False)
ref = pd.read_csv(ref_p).set_index("cod_ibge").reindex(geo.cod_ibge)
m_ = wide["luz_media"]
comp_dmsp = {}
for k in ["dmsp_2000", "dmsp_2010"] + [f"ccnl_{a}" for a in range(2000, 2014)]:
    a = int(k[-4:])
    comp_dmsp[k] = {"spearman_media": sp(m_[a], ref[k]), "pearson_log": np.log1p(m_[a]).corr(np.log1p(ref[k]))}
for a0, a1 in ((2000, 2010), (2000, 2005), (2005, 2010), (2010, 2013)):
    ch, cc = np.log((m_[a1] + 0.01) / (m_[a0] + 0.01)), np.log((ref[f"ccnl_{a1}"] + 0.1) / (ref[f"ccnl_{a0}"] + 0.1))
    comp_dmsp[f"variacao_ccnl_{a0}->{a1}"] = {"spearman_media": sp(ch, cc), "pearson_log": np.nan}
comp_dmsp = pd.DataFrame(comp_dmsp).T
print("\n(c) Chen x DMSP/CCNL (luz média por município):"); print(comp_dmsp.round(3).to_string())

# (e) VIIRS anual do EOG (matéria-prima de Chen depois de 2013)
eog_p = REF / "eog_viirs_mg.csv"
ANOS_EOG = {2014: "V21", 2016: "V21", 2017: "V21", 2021: "V21", 2022: "V22", 2024: "V22"}
if not eog_p.exists():
    import ee
    ee.Initialize(project=(RAIZ / "ee_project.txt").read_text().strip())
    g = geo[["cod_ibge", "geometry"]].copy()
    g["geometry"] = g.simplify(0.001)
    bandas = []
    for a, v in ANOS_EOG.items():
        im = (ee.ImageCollection(f"NOAA/VIIRS/DNB/ANNUAL_{v}").filterDate(f"{a}-01-01", f"{a + 1}-01-01").first()
              .select("average_masked").unmask(0))
        bandas += [im.rename(f"media_{a}"), im.gt(LIMIAR).rename(f"acesa_{a}")]
    img = ee.Image.cat(bandas)
    feats = []
    for i in range(0, len(g), 150):
        fc = ee.FeatureCollection(json.loads(g.iloc[i:i + 150].to_json()))
        feats += img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=463.83, tileScale=4).getInfo()["features"]
    pd.DataFrame([f["properties"] for f in feats]).to_csv(eog_p, index=False)
eog = pd.read_csv(eog_p).set_index("cod_ibge").reindex(geo.cod_ibge)
fa = wide["luz_frac_acesa"]
comp_eog = {a: {"spearman_media": sp(m_[a], eog[f"media_{a}"]), "spearman_frac": sp(fa[a], eog[f"acesa_{a}"]),
                "frac_MG_chen": fa[a].mean(), "frac_MG_eog": eog[f"acesa_{a}"].mean(),
                "razao_media_chen_eog": (m_[a] / eog[f"media_{a}"]).median()} for a in ANOS_EOG}
for a0, a1 in ((2014, 2021), (2016, 2017), (2022, 2024)):
    comp_eog[f"variacao {a0}->{a1}"] = {"spearman_media": sp(np.log(m_[a1] / m_[a0]), np.log(eog[f"media_{a1}"] / eog[f"media_{a0}"])),
                                        "spearman_frac": sp(fa[a1] - fa[a0], eog[f"acesa_{a1}"] - eog[f"acesa_{a0}"])}
comp_eog = pd.DataFrame(comp_eog).T
print("\n(e) Chen x VIIRS anual do EOG:"); print(comp_eog.round(3).to_string())

# (f) efeito do registro: grade corrigida x grade declarada
def resumo(df):
    m = df.pivot(index="cod_ibge", columns="ano", values="luz_media")
    s_ = df.pivot(index="cod_ibge", columns="ano", values="luz_soma")
    r = {"ccnl_2000_2010": np.mean([sp(m[a], ref[f"ccnl_{a}"]) for a in range(2000, 2011)]),
         "ccnl_2011_2013": np.mean([sp(m[a], ref[f"ccnl_{a}"]) for a in range(2011, 2014)]),
         "dmsp_2000": sp(m[2000], ref.dmsp_2000), "dmsp_2010": sp(m[2010], ref.dmsp_2010),
         "var_ccnl_2000_2010": sp(np.log(m[2010] + 0.01) - np.log(m[2000] + 0.01),
                                  np.log(ref.ccnl_2010 + 0.1) - np.log(ref.ccnl_2000 + 0.1)),
         "postos_ano_anterior_2001_2012": np.mean([sp(s_[a], s_[a - 1]) for a in range(2001, 2013)]),
         "postos_2012_2013": sp(s_[2013], s_[2012]),
         "postos_ano_anterior_2014_2025": np.mean([sp(s_[a], s_[a - 1]) for a in range(2014, 2026)]),
         "postos_2022_2023": sp(s_[2023], s_[2022]),
         "eog_media": np.mean([sp(m[a], eog[f"media_{a}"]) for a in ANOS_EOG]),
         # dispersão (desvio absoluto mediano) do log(Chen / EOG) por município: menor = mais coerente
         "eog_dispersao_log": np.mean([(lambda r: (r - r.median()).abs().median())(
             np.log(m[a] / eog[f"media_{a}"]).replace([np.inf, -np.inf], np.nan).dropna()) for a in ANOS_EOG]),
         "bm_soma_2013_2024": np.mean([sp(s_.loc[casa.index, a], wbs[a]) for a in range(2013, 2025)]),
         # só os municípios sensíveis ao registro (luz_sensib_1px > 0,2 no ano), onde o efeito deve aparecer
         "eog_media_sensiveis": np.mean([sp(m[a][sb[a] > .2], eog[f"media_{a}"][sb[a] > .2]) for a in ANOS_EOG]),
         "eog_dispersao_log_sensiveis": np.mean([(lambda r: (r - r.median()).abs().median())(
             np.log(m[a] / eog[f"media_{a}"])[sb[a] > .2].replace([np.inf, -np.inf], np.nan).dropna()) for a in ANOS_EOG]),
         "ccnl_sensiveis_2000_2010": np.mean([sp(m[a][sb[a] > .2], ref[f"ccnl_{a}"][sb[a] > .2]) for a in range(2000, 2011)])}
    return pd.Series(r)


sb = luz.pivot(index="cod_ibge", columns="ano", values="luz_sensib_1px")
efeito = pd.DataFrame({"declarada": resumo(luz_decl), "corrigida": resumo(luz)})
print("\n(f) Efeito do registro (correlações de postos; médias quando há vários anos):"); print(efeito.round(3).to_string())
dd = (luz.set_index(["cod_ibge", "ano"]).luz_soma / luz_decl.set_index(["cod_ibge", "ano"]).luz_soma - 1).abs() * 100
dd = dd[luz_decl.set_index(["cod_ibge", "ano"]).luz_soma > 1].groupby(level="ano")
print("Diferença da luz_soma por município (corrigida x declarada, %):")
print(pd.DataFrame({"mediana": dd.median(), "p90": dd.quantile(.9), "max": dd.max(), "mun_>10%": dd.apply(lambda x: (x > 10).sum())})
      .loc[[2000, 2001, 2005, 2010, 2011, 2012, 2013, 2014, 2021, 2022, 2023, 2025]].round(1).to_string())
print(f"luz_sensib_1px > 0,2 (soma muda > 20% com a grade 1 pixel fora): 2000 {int((sb[2000] > .2).sum())}, "
      f"2010 {int((sb[2010] > .2).sum())}, 2022 {int((sb[2022] > .2).sum())} municípios; mediana da área dos marcados em "
      f"2010: {np.median(area_ibge[(sb[2010] > .2).to_numpy()]):.0f} km² (MG: {np.median(area_ibge):.0f} km²)")

# (d) plausibilidade
nome = geo.set_index("cod_ibge").nome
maior = s.idxmax()
print("\n(d) Município com maior luz_soma por ano:", maior.map(nome).value_counts().to_dict())
print("    Top 5 em 2022:", [nome[c] for c in s[2022].nlargest(5).index])
print("    Menor luz média em 2022:", [(nome[c], round(v, 3)) for c, v in wide["luz_media"][2022].nsmallest(5).items()])
print(f"    Municípios com luz_frac_acesa = 0: 2000 {int((wide['luz_frac_acesa'][2000] == 0).sum())}, "
      f"2010 {int((wide['luz_frac_acesa'][2010] == 0).sum())}, 2022 {int((wide['luz_frac_acesa'][2022] == 0).sum())}")

# ---------------------------------------------------------------- 5. saída
dic = [
    {"variavel": "luz_soma", "descricao": f"Soma da luz noturna no território (radiância x área), só pixels > {LIMIAR:g} "
     "nW/cm²/sr, ponderados pela fração dentro do município; grade corrigida por registro", "unidade": "nW/cm²/sr x km²", "fonte": f"Chen et al. NPP-VIIRS-like V2, {DOI} v{VERSAO}",
     "anos": "2000–2025"},
    {"variavel": "luz_media", "descricao": "Radiância média do território (luz_soma / área)", "unidade": "nW/cm²/sr",
     "fonte": f"Chen et al. NPP-VIIRS-like V2, {DOI} v{VERSAO}", "anos": "2000–2025"},
    {"variavel": "luz_frac_acesa", "descricao": f"Fração da área com radiância > {LIMIAR:g} nW/cm²/sr", "unidade": "0–1",
     "fonte": f"Chen et al. NPP-VIIRS-like V2, {DOI} v{VERSAO}", "anos": "2000–2025"},
    {"variavel": "luz_sensib_1px", "descricao": "Cautela, não usar como preditor: maior mudança relativa da luz_soma se "
     "a grade andar 1 pixel (~0,5 km) em qualquer direção; > 0,2 = nível pouco confiável (municípios pequenos, de "
     "divisa ou quase sem luz). Se luz_soma = 0, vale 1 quando o deslocamento acende algum pixel", "unidade": "fração",
     "fonte": f"Chen et al. NPP-VIIRS-like V2, {DOI} v{VERSAO}", "anos": "2000–2025"},
]
salvar(luz, "luz_noturna", dic, completo=True)
