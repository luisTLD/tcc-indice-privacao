"""Painel final: junta os indicadores do Censo com as séries anuais de satélite (luz noturna e MapBiomas). Leva 5 s.

Lê dados/tratados/alvos_censo.csv (gravado por 1_censo/tabela_indicadores.py) e, em dados/tratados/por_fonte/,
censo.csv, luz_noturna.csv e mapbiomas.csv (com os seus <fonte>_dicionario.csv). Grava em dados/tratados/:
- explicativas_anuais.csv  as variáveis de satélite, 853 municípios x 2000 a 2025, mais a participação da luz em MG
- painel_censo.csv         indicadores e satélite do mesmo ano (853 x 3)
- pares_mudanca.csv        um par por município e período (2000-2010, 2010-2022): valor no início (_t0), no fim (_t1)
                           e a mudança (_d) de cada indicador e de cada variável de satélite
- dicionario.csv           todas as colunas: grupo, conjunto, fonte, unidade, anos com dado, cobertura nos 250
                           municípios da coluna no_recorte e uso possível (treino 2000-2010, teste 2010-2022,
                           projeção 2023 em diante, corte de 2022)

Derivada:
- luz_soma_part_mg: participação da luz do município no total de MG no ano (%) = luz_soma / soma de luz_soma dos 853
  municípios no ano x 100. A luz existe para os 853 municípios em todos os anos (conferido aqui).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import POR_FONTE, TRATADOS                 # noqa: E402
from fontes import ANOS, ANOS_CENSO, municipios_mg     # noqa: E402

ID = ["cod_ibge", "ano"]
FONTES = ["censo", "luz_noturna", "mapbiomas"]      # só Censo e satélite; nesta ordem (a das colunas do painel)
SATELITE = {"luz_noturna", "mapbiomas"}
# controle: fica no painel, mas não é variável do modelo (marca onde a soma da luz é sensível a 1 pixel)
CONTROLE = {"luz_sensib_1px"}
mg = municipios_mg()
base = mg[["cod_ibge", "nome", "cod_intermediaria", "intermediaria", "cod_imediata", "imediata", "no_recorte"]]

# 1. Lê as fontes
dics, fontes = [], {}
for fonte in FONTES:
    dic = pd.read_csv(POR_FONTE / f"{fonte}_dicionario.csv", encoding="utf-8-sig")
    dic["fonte_tabela"] = fonte
    dics.append(dic)
    fontes[fonte] = pd.read_csv(POR_FONTE / f"{fonte}.csv")
dic = pd.concat(dics, ignore_index=True)
assert dic.variavel.is_unique, f"variável repetida entre fontes: {dic.variavel[dic.variavel.duplicated()].tolist()}"
assert "censo" in fontes, "falta censo.csv (1_censo/indicadores.py)"
print("fontes:", ", ".join(fontes))

# 2. Indicadores do Censo ("alvos"); "round_trip" lê cada número igual ao que foi escrito, até a última casa
alvos = pd.read_csv(TRATADOS / "alvos_censo.csv", float_precision="round_trip")
assert len(alvos) == 853 * 3 and set(alvos.ano) == set(ANOS_CENSO)
assert alvos.equals(base.merge(fontes.pop("censo"), on="cod_ibge", how="right", validate="1:m")), "alvos_censo.csv não é deste censo.csv"

# 3. Explicativas: grade completa 853 x 2000 a 2025
X = pd.MultiIndex.from_product([mg.cod_ibge, ANOS], names=ID).to_frame(index=False)
for fonte, df in fontes.items():
    X = X.merge(df[df.ano.between(min(ANOS), max(ANOS))], on=ID, how="left", validate="1:1")
assert len(X) == 853 * len(ANOS)

# 4. Participação da luz de cada município no total de MG no ano (%)
assert X.luz_soma.notna().all(), "luz_soma vazia em algum município-ano: a participação em MG ficaria errada"
X["luz_soma_part_mg"] = X.luz_soma / X.groupby("ano").luz_soma.transform("sum") * 100
anos_dic = dic.set_index("variavel").anos
novas = [{"variavel": "luz_soma_part_mg", "descricao": "luz_soma do município / soma de luz_soma dos 853 municípios de "
          "MG no ano", "unidade": "%", "fonte": "painel.py", "anos": anos_dic.get("luz_soma", ""),
          "fonte_tabela": "derivada"}]
dic = pd.concat([dic, pd.DataFrame(novas)], ignore_index=True)
X = base.merge(X, on="cod_ibge", validate="1:m")

# 5. Painel dos anos de Censo e pares de mudança
vx = [v for v in X.columns if v not in base.columns and v not in ID]
vy = [v for v in alvos.columns if v not in base.columns and v not in ID]
Xc = X[X.ano.isin(ANOS_CENSO)]
painel = alvos.merge(Xc[ID + vx], on=ID, how="left", validate="1:1")
usaveis = [v for v in vx if v not in CONTROLE]
pares = []
for t0, t1 in ((2000, 2010), (2010, 2022)):
    a = alvos[alvos.ano == t0].set_index("cod_ibge").join(Xc[Xc.ano == t0].set_index("cod_ibge")[vx])
    b = alvos[alvos.ano == t1].set_index("cod_ibge").join(Xc[Xc.ano == t1].set_index("cod_ibge")[vx])
    par = base.set_index("cod_ibge").copy()
    par.insert(0, "par", f"{t0}-{t1}")
    cols = {}
    for v in vy + usaveis:
        if a[v].notna().any() and b[v].notna().any():
            cols[f"{v}_t0"], cols[f"{v}_t1"], cols[f"{v}_d"] = a[v], b[v], b[v] - a[v]
    pares.append(pd.concat([par, pd.DataFrame(cols)], axis=1).reset_index())
pares = pd.concat(pares, ignore_index=True)

# 6. Dicionário final
dic["grupo"] = np.select([dic.fonte_tabela == "censo", dic.variavel.isin(CONTROLE)], ["alvo", "controle"], "explicativa")
assert (dic.fonte_tabela.isin(SATELITE) | dic.variavel.eq("luz_soma_part_mg"))[dic.grupo == "explicativa"].all()
dic["conjunto"] = np.where(dic.grupo != "explicativa", "", "satelite")     # toda explicativa vem do satélite
rec = X[X.no_recorte]
info = []
for v in dic.variavel:
    src = alvos[alvos.no_recorte] if v in vy else rec
    ok = src.groupby("ano")[v].apply(lambda s: s.notna().mean() * 100)
    varia = src.groupby("ano")[v].nunique() > 1       # constante nos dois anos do par (ex.: zero antes de existir) não serve
    anos = ok[ok > 0].index
    info.append({"variavel": v, "primeiro_ano": anos.min() if len(anos) else np.nan,
                 "ultimo_ano": anos.max() if len(anos) else np.nan,
                 **{f"cob_{a}": round(ok.get(a, 0.0), 1) for a in ANOS_CENSO},
                 "cob_2025": round(ok.get(2025, np.nan), 1) if v not in vy else np.nan,
                 **{f"_var_{a}": bool(varia.get(a, False)) for a in (2000, 2010, 2022, 2025)}})
dic = dic.merge(pd.DataFrame(info), on="variavel", validate="1:1")
ex = dic.grupo == "explicativa"
dic["usa_treino_2000_2010"] = ex & (dic.cob_2000 >= 90) & (dic.cob_2010 >= 90) & (dic._var_2000 | dic._var_2010)
dic["usa_teste_2010_2022"] = ex & (dic.cob_2010 >= 90) & (dic.cob_2022 >= 90) & (dic._var_2010 | dic._var_2022)
dic["usa_projecao_2023"] = ex & (dic.cob_2022 >= 90) & (dic.cob_2025 >= 90) & (dic._var_2022 | dic._var_2025)
dic["usa_corte_2022"] = ex & (dic.cob_2022 >= 90) & dic._var_2022        # tem dado e variação em 2022
ordem = ["variavel", "grupo", "conjunto", "descricao", "unidade", "fonte", "fonte_tabela", "anos", "primeiro_ano",
         "ultimo_ano", "cob_2000", "cob_2010", "cob_2022", "cob_2025", "usa_treino_2000_2010", "usa_teste_2010_2022",
         "usa_projecao_2023", "usa_corte_2022"]
dic = dic[ordem]

# 7. Grava
X.to_csv(TRATADOS / "explicativas_anuais.csv", index=False, encoding="utf-8-sig")
painel.to_csv(TRATADOS / "painel_censo.csv", index=False, encoding="utf-8-sig")
pares.to_csv(TRATADOS / "pares_mudanca.csv", index=False, encoding="utf-8-sig")
dic.to_csv(TRATADOS / "dicionario.csv", index=False, encoding="utf-8-sig")
print(f"alvos {alvos.shape} | explicativas {X.shape} | painel {painel.shape} | pares {pares.shape}")
print("explicativas por uso (cobertura >= 90% no recorte e com variação):")
print(dic[ex].groupby("conjunto")[["usa_treino_2000_2010", "usa_teste_2010_2022", "usa_projecao_2023",
                                    "usa_corte_2022"]].sum().to_string())
