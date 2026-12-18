"""Indicadores dos Censos de 2000, 2010 e 2022 por município de Minas Gerais. Leva cerca de 7 s com os brutos no lugar.

Cada indicador tem o mesmo conceito nos 3 anos (ou fica vazio no ano em que não existe). Fontes:
- SIDRA (API de agregados do IBGE, cache em dados/brutos/sidra_mg):
  população 202 (2000, 2010) e 4714 (2022); domicílios e moradores 1436 (2000), 3217 (2010), 4712 (2022);
  água 1436 / 3217 / 6803; esgoto 1437 / 3216 / 6805; lixo 1439 / 3217 / 6892; alfabetização 1520 (2000) e 7240
  (2010, 2022); instrução de 25+ 1974 / 3547 / 10141; paredes 1617 (2010) / 9928 (2022); renda 3578 (2010),
  10295 e 10296 (2022); INPC 1736 (deflator).
- Atlas do Desenvolvimento Humano (Atlas Brasil) pela API do Ipeadata (cache em dados/brutos/ipeadata):
  ADH_RDPC (renda per capita), ADH_PMPOB (% pobres, R$ 140 de ago/2010), ADH_T_LUZ (energia), e séries usadas
  só para conferência (ADH_PIND, ADH_PPOB, ADH_T_ANALF15M, ADH_T_FUND25M, ADH_T_MED25M, ADH_T_SUPER25M, ADH_POP).
- IBGE Cidades (API de pesquisas), só para conferência de alguns municípios.

Ajustes de comparabilidade (números em resultados/1_censo/censo_checagens.csv e censo_mudancas.csv):
- Renda em R$ de jul/2022 pelo INPC (datas de referência 31/07 de cada Censo). O Atlas (2000, 2010) calcula a renda
  per capita sem as pessoas de domicílios "sem rendimento"; em 2022 o mesmo conceito sai da SIDRA:
  média 10295 / (1 - parcela sem rendimento da 10296). Validado em 2010 contra o Atlas.
- % pobres (linha fixa de R$ 140 de ago/2010): 2022 por interpolação linear dentro das classes da 10296, sem as
  pessoas sem rendimento (mesmo conceito do Atlas). Validado em 2010 contra o Atlas.
- Água 2022: "possui ligação à rede geral"; a rede como forma principal fica numa coluna à parte.
- Esgoto 2022: rede geral ou pluvial mais fossa ligada à rede.

Saídas:
- dados/tratados/por_fonte/censo.csv e censo_dicionario.csv (cod_ibge x ano, só 2000, 2010 e 2022)
- resultados/1_censo/censo_checagens.csv (todas as checagens com número e situação OK/ATENÇÃO/FALHA)
- resultados/1_censo/censo_mudancas.csv (a mudança de cada indicador entre os Censos: média, quantis e extremos)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import BRUTOS, RES_CENSO                   # noqa: E402
from faixas import interp_cdf                          # noqa: E402
from fontes import ANOS_CENSO as ANOS                  # noqa: E402
from fontes import get_json, municipios_mg, salvar, sidra   # noqa: E402

REF = {2000: "200007", 2010: "201007", 2022: "202207"}      # mês de referência dos Censos (31/07)
SM = {2010: 510.0, 2022: 1212.0}                              # salário mínimo na data de referência
LINHA_POBREZA, LINHA_EXTREMA = 140.0, 70.0                    # R$ de ago/2010 (Atlas)
CONF = {3106200: "Belo Horizonte", 3143302: "Montes Claros", 3170206: "Uberlândia", 3108255: "Bonito de Minas"}
mg = municipios_mg()
COD = pd.Index(sorted(mg.cod_ibge), name="cod_ibge")
assert len(COD) == 853

CHK = []  # checagens


def chk(var, checagem, valor, situacao):
    CHK.append({"variavel": var, "checagem": checagem, "valor": valor, "situacao": situacao})
    print(f"  [{situacao:7s}] {var}: {checagem} -> {valor}")


def wide(df, var_id, col=None):
    """Tabela larga cod_ibge x categoria (col) para uma variável do SIDRA; sem col, devolve uma Series."""
    d = df[df.var_id == var_id]
    if col is None:
        assert not d.cod_ibge.duplicated().any()
        return d.set_index("cod_ibge").valor.reindex(COD)
    return d.pivot(index="cod_ibge", columns=col, values="valor").reindex(COD)


def soma_ok(var, t, partes, total="Total"):
    """Confere se as categorias somam o total. Tabelas da amostra têm arredondamento da expansão: tolera até 10
    unidades ou 0,1% do total."""
    dif = (t[partes].sum(axis=1) - t[total]).abs()
    ok = (dif <= np.maximum(10, 0.001 * t[total])).all()
    chk(var, f"soma das categorias = total ({str(partes[0])[:30]}...): dif. máx. em unidades",
        round(float(dif.max()), 1), "OK" if ok else "FALHA")


def atlas(cod):
    """Série do Atlas Brasil (Ipeadata) para os municípios de MG: DataFrame cod_ibge x {2000, 2010} e valor de MG."""
    js = get_json(f"http://www.ipeadata.gov.br/api/odata4/ValoresSerie(SERCODIGO='{cod}')",
                  BRUTOS / "ipeadata" / f"{cod}.json")
    df = pd.DataFrame(js["value"])
    df["ano"] = df.VALDATA.str[:4].astype(int)
    est = df[(df.NIVNOME == "Estados") & (df.TERCODIGO == "31")].set_index("ano").VALVALOR
    df = df[(df.NIVNOME == "Municípios") & df.TERCODIGO.str.startswith("31")]
    t = df.assign(cod_ibge=df.TERCODIGO.astype(int)).pivot(index="cod_ibge", columns="ano", values="VALVALOR")
    return t.reindex(COD)[[2000, 2010]], est


def cidades(pesquisa, periodo, indicador):
    """Indicador do IBGE Cidades para os municípios de conferência (código de 6 dígitos na resposta)."""
    locs = "|".join(map(str, CONF))
    js = get_json(f"https://servicodados.ibge.gov.br/api/v1/pesquisas/{pesquisa}/periodos/{periodo}/indicadores/"
                  f"{indicador}/resultados/{locs}", BRUTOS / "ibge_cidades" / f"p{pesquisa}_{periodo}_i{indicador}.json")
    m6 = {c // 10: c for c in CONF}
    return {m6[int(r["localidade"])]: float(r["res"][str(periodo)]) for r in js[0]["res"]}


def erro(est, ref, var, nome, lim_eam=2.0, lim_vies=1.0):
    """Erro de est contra ref: viés, erro absoluto médio (EAM), p90, máximo e correlação."""
    e = (est - ref).dropna()
    txt = (f"viés {e.mean():+.2f} | EAM {e.abs().mean():.2f} | p90 {e.abs().quantile(.9):.2f} | "
           f"máx {e.abs().max():.2f} | corr {est.corr(ref):.3f}")
    sit = "OK" if e.abs().mean() <= lim_eam and abs(e.mean()) <= lim_vies else "FALHA"
    chk(var, nome, txt, sit)
    return e


# ---------------------------------------------------------------- 0. deflator (INPC, SIDRA 1736)
print("INPC")
inpc = sidra(1736, "|".join(REF.values()), [2289], nivel="N1[all]").set_index("ano").valor
FATOR = {a: inpc[int(REF[2022])] / inpc[int(m)] for a, m in REF.items()}   # R$ de jul/ano -> R$ de jul/2022
chk("deflator", "INPC jul/2000 e jul/2010 -> jul/2022", f"×{FATOR[2000]:.4f} e ×{FATOR[2010]:.4f}",
    "OK" if abs(FATOR[2000] - 4.0799) < 1e-3 and abs(FATOR[2010] - 2.0768) < 1e-3 else "ATENÇÃO")
LINHA22 = LINHA_POBREZA * FATOR[2010]   # o Atlas usa R$ de 1o/ago/2010, isto é, o nível de preços de jul/2010
print(f"  linha de pobreza R$ 140 (2010) = R$ {LINHA22:.2f} de jul/2022 ({LINHA22 / SM[2022]:.3f} SM de 2022)")

V = {a: pd.DataFrame(index=COD) for a in ANOS}   # variáveis por ano

# ---------------------------------------------------------------- 1. população, domicílios e moradores
print("População e domicílios")
p = sidra(202, [2000, 2010], [93], "2[0]|1[0]")
for a in (2000, 2010):
    V[a]["populacao"] = p[p.ano == a].set_index("cod_ibge").valor.reindex(COD)
V[2022]["populacao"] = wide(sidra(4714, [2022], [93]), 93)
for a, oficial in [(2000, 17_891_494), (2010, 19_597_330), (2022, 20_539_989)]:
    s = V[a].populacao.sum()
    chk("populacao", f"MG {a} = número oficial {oficial:,}".replace(",", "."), f"{s:,.0f}".replace(",", "."),
        "OK" if s == oficial else "FALHA")

ag00 = sidra(1436, [2000], [96, 137], "1[0]|61[all]")
C61 = "Forma de abastecimento de água"
en10 = sidra(3217, [2010], [96, 137], "1[0]|61[0]|67[0]|309[all]")
C309 = "Existência de energia elétrica"
d22 = sidra(4712, [2022], "all")
V[2000]["n_domicilios"] = wide(ag00, 96, C61)["Total"]
V[2000]["moradores_dpp"] = wide(ag00, 137, C61)["Total"]
V[2010]["n_domicilios"] = wide(en10, 96, C309)["Total"]
V[2010]["moradores_dpp"] = wide(en10, 137, C309)["Total"]
V[2022]["n_domicilios"] = wide(d22, 381)
V[2022]["moradores_dpp"] = wide(d22, 382)
for a in ANOS:
    V[a]["moradores_por_domicilio"] = V[a].moradores_dpp / V[a].n_domicilios
# conferência com a média publicada (3451 em 2010, 4712 em 2022) e com o IBGE Cidades (2010)
m10 = wide(sidra(3451, [2010], [246], "1[6795]"), 246)
dif = (V[2010].moradores_por_domicilio - m10).abs().max()
chk("moradores_por_domicilio", "2010 = média publicada na SIDRA 3451 (dif. máx.)", round(dif, 3), "OK" if dif < 0.006 else "FALHA")
dif = (V[2022].moradores_por_domicilio - wide(d22, 5930)).abs().max()
chk("moradores_por_domicilio", "2022 = média publicada na SIDRA 4712 (dif. máx.)", round(dif, 3), "OK" if dif < 0.006 else "FALHA")
cid = cidades(23, 2010, 27744)
txt = "; ".join(f"{CONF[c]} {V[2010].moradores_por_domicilio[c]:.2f} x {v:.2f}" for c, v in cid.items())
ok = all(abs(V[2010].moradores_por_domicilio[c] - v) < 0.06 for c, v in cid.items())
chk("moradores_por_domicilio", "2010 x IBGE Cidades (domicílios particulares ocupados, inclui improvisados)", txt,
    "OK" if ok else "ATENÇÃO")
pa = atlas("ADH_POP")[0]
for a in (2000, 2010):
    r = (pa[a] / V[a].moradores_dpp - 1).abs()
    chk("moradores_dpp", f"{a}: moradores em DPP (SIDRA) x população em DPP do Atlas, |dif. relativa| mediana e p99",
        f"{r.median():.4f} e {r.quantile(.99):.4f}", "OK" if r.median() < 0.005 else "ATENÇÃO")

# ---------------------------------------------------------------- 2. água (rede geral)
print("Água")
t = wide(ag00, 96, C61)
soma_ok("pct_dom_agua_rede", t, ["Rede geral", "Poço ou nascente (na propriedade)", "Outra forma"])
V[2000]["dom_agua_rede"] = t["Rede geral"]
ag10 = sidra(3217, [2010], [96, 137], "1[0]|61[all]|67[0]|309[0]")
t = wide(ag10, 96, C61)
soma_ok("pct_dom_agua_rede", t, [c for c in t.columns if c != "Total"])
V[2010]["dom_agua_rede"] = t["Rede geral"]
C1821 = "Existência de ligação à rede geral de distribuição de água e principal forma de abastecimento de água"
t = wide(sidra(6803, [2022], [381], "1821[all]"), 381, C1821)
LIG, LIG_OUTRA = ("Possui ligação à rede geral e a utiliza como forma principal",
                  "Possui ligação à rede geral, mas utiliza principalmente outra forma")
soma_ok("pct_dom_agua_rede", t, [LIG, LIG_OUTRA, "Não possui ligação com a rede geral"])
V[2022]["dom_agua_rede"] = t[LIG] + t[LIG_OUTRA]
dif = (t["Total"] - V[2022].n_domicilios).abs().max()
chk("n_domicilios", "2022: total da 6803 = DPPO da 4712 (dif. máx.)", dif, "OK" if dif == 0 else "ATENÇÃO")
t4 = wide(sidra(6804, [2022], [381], "301[all]|1817[72125]"), 381, "Principal forma de abastecimento de água")
dif = (t4["Rede geral de distribuição"] - t[LIG]).abs().max()
chk("pct_dom_agua_rede_principal", "2022: rede como forma principal, 6804 = 6803 (dif. máx.)", dif, "OK" if dif == 0 else "FALHA")
for a in ANOS:
    V[a]["pct_dom_agua_rede"] = 100 * V[a].dom_agua_rede / V[a].n_domicilios
    V[a]["pct_dom_agua_rede_principal"] = V[a].pct_dom_agua_rede
V[2022]["pct_dom_agua_rede_principal"] = 100 * t[LIG] / V[2022].n_domicilios

# ---------------------------------------------------------------- 3. esgoto (rede geral ou pluvial)
print("Esgoto")
C_ES = "Tipo de esgotamento sanitário"
t = wide(sidra(1437, [2000], [96], "1[0]|11558[all]"), 96, C_ES)
soma_ok("pct_dom_esgoto_rede", t, [c for c in t.columns if c != "Total"])
V[2000]["dom_esgoto_rede"] = t["Rede geral de esgoto ou pluvial"]
C299 = "Existência de banheiro ou sanitário e esgotamento sanitário"
t = wide(sidra(3216, [2010], [96, 137], "1[0]|125[0]|63[0]|299[all]|300[0]"), 96, C299)
BAN, SAN = "Tinham banheiro - de uso exclusivo do domicílio", "Tinham sanitário"
soma_ok("pct_dom_esgoto_rede", t, [BAN, SAN, "Não tinham banheiro nem sanitário"])
V[2010]["dom_esgoto_rede"] = t[f"{BAN} - rede geral de esgoto ou pluvial"] + t[f"{SAN} - rede geral de esgoto ou pluvial"]
dif = (t["Total"] - V[2010].n_domicilios).abs().max()
chk("n_domicilios", "2010: total da 3216 = total da 3217 (dif. máx.)", dif, "OK" if dif == 0 else "ATENÇÃO")
# conferência com a 3218 (rede ou fossa séptica, outra tabela do mesmo Censo)
t18 = wide(sidra(3218, [2010], [96], "61[0]|299[all]|67[0]|309[0]"), 96, C299)
rf = (t18["Tinham banheiro - de uso exclusivo do domicílio - rede geral de esgoto ou pluvial ou fossa séptica"]
      + t18["Tinham sanitário - rede geral de esgoto ou pluvial ou fossa séptica"])
rf16 = V[2010].dom_esgoto_rede + t[f"{BAN} - fossa séptica"] + t[f"{SAN} - fossa séptica"]
dif = (rf - rf16).abs().max()
chk("pct_dom_esgoto_rede", "2010: rede + fossa séptica na 3216 = na 3218 (dif. máx.)", dif, "OK" if dif == 0 else "FALHA")
t = wide(sidra(6805, [2022], [381], "11558[all]"), 381, C_ES)
REDE22 = "Rede geral, rede pluvial ou fossa ligada à rede"
soma_ok("pct_dom_esgoto_rede", t, [REDE22] + [c for c in t.columns if c not in ("Total", REDE22, "Rede geral ou pluvial",
                                                                              "Fossa séptica ou fossa filtro ligada à rede")])
dif = (t[REDE22] - t["Rede geral ou pluvial"] - t["Fossa séptica ou fossa filtro ligada à rede"]).abs().max()
chk("pct_dom_esgoto_rede", "2022: rede ou fossa ligada = rede + fossa ligada (dif. máx.)", dif, "OK" if dif == 0 else "FALHA")
V[2022]["dom_esgoto_rede"] = t[REDE22]
fl = 100 * t["Fossa séptica ou fossa filtro ligada à rede"].sum() / t["Total"].sum()
chk("pct_dom_esgoto_rede", "2022: peso da fossa ligada à rede em MG (p.p. somados)", round(fl, 2), "OK")
for a in ANOS:
    V[a]["pct_dom_esgoto_rede"] = 100 * V[a].dom_esgoto_rede / V[a].n_domicilios
cid = cidades(10058, 2022, 60030)
txt = "; ".join(f"{CONF[c]} {V[2022].pct_dom_esgoto_rede[c]:.2f} x {v:.2f}" for c, v in cid.items())
ok = all(abs(V[2022].pct_dom_esgoto_rede[c] - v) < 1.0 for c, v in cid.items())
chk("pct_dom_esgoto_rede", "2022 x IBGE Cidades (indicador 60030)", txt, "OK" if ok else "ATENÇÃO")

# ---------------------------------------------------------------- 4. lixo coletado
print("Lixo")
C67 = "Destino do lixo"
t = wide(sidra(1439, [2000], [96], "1[0]|67[all]"), 96, C67)
soma_ok("pct_dom_lixo_coletado", t, ["Coletado"] + [c for c in t.columns if c not in ("Total", "Coletado")
                                                   and not c.startswith("Coletado")])
V[2000]["dom_lixo_coletado"] = t["Coletado"]
t = wide(sidra(3217, [2010], [96], "1[0]|61[0]|67[all]|309[0]"), 96, C67)
soma_ok("pct_dom_lixo_coletado", t, ["Coletado"] + [c for c in t.columns if c not in ("Total", "Coletado")
                                                   and not c.startswith("Coletado")])
V[2010]["dom_lixo_coletado"] = t["Coletado"]
t = wide(sidra(6892, [2022], [381], "67[all]"), 381, C67)
soma_ok("pct_dom_lixo_coletado", t, ["Coletado"] + [c for c in t.columns if c not in ("Total", "Coletado")
                                                   and not c.startswith("Coletado") and not c.startswith("Depositado")])
V[2022]["dom_lixo_coletado"] = t["Coletado"]
for a in ANOS:
    V[a]["pct_dom_lixo_coletado"] = 100 * V[a].dom_lixo_coletado / V[a].n_domicilios
# 2000: universo (1439) x amostra (2015)
t15 = sidra(2015, [2000], [96], "12065[0]|11855[95781,95782]")
t15 = wide(t15, 96, "Existência de serviços e bens duráveis")
r = (100 * t15["Coleta de lixo"] / V[2000].n_domicilios - V[2000].pct_dom_lixo_coletado).abs()
chk("pct_dom_lixo_coletado", "2000: universo (1439) x amostra (2015), |dif.| mediana e p95 em p.p.",
    f"{r.median():.2f} e {r.quantile(.95):.2f}", "OK" if r.median() < 1 else "ATENÇÃO")

# ---------------------------------------------------------------- 5. energia elétrica (só 2000 e 2010)
print("Energia")
luz, _ = atlas("ADH_T_LUZ")
V[2000]["pct_pop_energia"] = luz[2000]
V[2010]["pct_pop_energia"] = luz[2010]
V[2022]["pct_pop_energia"] = np.nan        # o Censo 2022 não perguntou
e10 = 100 * wide(en10, 137, C309)["Tinham"] / V[2010].moradores_dpp
erro(e10, luz[2010], "pct_pop_energia", "2010: SIDRA 3217 (universo, moradores) x Atlas, em p.p.", 1.0, 0.5)
e00 = 100 * t15["Iluminação elétrica"] / V[2000].n_domicilios
erro(e00, luz[2000], "pct_pop_energia", "2000: SIDRA 2015 (amostra, domicílios) x Atlas (pessoas), em p.p.", 2.0, 1.5)

# ---------------------------------------------------------------- 6. alfabetização de 15 anos ou mais
print("Alfabetização")
t = sidra(1520, [2000], [157], "2[0]|59[all]|58[2795]")
t = wide(t, 157, "Alfabetização")
V[2000]["pop_15mais"], V[2000]["pop_15mais_alfab"] = t["Total"], t["Alfabetizadas"]
t = sidra(7240, [2010, 2022], [950], "59[all]|2[6794]|287[100362]|1714[60024]|2661[32776]")
for a in (2010, 2022):
    w = wide(t[t.ano == a], 950, "Alfabetização")
    soma_ok("taxa_alfabetizacao_15mais", w, ["Alfabetizadas", "Não alfabetizadas"])
    V[a]["pop_15mais"], V[a]["pop_15mais_alfab"] = w["Total"], w["Alfabetizadas"]
for a in ANOS:
    V[a]["taxa_alfabetizacao_15mais"] = 100 * V[a].pop_15mais_alfab / V[a].pop_15mais
an, _ = atlas("ADH_T_ANALF15M")
for a in (2000, 2010):
    erro(V[a].taxa_alfabetizacao_15mais, 100 - an[a], "taxa_alfabetizacao_15mais",
         f"{a}: SIDRA (universo) x Atlas 100 − T_ANALF15M (amostra), em p.p.", 1.5, 1.0)
tx = wide(sidra(9543, [2022], [2513], "2[6794]|86[95251]|287[100362]"), 2513)
dif = (tx - V[2022].taxa_alfabetizacao_15mais).abs().max()
chk("taxa_alfabetizacao_15mais", "2022: calculada (7240) = taxa publicada (9543), dif. máx. p.p.", round(dif, 3),
    "OK" if dif < 0.06 else "FALHA")

# ---------------------------------------------------------------- 7. instrução de 25 anos ou mais
print("Instrução")
C71 = "Grupos de anos de estudo"
t = sidra(1974, [2000], [138], "71[all]|2[0]|58[1145,3299,3300,3301,3302]")   # 25-29, 30-39, ..., 60+
t = t[t.var_id == 138].groupby(["cod_ibge", C71]).valor.sum().unstack().reindex(COD)
soma_ok("pct_25mais_fund_completo", t, [c for c in t.columns if c != "Total"])
den00 = t["Total"] - t["Não determinados"]
V[2000]["pop_25mais_instr"] = den00
V[2000]["pct_25mais_fund_completo"] = 100 * t[["8 a 10 anos", "11 a 14 anos", "15 anos ou mais"]].sum(axis=1) / den00
V[2000]["pct_25mais_medio_completo"] = 100 * t[["11 a 14 anos", "15 anos ou mais"]].sum(axis=1) / den00
V[2000]["pct_25mais_superior_completo"] = 100 * t["15 anos ou mais"] / den00
C1568 = "Nível de instrução"
FUND, MED, SUP = ("Fundamental completo e médio incompleto", "Médio completo e superior incompleto", "Superior completo")
t = wide(sidra(3547, [2010], [1643], "2[0]|1568[all]"), 1643, C1568)
soma_ok("pct_25mais_fund_completo", t, [c for c in t.columns if c != "Total"])
den10 = t["Total"] - t["Não determinado"]
t22 = wide(sidra(10141, [2022], [1643], "2[6794]|1568[all]|839[46583]"), 1643, C1568)
soma_ok("pct_25mais_fund_completo", t22, [c for c in t22.columns if c != "Total"])
for a, tt, den in [(2010, t, den10), (2022, t22, t22["Total"])]:
    V[a]["pop_25mais_instr"] = den
    V[a]["pct_25mais_fund_completo"] = 100 * tt[[FUND, MED, SUP]].sum(axis=1) / den
    V[a]["pct_25mais_medio_completo"] = 100 * tt[[MED, SUP]].sum(axis=1) / den
    V[a]["pct_25mais_superior_completo"] = 100 * tt[SUP] / den
for var, serie in [("pct_25mais_fund_completo", "ADH_T_FUND25M"), ("pct_25mais_medio_completo", "ADH_T_MED25M"),
                   ("pct_25mais_superior_completo", "ADH_T_SUPER25M")]:
    at = atlas(serie)[0]
    for a in (2000, 2010):
        erro(V[a][var], at[a], var, f"{a}: SIDRA x Atlas {serie}, em p.p.", 1.5, 1.0)

# ---------------------------------------------------------------- 8. paredes (só 2010 e 2022, ambos amostra)
print("Paredes")
C137 = "Tipo de material das paredes externas"
t = wide(sidra(1617, [2010], [96], "137[all]|65[0]|74[0]"), 96, C137)
soma_ok("pct_dom_paredes_alvenaria", t, [c for c in t.columns if c != "Total"])
t["Total"] = t[[c for c in t.columns if c != "Total"]].sum(axis=1)   # arredondamento da amostra
V[2010]["n_dom_paredes"] = t["Total"]
V[2010]["pct_dom_paredes_alvenaria"] = 100 * t[["Alvenaria com revestimento", "Alvenaria sem revestimento",
                                                 "Taipa revestida"]].sum(axis=1) / t["Total"]
V[2010]["pct_dom_paredes_revestidas"] = 100 * t[["Alvenaria com revestimento", "Taipa revestida"]].sum(axis=1) / t["Total"]
t = wide(sidra(9928, [2022], [381], "137[all]|63[95826]|125[2932]"), 381, C137)
soma_ok("pct_dom_paredes_alvenaria", t, [c for c in t.columns if c != "Total"])
t["Total"] = t[[c for c in t.columns if c != "Total"]].sum(axis=1)
V[2022]["n_dom_paredes"] = t["Total"]
V[2022]["pct_dom_paredes_alvenaria"] = 100 * t[["Alvenaria ou taipa com revestimento",
                                                 "Alvenaria sem revestimento"]].sum(axis=1) / t["Total"]
V[2022]["pct_dom_paredes_revestidas"] = 100 * t["Alvenaria ou taipa com revestimento"] / t["Total"]
for c in ("n_dom_paredes", "pct_dom_paredes_alvenaria", "pct_dom_paredes_revestidas"):
    V[2000][c] = np.nan
for a in (2010, 2022):
    r = (V[a].n_dom_paredes / V[a].n_domicilios - 1).abs()
    chk("n_dom_paredes", f"{a}: total da amostra x universo, |dif. relativa| mediana e máx.",
        f"{r.median():.4f} e {r.max():.4f}", "OK" if r.median() < 0.01 else "ATENÇÃO")

# ---------------------------------------------------------------- 9. renda domiciliar per capita (R$ de jul/2022)
print("Renda")
rd, rd_mg = atlas("ADH_RDPC")
C386 = "Classes de rendimento nominal mensal domiciliar per capita"
r10 = sidra(3578, [2010], [2035, 2012, 2013], "1[6795]|386[all]")
n10 = wide(r10, 2035, C386)
media10 = wide(r10, 2012, C386)["Total"]
r22 = sidra(10295, [2022], [13604, 13431, 13534], "2[6794]|86[95251]|58[95253]")
media22 = wide(r22, 13431)
n22 = wide(sidra(10296, [2022], [13604], "2[6794]|86[95251]|386[all]"), 13604, C386)
CL10 = ["Até 1/8 de salário mínimo", "Mais de 1/8 a 1/4 de salário mínimo", "Mais de 1/4 a 1/2 salário mínimo",
        "Mais de 1/2 a 1 salário mínimo", "Mais de 1 a 2 salários mínimos", "Mais de 2 a 3 salários mínimos",
        "Mais de 3 a 5 salários mínimos", "Mais de 5 a 10 salários mínimos", "Mais de 10 salários mínimos"]
CL22 = ["Até 1/4 de salário mínimo", "Mais de 1/4 a 1/2 salário mínimo", "Mais de 1/2 a 1 salário mínimo",
        "Mais de 1 a 2 salários mínimos", "Mais de 2 a 3 salários mínimos", "Mais de 3 a 5 salários mínimos",
        "Mais de 5 a 10 salários mínimos", "Mais de 10 a 15 salários mínimos", "Mais de 15 a 20 salários mínimos",
        "Mais de 20 salários mínimos"]
soma_ok("renda", n10, CL10 + ["Sem rendimento"])
soma_ok("renda", n22, CL22 + ["Sem rendimento"])
dif = (n22["Total"] - wide(r22, 13604)).abs().max()
chk("pop_dpp_renda", "2022: pessoas na 10296 = na 10295 (dif. máx.)", dif, "OK" if dif == 0 else "FALHA")
dif = (atlas("ADH_POP")[0][2010] - n10["Total"]).abs().max()
chk("pop_dpp_renda", "2010: pessoas da 3578 = população em DPP do Atlas (dif. máx.)", dif, "OK" if dif == 0 else "ATENÇÃO")
z10 = n10["Sem rendimento"] / n10["Total"]
z22 = n22["Sem rendimento"] / n22["Total"]
# o Atlas exclui as pessoas sem rendimento: a média do Atlas fica perto de média IBGE / (1 - z)
e = 100 * (media10 / (1 - z10) / rd[2010] - 1)
erro(media10 / (1 - z10), rd[2010], "renda_pc_real", "2010: média SIDRA/(1−z) x Atlas RDPC, em R$ de 2010", 10, 5)
chk("renda_pc_real", "2010: [média SIDRA/(1−z)] / Atlas − 1, em %: viés, EAM, p90, máx",
    f"{e.mean():+.2f} | {e.abs().mean():.2f} | {e.abs().quantile(.9):.2f} | {e.abs().max():.2f}",
    "OK" if e.abs().mean() < 2 and abs(e.mean()) < 1 else "FALHA")
e = 100 * (media10 / rd[2010] - 1)
chk("renda_pc_real", "2010: média SIDRA (com sem rendimento) / Atlas − 1, em %: viés, EAM, mín, máx",
    f"{e.mean():+.2f} | {e.abs().mean():.2f} | {e.min():.2f} | {e.max():.2f}", "ATENÇÃO")
V[2000]["renda_pc_real"] = rd[2000] * FATOR[2010]     # Atlas já está em R$ de 2010
V[2010]["renda_pc_real"] = rd[2010] * FATOR[2010]
V[2022]["renda_pc_real"] = media22 / (1 - z22)
V[2000]["renda_pc_real_ibge"] = np.nan                # conceito da SIDRA (com sem rendimento): não existe para 2000
V[2010]["renda_pc_real_ibge"] = media10 * FATOR[2010]
V[2022]["renda_pc_real_ibge"] = media22
V[2000]["pop_dpp_renda"] = atlas("ADH_POP")[0][2000]
V[2010]["pop_dpp_renda"] = n10["Total"]
V[2022]["pop_dpp_renda"] = n22["Total"]
# 2000: o Atlas contra uma conta própria com a SIDRA (renda média dos domicílios * domicílios com renda / moradores)
t = sidra(2423, [2000], [884, 878], "1[6795]|12233[104855]")
prox00 = wide(t, 884) * wide(t, 878) / V[2000].moradores_dpp * FATOR[2000] / FATOR[2010]
e = 100 * (rd[2000] / prox00 - 1)
chk("renda_pc_real", "2000: Atlas / conta SIDRA (2423 e 1436) − 1, em %: mediana, p10, p90",
    f"{e.median():+.2f} | {e.quantile(.1):+.2f} | {e.quantile(.9):+.2f}",
    "OK" if abs(e.median()) < 2 else "ATENÇÃO")
chk("renda_pc_real", "MG 2010 (Atlas, R$ 2010): valor estadual do Atlas", rd_mg[2010], "OK")

# ---------------------------------------------------------------- 10. % pobres com linha fixa (R$ 140 de ago/2010)
print("Pobreza")
pm, pm_mg = atlas("ADH_PMPOB")
pi_, _ = atlas("ADH_PIND")
pp, _ = atlas("ADH_PPOB")
lim10 = [SM[2010] * f for f in (1 / 8, 1 / 4, 1 / 2, 1, 2, 3, 5, 10)]
lim22 = [SM[2022] * f for f in (1 / 4, 1 / 2, 1, 2, 3, 5, 10, 15, 20)]
# classes de 2010 juntadas como as de 2022 (até 1/4 SM numa classe só)
n10j = pd.concat([n10[CL10[:2]].sum(axis=1).rename("Até 1/4"), n10[CL10[2:]]], axis=1)
lim10j = lim10[1:]
# validação em 2010, sem as pessoas sem rendimento (conceito do Atlas)
v_conc = interp_cdf(n10j, lim10j, SM[2010] / 2)
erro(v_conc, pp[2010], "pct_pobres_linha_fixa", "2010: conceito – ≤ 1/2 SM (limite exato, sem interpolar) x Atlas PPOB")
v_140 = interp_cdf(n10j, lim10j, LINHA_POBREZA)
erro(v_140, pm[2010], "pct_pobres_linha_fixa", "2010: interpolação linear ≤ R$ 140 (classes como as de 2022) x Atlas PMPOB")
v_140z = interp_cdf(n10j, lim10j, LINHA_POBREZA, sem_rend=n10["Sem rendimento"])
erro(v_140z, pm[2010], "pct_pobres_linha_fixa", "2010: idem, mas COM as pessoas sem rendimento (conceito IBGE) x Atlas")
pos = LINHA22 / lim22[0]
v_top_j = interp_cdf(n10j, lim10j, pos * lim10j[0])
v_top_f = interp_cdf(n10[CL10], lim10, pos * lim10j[0])
erro(v_top_j, v_top_f, "pct_pobres_linha_fixa",
     f"2010: linha na mesma posição de 2022 ({pos:.3f} da classe até 1/4 SM): classe juntada x classes de 1/8 SM", 0.5, 0.3)
v_ext = interp_cdf(n10j, lim10j, LINHA_EXTREMA)
erro(v_ext, pi_[2010], "pct_extrema_pobreza (não adotado)",
     "2010: interpolação linear ≤ R$ 70 (classe até 1/4 SM) x Atlas PIND (posição parecida com a de 2022)")
V[2000]["pct_pobres_linha_fixa"] = pm[2000]
V[2010]["pct_pobres_linha_fixa"] = pm[2010]
V[2022]["pct_pobres_linha_fixa"] = interp_cdf(n22[CL22], lim22, LINHA22)
chk("pct_pobres_linha_fixa", "MG (Atlas) 2000 e 2010", f"{pm_mg[2000]} e {pm_mg[2010]}", "OK")

# ---------------------------------------------------------------- 11. tabela longa e checagens gerais
df = pd.concat([V[a].assign(ano=a) for a in ANOS]).reset_index()
ORDEM = ["cod_ibge", "ano", "populacao", "n_domicilios", "moradores_dpp", "moradores_por_domicilio",
         "dom_agua_rede", "pct_dom_agua_rede", "pct_dom_agua_rede_principal", "dom_esgoto_rede", "pct_dom_esgoto_rede",
         "dom_lixo_coletado", "pct_dom_lixo_coletado", "pct_pop_energia", "pop_15mais", "pop_15mais_alfab",
         "taxa_alfabetizacao_15mais", "pop_25mais_instr", "pct_25mais_fund_completo", "pct_25mais_medio_completo",
         "pct_25mais_superior_completo", "pop_dpp_renda", "renda_pc_real", "renda_pc_real_ibge", "pct_pobres_linha_fixa",
         "n_dom_paredes", "pct_dom_paredes_alvenaria", "pct_dom_paredes_revestidas"]
assert set(ORDEM) == set(df.columns), set(ORDEM) ^ set(df.columns)
df = df[ORDEM]

print("Checagens gerais")
PCT = [c for c in df.columns if c.startswith(("pct_", "taxa_"))]
for c in PCT:
    fora = ((df[c] < 0) | (df[c] > 100)).sum()
    chk(c, "valores entre 0 e 100", f"{fora} fora", "OK" if fora == 0 else "FALHA")
for c in ORDEM[2:]:
    for a in ANOS:
        nn = df.loc[df.ano == a, c].isna().sum()
        if 0 < nn < 853:
            chk(c, f"{a}: nulos parciais", nn, "ATENÇÃO")
w = df.set_index(["cod_ibge", "ano"]).unstack("ano")
LIM_SALTO = 20   # p.p.: mudança grande em 10 a 12 anos, olhar caso a caso
mudancas = []
nomes = mg.set_index("cod_ibge").nome
for c in PCT + ["renda_pc_real", "renda_pc_real_ibge", "moradores_por_domicilio", "populacao"]:
    rel = c in ("renda_pc_real", "renda_pc_real_ibge", "populacao", "moradores_por_domicilio")
    dd = {}
    for a0, a1 in [(2000, 2010), (2010, 2022)]:
        if w[c][a0].isna().all() or w[c][a1].isna().all():
            continue
        d = (w[c][a1] / w[c][a0] - 1) * 100 if rel else w[c][a1] - w[c][a0]
        dd[a0] = d
        mudancas.append({"variavel": c, "periodo": f"{a0}-{a1}", "unidade": "%" if rel else "p.p.",
                         "media": d.mean(), "p1": d.quantile(.01), "p5": d.quantile(.05), "mediana": d.median(),
                         "p95": d.quantile(.95), "p99": d.quantile(.99), "min": d.min(), "max": d.max(),
                         "n_queda": int((d < 0).sum()), "n_abs_maior_20pp": int((d.abs() > LIM_SALTO).sum()) if not rel else None})
        if not rel:
            # quedas grandes são as suspeitas (cobertura raramente encolhe), exceto pobreza, em que a suspeita é a alta
            sus = d > LIM_SALTO if c == "pct_pobres_linha_fixa" else d < -LIM_SALTO
            lst = ", ".join(f"{nomes[k]} {d[k]:+.0f}" for k in d[sus].sort_values().index[:6])
            chk(c, f"{a0}→{a1}: municípios com mudança no sentido improvável > {LIM_SALTO} p.p.",
                f"{int(sus.sum())} ({lst})" if sus.any() else "0", "OK" if sus.sum() == 0 else "ATENÇÃO")
    # ida e volta: sobe e desce (ou desce e sobe) mais de 20 p.p. ou 50%
    if len(dd) == 2:
        lim = 50 if rel else LIM_SALTO
        iv = ((dd[2000] > lim) & (dd[2010] < -lim * (0.5 if rel else 1))) | ((dd[2000] < -lim * (0.5 if rel else 1)) & (dd[2010] > lim))
        lst = ", ".join(nomes[k] for k in iv[iv].index[:6])
        chk(c, f"ida e volta 2000→2010→2022 (> {lim}{'%' if rel else ' p.p.'} num sentido e volta)",
            f"{int(iv.sum())} ({lst})" if iv.any() else "0", "OK" if iv.sum() == 0 else "ATENÇÃO")
mud = pd.DataFrame(mudancas).round(2)
print(mud.to_string(index=False))

# valores de MG (ponderados) e dos municípios de conferência
PESO = {"pct_dom_agua_rede": ("dom_agua_rede", "n_domicilios"), "pct_dom_esgoto_rede": ("dom_esgoto_rede", "n_domicilios"),
        "pct_dom_lixo_coletado": ("dom_lixo_coletado", "n_domicilios"),
        "taxa_alfabetizacao_15mais": ("pop_15mais_alfab", "pop_15mais")}
for c, (num, den) in PESO.items():
    s = df.groupby("ano")[[num, den]].sum()
    chk(c, "MG (soma dos municípios) 2000 / 2010 / 2022", " / ".join(f"{v:.1f}" for v in 100 * s[num] / s[den]), "OK")
pmg = df.assign(m=df.pct_pobres_linha_fixa * df.pop_dpp_renda).groupby("ano")[["m", "pop_dpp_renda"]].sum()
chk("pct_pobres_linha_fixa", "MG (média ponderada pelas pessoas) 2000 / 2010 / 2022",
    " / ".join(f"{v:.1f}" for v in pmg.m / pmg.pop_dpp_renda), "OK")
rmg = df.assign(m=df.renda_pc_real * df.pop_dpp_renda).groupby("ano")[["m", "pop_dpp_renda"]].sum()
chk("renda_pc_real", "MG (média ponderada pelas pessoas) 2000 / 2010 / 2022, R$ jul/2022",
    " / ".join(f"{v:.0f}" for v in rmg.m / rmg.pop_dpp_renda), "OK")
print(w.loc[list(CONF), ["populacao", "renda_pc_real", "pct_pobres_linha_fixa", "pct_dom_agua_rede", "pct_dom_esgoto_rede",
                         "pct_dom_lixo_coletado", "taxa_alfabetizacao_15mais", "pct_25mais_fund_completo"]].round(1).T)

# ---------------------------------------------------------------- 12. salvar
IPEA = "Atlas Brasil via Ipeadata, série "
dic = [
    ("populacao", "População residente", "pessoas", "SIDRA 202 (2000, 2010), 4714 (2022)", "2000, 2010, 2022"),
    ("n_domicilios", "Domicílios particulares permanentes ocupados (DPP)", "domicílios", "SIDRA 1436, 3217, 4712", "2000, 2010, 2022"),
    ("moradores_dpp", "Moradores em DPP", "pessoas", "SIDRA 1436, 3217, 4712", "2000, 2010, 2022"),
    ("moradores_por_domicilio", "Moradores em DPP / DPP", "pessoas por domicílio", "SIDRA 1436, 3217, 4712", "2000, 2010, 2022"),
    ("dom_agua_rede", "DPP ligados à rede geral de água (numerador)", "domicílios", "SIDRA 1436, 3217, 6803", "2000, 2010, 2022"),
    ("pct_dom_agua_rede", "% de DPP com abastecimento pela rede geral; 2022 = possui ligação à rede (usada como forma principal ou não)",
     "%", "SIDRA 1436, 3217, 6803", "2000, 2010, 2022"),
    ("pct_dom_agua_rede_principal", "Igual a pct_dom_agua_rede em 2000/2010; em 2022 = rede geral como forma principal (alternativa)",
     "%", "SIDRA 1436, 3217, 6803", "2000, 2010, 2022"),
    ("dom_esgoto_rede", "DPP com esgoto na rede geral ou pluvial (numerador)", "domicílios", "SIDRA 1437, 3216, 6805", "2000, 2010, 2022"),
    ("pct_dom_esgoto_rede", "% de DPP com esgoto na rede geral ou pluvial; 2022 inclui fossa ligada à rede", "%",
     "SIDRA 1437, 3216, 6805", "2000, 2010, 2022"),
    ("dom_lixo_coletado", "DPP com lixo coletado (direto ou caçamba) (numerador)", "domicílios", "SIDRA 1439, 3217, 6892", "2000, 2010, 2022"),
    ("pct_dom_lixo_coletado", "% de DPP com lixo coletado (direto ou caçamba)", "%", "SIDRA 1439, 3217, 6892", "2000, 2010, 2022"),
    ("pct_pop_energia", "% da população em DPP com energia elétrica (2022 não existe: o Censo não perguntou)", "%",
     IPEA + "ADH_T_LUZ", "2000, 2010"),
    ("pop_15mais", "Pessoas de 15 anos ou mais (denominador)", "pessoas", "SIDRA 1520 (2000), 7240 (2010, 2022)", "2000, 2010, 2022"),
    ("pop_15mais_alfab", "Pessoas de 15 anos ou mais alfabetizadas (numerador)", "pessoas", "SIDRA 1520, 7240", "2000, 2010, 2022"),
    ("taxa_alfabetizacao_15mais", "Taxa de alfabetização de 15 anos ou mais (universo)", "%", "SIDRA 1520, 7240", "2000, 2010, 2022"),
    ("pop_25mais_instr", "Pessoas de 25 anos ou mais com instrução determinada (denominador, amostra)", "pessoas",
     "SIDRA 1974, 3547, 10141", "2000, 2010, 2022"),
    ("pct_25mais_fund_completo", "% de 25+ com fundamental completo ou mais (2000: 8 anos de estudo ou mais)", "%",
     "SIDRA 1974, 3547, 10141", "2000, 2010, 2022"),
    ("pct_25mais_medio_completo", "% de 25+ com médio completo ou mais (2000: 11 anos de estudo ou mais)", "%",
     "SIDRA 1974, 3547, 10141", "2000, 2010, 2022"),
    ("pct_25mais_superior_completo", "% de 25+ com superior completo (2000: 15 anos de estudo ou mais)", "%",
     "SIDRA 1974, 3547, 10141", "2000, 2010, 2022"),
    ("pop_dpp_renda", "Pessoas em DPP, exceto pensionistas e empregados domésticos e seus parentes (denominador da renda)",
     "pessoas", IPEA + "ADH_POP (2000); SIDRA 3578 (2010), 10296 (2022)", "2000, 2010, 2022"),
    ("renda_pc_real", "Renda domiciliar per capita média, sem as pessoas sem rendimento (conceito do Atlas), R$ de jul/2022 (INPC)",
     "R$ jul/2022", IPEA + "ADH_RDPC (2000, 2010); SIDRA 10295/10296 (2022); INPC SIDRA 1736", "2000, 2010, 2022"),
    ("renda_pc_real_ibge", "Renda domiciliar per capita média, com as pessoas sem rendimento (conceito IBGE), R$ de jul/2022",
     "R$ jul/2022", "SIDRA 3578 (2010), 10295 (2022); INPC SIDRA 1736", "2010, 2022"),
    ("pct_pobres_linha_fixa", "% de pessoas com renda domiciliar per capita ≤ R$ 140 de ago/2010 (R$ 290,75 de jul/2022), sem as pessoas sem rendimento; 2022 interpolado",
     "%", IPEA + "ADH_PMPOB (2000, 2010); SIDRA 10296 (2022)", "2000, 2010, 2022"),
    ("n_dom_paredes", "DPP na tabela de paredes (amostra; denominador)", "domicílios", "SIDRA 1617 (2010), 9928 (2022)", "2010, 2022"),
    ("pct_dom_paredes_alvenaria", "% de DPP com paredes de alvenaria (com ou sem revestimento) ou taipa revestida (amostra)", "%",
     "SIDRA 1617, 9928", "2010, 2022"),
    ("pct_dom_paredes_revestidas", "% de DPP com paredes de alvenaria ou taipa com revestimento (amostra)", "%",
     "SIDRA 1617, 9928", "2010, 2022"),
]
dic = [dict(zip(["variavel", "descricao", "unidade", "fonte", "anos"], d)) for d in dic]
salvar(df, "censo", dic, completo=True)
RES_CENSO.mkdir(parents=True, exist_ok=True)
pd.DataFrame(CHK).to_csv(RES_CENSO / "censo_checagens.csv", index=False, encoding="utf-8-sig")
mud.to_csv(RES_CENSO / "censo_mudancas.csv", index=False, encoding="utf-8-sig")
print("situação das checagens:", pd.DataFrame(CHK).situacao.value_counts().to_dict())
