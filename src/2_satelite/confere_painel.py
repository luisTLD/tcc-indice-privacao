"""Conferência do painel final, Censo e satélite juntos (roda depois do painel.py). Leva 3 s.

1. estrutura: 853 municípios, anos completos, dicionário cobrindo todas as colunas;
2. faixas dos indicadores do Censo (percentuais entre 0 e 100, renda positiva);
3. coerência: cada par indicador do Censo x variável de satélite (lista PARES) tem o sinal esperado e força
   mínima (correlação de postos de Spearman nos 250 municípios da coluna no_recorte, em cada ano de Censo);
4. mudança: correlação de postos da mudança 2000-2010 e 2010-2022 nos mesmos pares (só informativo);
5. quebras: mudança mediana entre municípios de um ano para o outro, por variável de satélite; anos fora do padrão são
   listados (ex.: a troca de sensor da luz noturna).
Lê, em dados/tratados/, alvos_censo.csv e as quatro tabelas do painel.py. Grava
resultados/2_satelite/painel_checagens.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import RES_SATELITE, TRATADOS              # noqa: E402
from fontes import ANOS                                # noqa: E402

alvos = pd.read_csv(TRATADOS / "alvos_censo.csv")
X = pd.read_csv(TRATADOS / "explicativas_anuais.csv")
painel = pd.read_csv(TRATADOS / "painel_censo.csv")
pares = pd.read_csv(TRATADOS / "pares_mudanca.csv")
dic = pd.read_csv(TRATADOS / "dicionario.csv")
res = []


def reg(bloco, item, valor, situacao, obs=""):
    res.append({"bloco": bloco, "item": item, "valor": valor, "situacao": situacao, "obs": obs})


# 1. Estrutura
reg("estrutura", "municípios x anos nas explicativas", len(X), "OK" if len(X) == 853 * len(ANOS) else "FALHA")
reg("estrutura", "municípios no recorte", int(X[X.ano == 2022].no_recorte.sum()),
    "OK" if X[X.ano == 2022].no_recorte.sum() == 250 else "FALHA")
sem_dic = (set(painel.columns) | set(X.columns)) - set(dic.variavel) - {
    "cod_ibge", "ano", "nome", "cod_intermediaria", "intermediaria", "cod_imediata", "imediata", "no_recorte"}
reg("estrutura", "colunas sem dicionário", len(sem_dic), "OK" if not sem_dic else "FALHA", ", ".join(sorted(sem_dic)))

# 2. Faixas dos alvos
for v in dic[dic.grupo == "alvo"].variavel:
    s = alvos[v].dropna()
    if v.startswith(("pct_", "taxa_")):
        ok = s.between(0, 100).all()
        reg("faixas", v, f"{s.min():.1f}–{s.max():.1f}", "OK" if ok else "FALHA")
    elif v.startswith("renda"):
        reg("faixas", v, f"{s.min():.0f}–{s.max():.0f}", "OK" if (s > 0).all() else "FALHA")

# 3. Coerência indicador do Censo x variável de satélite (sinal esperado)
PARES = [
    ("renda_pc_real", "mb_pct_urbano", +1),
    ("pct_pobres_linha_fixa", "luz_media", -1),
    ("pct_dom_lixo_coletado", "mb_pct_urbano", +1),
]
rec = painel[painel.no_recorte]
for y, x, sinal in PARES:
    if y not in rec or x not in rec:
        reg("coerência", f"{y} x {x}", "", "ATENÇÃO", "coluna ausente")
        continue
    for ano, g in rec.groupby("ano"):
        g = g[[y, x]].dropna()
        if len(g) < 100:
            continue
        if g[x].nunique() < 2:
            reg("coerência", f"{y} x {x} ({ano})", "", "INFO", "explicativa constante neste ano (ex.: zero antes de existir)")
            continue
        rho = g[y].rank().corr(g[x].rank())
        sit = "OK" if rho * sinal >= 0.3 else ("ATENÇÃO" if rho * sinal >= 0.1 else "FALHA")
        reg("coerência", f"{y} x {x} ({ano})", round(rho, 2), sit, f"n={len(g)}, sinal esperado {sinal:+d}")

# 4. Mudança (informativo)
recp = pares[pares.no_recorte]
for y, x, sinal in PARES:
    for par, g in recp.groupby("par"):
        if f"{y}_d" not in g or f"{x}_d" not in g:
            continue
        g = g[[f"{y}_d", f"{x}_d"]].dropna()
        if len(g) < 100 or g.iloc[:, 1].nunique() < 2:
            continue
        rho = g.iloc[:, 0].rank().corr(g.iloc[:, 1].rank())
        reg("mudança", f"Δ{y} x Δ{x} ({par})", round(rho, 2), "INFO", f"n={len(g)}, sinal esperado {sinal:+d}")

# 5. Quebras: mediana entre municípios da variação log ano a ano
ex = dic[(dic.grupo == "explicativa") & ~dic.variavel.str.endswith("_part_mg")].variavel
Xs = X.sort_values(["cod_ibge", "ano"])
for v in ex:
    s = Xs[["cod_ibge", "ano", v]].dropna()
    s = s[s[v] > 0]
    if s.ano.nunique() < 5:
        continue
    s["dl"] = np.log(s[v]).groupby(s.cod_ibge).diff()
    s = s[s.ano.diff().eq(1) | s.cod_ibge.ne(s.cod_ibge.shift())]
    med = s.dropna().groupby("ano").dl.median()
    if len(med) < 4:
        continue
    desvio = (med - med.median()).abs()
    escala = max(1.4826 * desvio.median(), 0.02)
    fora = med[desvio > 4 * escala]
    for ano, val in fora.items():
        reg("quebras", f"{v} {ano - 1}→{ano}", f"{np.expm1(val) * 100:+.1f}%", "INFO",
            f"mediana típica {np.expm1(med.median()) * 100:+.1f}%/ano")

# Relatório
r = pd.DataFrame(res)
RES_SATELITE.mkdir(parents=True, exist_ok=True)
r.to_csv(RES_SATELITE / "painel_checagens.csv", index=False, encoding="utf-8-sig")
cont = r.groupby(["bloco", "situacao"]).size().unstack(fill_value=0)
print(cont.to_string())
print(r[r.situacao.isin(["FALHA", "ATENÇÃO"])].to_string(index=False))
