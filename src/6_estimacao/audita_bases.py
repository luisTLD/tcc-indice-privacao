"""Confere os dados que entram nos modelos (Censo e satélite) e conta os consertos automáticos feitos pelo código.

Consertos contados, porque podem esconder um valor impossível:
- definicoes.transforma: texto vira vazio e negativo vira 0 antes do logaritmo;
- SimpleImputer: entrada vazia vira a mediana, dentro dos modelos;
- definicoes.LimitaFaixa (SVM polinomial): entrada fora da faixa do treino é cortada no limite;
- motor.escala: percentual fora de 0,5 a 99,5 vai para o limite antes do logit.

Lê: alvos_censo.csv e explicativas_anuais.csv (dados/tratados/) e as matrizes de dados/tratados/estimacao/.
Grava em resultados/6_estimacao/auditoria/:
- alvos.csv: os 8 indicadores por Censo (faltantes, inválidos, zeros, iguais a 100, mínimo e máximo);
- alvos_identidades.csv: percentuais contra as contagens do próprio Censo;
- alvos_saltos.csv e alvos_coerencia_renda_pobres.csv: mudanças grandes entre Censos e relação entre renda e pobreza;
- entradas.csv: cada variável de satélite por ano (faltantes, negativos, zeros, fora da faixa possível);
- entradas_identidades.csv: participação na luz de Minas Gerais, área implícita e soma das classes do MapBiomas;
- entradas_saltos.csv: variações de um ano para o outro fora do comum, por variável e ano;
- tratamentos_silenciosos.csv: quantos valores cada conserto automático alcança;
- fora_da_faixa.csv: entradas do teste e das estimativas fora da faixa do treino.
Sai com código 1 se houver problema grave: município repetido, valor impossível, indicador faltante ou identidade
quebrada.

Uso: python -X utf8 src/6_estimacao/audita_bases.py  (cerca de 7 segundos; rodar depois do bases.py)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import AUDITORIA, BASES, TRATADOS         # noqa: E402
from definicoes import ALVOS, ANOS_EST, TRANSF        # noqa: E402

CENSOS = (2000, 2010, 2022)
ANOS_PAINEL = set(range(2000, 2026))
PERCENTUAIS = [a for a in ALVOS if ALVOS[a][2]]
# percentual = numerador / denominador * fator, tudo do próprio Censo
IDENTIDADES = {"pct_dom_agua_rede": ("dom_agua_rede", "n_domicilios", 100),
               "pct_dom_esgoto_rede": ("dom_esgoto_rede", "n_domicilios", 100),
               "pct_dom_lixo_coletado": ("dom_lixo_coletado", "n_domicilios", 100),
               "taxa_alfabetizacao_15mais": ("pop_15mais_alfab", "pop_15mais", 100),
               "moradores_por_domicilio": ("moradores_dpp", "n_domicilios", 1)}
graves, avisos = [], []


def grava(linhas, nome):
    df = pd.DataFrame(linhas)
    df.to_csv(AUDITORIA / f"{nome}.csv", index=False)
    return df


def audita_indicadores(censo):
    linhas = []
    if censo.duplicated(["cod_ibge", "ano"]).any():
        graves.append("indicadores: município repetido no mesmo ano")
    for a in ALVOS:
        for ano, d in censo.groupby("ano"):
            x = pd.to_numeric(d[a], errors="coerce")
            pct = a in PERCENTUAIS
            invalidos = int(((x < 0) | (x > 100)).sum()) if pct else int((x <= 0).sum())
            faltantes = int(x.isna().sum())
            linhas.append({"alvo": a, "ano": ano, "municipios": len(d), "faltantes": faltantes, "invalidos": invalidos,
                           "zeros": int((x == 0).sum()), "iguais_100": int((x == 100).sum()) if pct else 0,
                           "min": x.min(), "max": x.max()})
            if faltantes or invalidos:
                graves.append(f"indicadores: {a} {ano}: {faltantes} faltantes, {invalidos} inválidos")
    return grava(linhas, "alvos")


def audita_identidades_do_censo(censo):
    linhas = []
    for a, (num, den, fator) in IDENTIDADES.items():
        for ano, d in censo.groupby("ano"):
            dif = (d[num] / d[den] * fator - d[a]).abs()
            linhas.append({"alvo": a, "ano": ano, "conta": f"{num} ÷ {den}", "maior_diferenca": dif.max(),
                           "municipios_dif_maior_0,01": int((dif > 0.01).sum())})
            if dif.max() > 0.01:
                graves.append(f"identidade do Censo quebrada: {a} {ano} (maior diferença {dif.max():.3g})")
    return grava(linhas, "alvos_identidades")


def audita_mudancas_entre_censos(censo):
    """Mudança grande não é erro por si: a tabela serve para olhar."""
    valores = {a: censo.pivot_table(index="cod_ibge", columns="ano", values=a) for a in ALVOS}
    linhas = []
    for a, w in valores.items():
        for t0, t1 in zip(CENSOS, CENSOS[1:]):
            if a == "renda_pc_real":
                razao = w[t1] / w[t0]
                grande, regra = (razao > 2) | (razao < 0.5), "renda dobra ou cai à metade"
            elif a == "moradores_por_domicilio":
                grande, regra = (w[t1] - w[t0]).abs() > 1, "muda mais de 1 morador"
            else:
                grande, regra = (w[t1] - w[t0]).abs() > 20, "muda mais de 20 p.p."
            linhas.append({"alvo": a, "periodo": f"{t0}→{t1}", "regra": regra, "municipios": int(grande.sum())})
    renda, pobres = valores["renda_pc_real"], valores["pct_pobres_linha_fixa"]
    coerencia = grava([{"ano": t, "spearman_renda_x_pobres": renda[t].corr(pobres[t], method="spearman")} for t in CENSOS],
                      "alvos_coerencia_renda_pobres")
    if (coerencia.spearman_renda_x_pobres > -0.5).any():
        avisos.append("renda e pobreza pouco coerentes em algum Censo (Spearman > −0,5)")
    return grava(linhas, "alvos_saltos"), coerencia


def audita_satelite(painel):
    """Cada variável de satélite de entrada, mais a soma da luz, de onde sai a participação em Minas Gerais."""
    if painel.duplicated(["cod_ibge", "ano"]).any():
        graves.append("satélite: município repetido no mesmo ano")
    if set(painel.ano) != ANOS_PAINEL:
        graves.append(f"satélite: anos {sorted(set(painel.ano) ^ ANOS_PAINEL)} faltando ou sobrando")
    linhas = []
    for v in [*TRANSF, "luz_soma"]:
        maximo = 100 if v.startswith("mb_pct") or v == "luz_soma_part_mg" else np.inf
        for ano, d in painel.groupby("ano"):
            x = pd.to_numeric(d[v], errors="coerce")
            texto = int(d[v].notna().sum() - x.notna().sum())
            fora = int(((x < 0) | (x > maximo)).sum())
            linhas.append({"variavel": v, "ano": ano, "faltantes": int(x.isna().sum()), "texto_virando_vazio": texto,
                           "negativos": int((x < 0).sum()), "zeros": int((x == 0).sum()), "fora_da_faixa_fisica": fora,
                           "min": x.min(), "max": x.max()})
            if fora or texto:
                graves.append(f"satélite: {v} {ano}: {fora} fora da faixa possível, {texto} textos")
    return grava(linhas, "entradas")


def audita_identidades_do_satelite(painel):
    linhas = []
    for ano, d in painel.groupby("ano"):
        d = d.set_index("cod_ibge")
        participacao = d.luz_soma / d.luz_soma[d.luz_soma_part_mg.notna()].sum() * 100
        classes = d[[c for c in d.columns if c.startswith("mb_pct_")]].sum(axis=1, min_count=1)
        linhas.append({"ano": ano, "luz_part_soma_%": d.luz_soma_part_mg.sum(min_count=1),
                       "luz_part_faltantes": int(d.luz_soma_part_mg.isna().sum()),
                       "luz_part_maior_dif_pp": (participacao - d.luz_soma_part_mg).abs().max(),
                       "mapbiomas_soma_classes_max_%": classes.max(), "mapbiomas_soma_classes_min_%": classes.min()})
    t = pd.DataFrame(linhas)
    # a área do município, tirada de duas colunas do mesmo produto, tem de ser a mesma em todos os anos
    area = pd.DataFrame({"cod_ibge": painel.cod_ibge,
                         "mb": (painel.mb_urbano_km2 * 100 / painel.mb_pct_urbano).where(painel.mb_pct_urbano > 0.05),
                         "luz": (painel.luz_soma / painel.luz_media).where(painel.luz_media > 0)})
    variacao = area.groupby("cod_ibge").agg(lambda s: (s.max() / s.min() - 1) * 100 if s.notna().sum() > 1 else np.nan)
    t["area_implicita_mapbiomas_var_max_%"] = variacao.mb.max()
    t["area_implicita_luz_var_max_%"] = variacao.luz.max()
    if (t["mapbiomas_soma_classes_max_%"] > 100.5).any():
        graves.append("MapBiomas: soma das classes passa de 100%")
    if (t.luz_part_maior_dif_pp > 0.01).any():
        avisos.append("participação na luz de MG difere da conta luz_soma ÷ total")
    return grava(t, "entradas_identidades")


def audita_saltos_do_satelite(painel):
    """Variações de um ano para o outro maiores que 8 vezes o desvio robusto das variações da variável."""
    linhas = []
    for v in TRANSF:
        variacao = painel.pivot_table(index="cod_ibge", columns="ano", values=v).diff(axis=1).iloc[:, 1:]
        d = variacao.to_numpy()
        desvio = 1.4826 * np.nanmedian(np.abs(d - np.nanmedian(d)))
        if not desvio > 0:
            desvio = np.nanstd(d) or 1.0
        for ano, n in (variacao.abs() > 8 * desvio).sum().items():
            linhas.append({"variavel": v, "ano": ano, "saltos_grandes": int(n)})
    return grava(linhas, "entradas_saltos")


def conta_consertos(censo, painel, pares, anual):
    entradas = [c for c in pares["par 2000→2010"].columns if c.endswith(("__t0", "__d"))]
    linhas = []
    for v, tipo in TRANSF.items():
        if tipo.startswith("log"):
            n = int((pd.to_numeric(painel[v], errors="coerce") < 0).sum())
            linhas.append({"tratamento": "negativo vira 0 antes do log (transforma)", "coluna": v, "afetados": n,
                           "de": int(painel[v].notna().sum())})
            if n:
                avisos.append(f"{v}: {n} valores negativos seriam cortados em 0")
    tabelas = [(nome, df, entradas) for nome, df in pares.items()]
    tabelas += [(f"estimativa {t}", anual[anual.ano == t], list(TRANSF)) for t in sorted(anual.ano.unique())]
    for nome, df, colunas in tabelas:
        linhas += [{"tratamento": f"vazio vira a mediana (SimpleImputer), {nome}", "coluna": c,
                    "afetados": int(df[c].isna().sum()), "de": len(df)} for c in colunas if df[c].isna().any()]
    for a in PERCENTUAIS:
        for ano, d in censo.groupby("ano"):
            n = int(((d[a] < 0.5) | (d[a] > 99.5)).sum())
            if n:
                linhas.append({"tratamento": f"alvo em % levado a 0,5/99,5 antes do logit, Censo {ano}", "coluna": a,
                               "afetados": n, "de": len(d)})
    return grava(linhas, "tratamentos_silenciosos")


def conta_fora_da_faixa(p1, p2, anual):
    """O teste contra a faixa do par de treino; as estimativas contra a faixa dos dois pares juntos."""
    linhas = []
    sat = {t: anual[anual.ano == t].set_index("cod_ibge") for t in [2022, *ANOS_EST]}
    for c in [c for c in p1.columns if c.endswith(("__t0", "__d"))]:
        lo, hi = p1[c].min(), p1[c].max()
        linhas.append({"coluna": c, "uso": "teste 2010→2022", "fora": int(((p2[c] < lo) | (p2[c] > hi)).sum()),
                       "de": len(p2)})
        lo, hi = min(lo, p2[c].min()), max(hi, p2[c].max())
        v, tipo = c.rsplit("__", 1)
        for t in ANOS_EST:
            x = sat[2022][v] if tipo == "t0" else (sat[t][v].reindex(sat[2022].index) - sat[2022][v]) / (t - 2022)
            linhas.append({"coluna": c, "uso": f"estimativa {t}", "fora": int(((x < lo) | (x > hi)).sum()), "de": len(x)})
    return grava(linhas, "fora_da_faixa")


def mostra(titulo, df):
    print(f"\n{titulo}:\n{df.to_string()}")


if __name__ == "__main__":
    AUDITORIA.mkdir(parents=True, exist_ok=True)
    censo = pd.read_csv(TRATADOS / "alvos_censo.csv")
    painel = pd.read_csv(TRATADOS / "explicativas_anuais.csv", low_memory=False)
    painel = painel.sort_values(["cod_ibge", "ano"]).reset_index(drop=True)
    p1, p2 = pd.read_csv(BASES / "par_2000_2010.csv"), pd.read_csv(BASES / "par_2010_2022.csv")
    anual = pd.read_csv(BASES / "anual_desde_2022.csv")

    pd.set_option("display.width", 250)
    t = audita_indicadores(censo)
    mostra("Indicadores com faltantes, inválidos, zeros ou 100",
           t[(t[["faltantes", "invalidos", "zeros", "iguais_100"]] > 0).any(axis=1)])
    mostra("Percentual contra contagem do próprio Censo (maior diferença)", audita_identidades_do_censo(censo).round(5))
    saltos, coerencia = audita_mudancas_entre_censos(censo)
    mostra("Mudanças grandes entre Censos", saltos)
    mostra("Relação entre renda e pobreza (Spearman)", coerencia.round(3))
    t = audita_satelite(painel).groupby("variavel")[["faltantes", "texto_virando_vazio", "negativos", "zeros",
                                                     "fora_da_faixa_fisica"]].sum()
    mostra("Satélite com faltantes, textos, negativos, zeros ou fora da faixa (soma dos anos)", t[(t > 0).any(axis=1)])
    mostra("Identidades do satélite", audita_identidades_do_satelite(painel).round(4))
    t = audita_saltos_do_satelite(painel)
    mostra("Variações fora do comum por ano (soma das variáveis da luz e do MapBiomas)",
           t.groupby(["ano", t.variavel.str[:3]]).saltos_grandes.sum().unstack())
    t = conta_consertos(censo, painel, {"par 2000→2010": p1, "par 2010→2022": p2}, anual)
    mostra("Consertos automáticos que alcançam algum valor", t[t.afetados > 0])
    t = conta_fora_da_faixa(p1, p2, anual)
    mostra("Valores fora da faixa do treino, por uso", t.groupby("uso")[["fora", "de"]].sum())
    print("\nAvisos:", avisos or "nenhum")
    print("Problemas graves:", graves or "nenhum")
    sys.exit(1 if graves else 0)
