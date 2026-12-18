"""Estimativas dos 8 indicadores para 2023, 2024 e 2025, por município, com intervalo de 80%.

O modelo de cada indicador e técnica é treinado com os dois pares juntos (2000 a 2010 e 2010 a 2022) e estima de dois
jeitos:
- âncora: do Censo de 2022 direto ao ano estimado;
- encadeado: um ano por vez, com o nível próprio igual à estimativa do ano anterior; os outros indicadores do Censo
  ficam nos valores de 2022.

Intervalo de 80% (conformal): o quantil 0,8 do erro, por terço de porte do município, medido na escala do modelo e
alargado pela raiz do número de anos.
- Âncora: usa os erros da validação (10 anos). A cobertura é conferida no teste de 2022; se ficar fora de 75% a 85%, o
  intervalo passa a usar os erros do teste (12 anos).
- Encadeado: usa os erros do encadeado de 2011 a 2022 (12 anos).

Área de aplicabilidade (Meyer e Pebesma, 2021): índice de distância de cada município às linhas de treino, com as
entradas padronizadas e ponderadas pela importância num Random Forest. Fica fora do domínio quem passa de
Q3 + 1,5 vezes a distância entre quartis do mesmo índice no treino (distância às outras partes).

Lê: par_2000_2010.csv, par_2010_2022.csv e anual_desde_2022.csv (dados/tratados/estimacao/), alvos_censo.csv
(dados/tratados/) e, de resultados/6_estimacao/, validacao/escolhas_validacao.csv, validacao/validacao_previsoes.csv,
teste/teste_previsoes.csv e teste/ano_a_ano_previsoes.csv.
Grava em resultados/6_estimacao/estimativas/: estimativas_municipios.csv, resumo_medias.csv (médias de Minas Gerais),
cobertura.csv (cobertura no teste e de onde saiu o intervalo) e hiperparametros/ (um arquivo por modelo).

Uso: python -X utf8 src/6_estimacao/estimativas.py  (cerca de 20 minutos)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import BASES, ESTIMATIVAS, N_JOBS, SEMENTE, TESTE, TRATADOS, VALIDACAO    # noqa: E402
from definicoes import (ANOS_EST as ANOS, N_MUNICIPIOS, PESO, checa_entradas, le_resultado,    # noqa: E402
                        partes_por_regiao, tecnicas_de)
from motor import (Mudanca, erro_na_escala, escala_do_par, intervalo, original, prepara,    # noqa: E402
                   prepara_passo)

HIPERPARAMETROS = ESTIMATIVAS / "hiperparametros"
p1, p2 = pd.read_csv(BASES / "par_2000_2010.csv"), pd.read_csv(BASES / "par_2010_2022.csv")
anual = pd.read_csv(BASES / "anual_desde_2022.csv")
assert sorted(anual.ano.unique()) == [2022, *ANOS], "só se estimam anos com satélite"
SATELITE = {t: anual[anual.ano == t].set_index("cod_ibge").reindex(p2.cod_ibge) for t in [2022, *ANOS]}
CENSO_2022 = p2.filter(like="y1__").rename(columns=lambda c: c.replace("y1__", "C__"))    # o contexto dos anos estimados


def indice_de_distancia(X_treino, regioes, X_novo, pesos):
    """Distância de cada linha nova à linha de treino mais próxima, dividida pela distância média do treino, e o limiar a
    partir do qual ela está fora do domínio."""
    m, s = np.nanmean(X_treino, 0), np.nanstd(X_treino, 0)
    s[s == 0] = 1
    T = np.nan_to_num((X_treino - m) / s) * pesos
    N = np.nan_to_num((X_novo - m) / s) * pesos
    dist = cdist(T, T)
    media = dist[np.triu_indices(len(T), 1)].mean()
    no_treino = np.empty(len(T))
    for dentro, fora in partes_por_regiao(regioes, 5, SEMENTE):
        no_treino[fora] = dist[np.ix_(fora, dentro)].min(1) / media
    q1, q3 = np.quantile(no_treino, [0.25, 0.75])
    return cdist(N, T).min(1) / media, q3 + 1.5 * (q3 - q1)


def estima(r):
    """Para uma linha da escolha da validação (indicador e técnica), devolve {(jeito, ano): estimativa na escala do
    modelo} e {(jeito, ano): (índice de distância, limiar)}."""
    alvo, cfg = r.alvo, json.loads(r.config)
    cols = cfg["conjuntos"][r.conjunto]
    checa_entradas(cols)
    regioes = pd.concat([p1.cod_imediata, p2.cod_imediata]).to_numpy()
    a, b = prepara(alvo, cols, p1), prepara(alvo, cols, p2)
    X, dz = np.vstack([a.X, b.X]), np.concatenate([a.dz, b.dz])
    nivel22 = p2[f"y1__{alvo}"].to_numpy()
    de_2022 = {t: prepara_passo(alvo, cols, CENSO_2022, SATELITE, 2022, t, nivel22) for t in ANOS}
    z22 = de_2022[ANOS[0]].z0

    HIPERPARAMETROS.mkdir(parents=True, exist_ok=True)
    por_tecnica = []
    for tecnica in tecnicas_de(r.tecnica):
        m = Mudanca(tecnica, cfg).ajusta(X, dz, partes_por_regiao(regioes, 5, SEMENTE))
        (HIPERPARAMETROS / f"{alvo}__{r.tecnica}__{tecnica}.txt").write_text(str(m.params), encoding="utf-8")
        encadeado = m.preve_ano_a_ano(alvo, cols, CENSO_2022, SATELITE, ANOS, z22)
        por_tecnica.append({("âncora", t): m.preve(de_2022[t]) for t in ANOS}
                           | {("encadeado", t): encadeado[t] for t in ANOS})
    z = {k: np.mean([x[k] for x in por_tecnica], axis=0) for k in por_tecnica[0]}

    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=SEMENTE, n_jobs=1)
    rf.fit(np.nan_to_num(X), dz)
    pesos = rf.feature_importances_ / rf.feature_importances_.max()
    distancia = {("âncora", t): indice_de_distancia(X, regioes, de_2022[t].X, pesos) for t in ANOS}
    z_anterior = z22
    for t in ANOS:
        passo = prepara_passo(alvo, cols, CENSO_2022, SATELITE, t - 1, t, escala_do_par(original(z_anterior, alvo), alvo))
        distancia[("encadeado", t)] = indice_de_distancia(X, regioes, passo.X, pesos)
        z_anterior = z[("encadeado", t)]
    return z, distancia


def quantil_por_porte(erros, porte):
    return pd.Series(erros).groupby(porte).quantile(0.8)


def base_dos_intervalos(alvo, tecnica, validacao, teste, ano_a_ano, porte_de):
    """Para cada jeito: (quantil do erro por porte, anos a que ele se refere, de onde saiu). E a cobertura do intervalo
    da âncora no teste de 2022, em %, antes de trocar a base."""
    def do_modelo(tabela):
        d = tabela[(tabela.alvo == alvo) & (tabela.tecnica == tecnica)].set_index("cod_ibge").reindex(p2.cod_ibge)
        assert d.iloc[:, 0].notna().all() and len(d) == N_MUNICIPIOS, (alvo, tecnica)
        return d

    porte = porte_de(p2.cod_ibge)
    v, t, e = do_modelo(validacao), do_modelo(teste), do_modelo(ano_a_ano)
    q_val = quantil_por_porte(erro_na_escala(v.y1.to_numpy(), v.p1.to_numpy(), alvo), porte)
    ancora = (q_val, 10, "validação do treino (10 anos)")
    erro_teste = erro_na_escala(t.y1.to_numpy(), t.p_frente.to_numpy(), alvo)
    cobertura = (erro_teste <= pd.Series(porte).map(q_val).to_numpy() * np.sqrt(12 / 10)).mean() * 100
    if not 75 <= cobertura <= 85:
        ancora = (quantil_por_porte(erro_teste, porte), 12, "resíduos do teste (12 anos), recalibrado")
    erro_encadeado = erro_na_escala(e.y2022.to_numpy(), e.p_encadeado.to_numpy(), alvo)
    encadeado = (quantil_por_porte(erro_encadeado, porte), 12, "erros do encadeado no backtest 2011–2022 (período de teste)")
    return {"âncora": ancora, "encadeado": encadeado}, cobertura


if __name__ == "__main__":
    escolhas = le_resultado(VALIDACAO / "escolhas_validacao.csv", "registra_escolha.py")
    validacao = le_resultado(VALIDACAO / "validacao_previsoes.csv", "validacao.py")
    teste = le_resultado(TESTE / "teste_previsoes.csv", "teste.py")
    ano_a_ano = le_resultado(TESTE / "ano_a_ano_previsoes.csv", "ano_a_ano.py")
    censo = pd.read_csv(TRATADOS / "alvos_censo.csv")
    censo22 = censo[censo.ano == 2022].set_index("cod_ibge")
    pop10 = censo[censo.ano == 2010].set_index("cod_ibge").populacao
    tercos = [-np.inf, pop10.quantile(1 / 3), pop10.quantile(2 / 3), np.inf]

    def porte_de(codigos):
        """Terço de população em 2010 de cada município: 0, 1 ou 2."""
        return pd.cut(codigos.map(pop10), tercos, labels=False).to_numpy()

    porte = porte_de(p2.cod_ibge)
    saida = Parallel(n_jobs=N_JOBS, batch_size=1)(delayed(estima)(r) for r in escolhas.itertuples())
    linhas, cobertura = [], []
    for r, (z, distancia) in zip(escolhas.itertuples(), saida):
        bases, cob = base_dos_intervalos(r.alvo, r.tecnica, validacao, teste, ano_a_ano, porte_de)
        cobertura.append({"alvo": r.alvo, "tecnica": r.tecnica, "cobertura_teste": cob,
                          "intervalo_ancora": bases["âncora"][2], "intervalo_encadeado": bases["encadeado"][2]})
        for (jeito, t), zt in z.items():
            h = t - 2022
            q, anos_do_erro, origem = bases[jeito]
            lo, hi = intervalo(zt, pd.Series(porte).map(q).to_numpy() * np.sqrt(h / anos_do_erro), r.alvo)
            dist, limiar = distancia[(jeito, t)]
            linhas.append(pd.DataFrame({"alvo": r.alvo, "tecnica": r.tecnica, "jeito": jeito, "ano": t, "h": h,
                                        "cod_ibge": p2.cod_ibge, "nome": p2.nome, "no_recorte": p2.no_recorte,
                                        "valor": original(zt, r.alvo), "lo80": lo, "hi80": hi,
                                        "censo_2022": censo22[r.alvo].reindex(p2.cod_ibge).to_numpy(),
                                        "indice_distancia": dist, "fora_do_dominio": dist > limiar,
                                        "origem_intervalo": origem, "ciclo": r.ciclo}))
    est = pd.concat(linhas, ignore_index=True)
    assert est[["valor", "lo80", "hi80"]].notna().all().all(), "estimativa vazia"
    assert ((est.lo80 <= est.valor + 1e-9) & (est.hi80 >= est.valor - 1e-9)).all(), "valor fora do próprio intervalo"
    est.to_csv(ESTIMATIVAS / "estimativas_municipios.csv", index=False)
    pd.DataFrame(cobertura).to_csv(ESTIMATIVAS / "cobertura.csv", index=False)

    resumo = []
    for (alvo, tecnica, jeito, ano), d in est.groupby(["alvo", "tecnica", "jeito", "ano"]):
        w = censo22[PESO[alvo]].reindex(d.cod_ibge).to_numpy()
        resumo.append({"alvo": alvo, "tecnica": tecnica, "jeito": jeito, "ano": ano,
                       "censo_2022_media": np.average(d.censo_2022, weights=w),
                       "estimativa_media": np.average(d.valor, weights=w),
                       "lo80_mediana": np.median(d.lo80), "hi80_mediana": np.median(d.hi80),
                       "largura80_mediana": np.median(d.hi80 - d.lo80),
                       "pct_fora_do_dominio": d.fora_do_dominio.mean() * 100})
    resumo = pd.DataFrame(resumo)
    resumo.to_csv(ESTIMATIVAS / "resumo_medias.csv", index=False)
    print(resumo[resumo.ano == 2025].round(3).to_string(index=False))
