"""Validação cruzada do modelo, de 2000 a 2010, só com o par de treino.

Para cada indicador e técnica, os 853 municípios são divididos em 5 partes com regiões imediatas inteiras. Cada parte
é prevista (o Censo de 2010 a partir do de 2000) por um modelo treinado nas outras quatro; os hiperparâmetros são
escolhidos só dentro dessas quatro, com 3 partes internas. A média das três técnicas é calculada na escala do modelo.
As regras simples (regras_simples.py) são ajustadas nas mesmas partes.

Lê: dados/tratados/estimacao/par_2000_2010.csv (nunca o par de teste; checa_so_treino confere).
Grava em resultados/6_estimacao/validacao/: configuracao.json (a configuração usada), validacao_erros.csv (erro de
cada indicador e técnica e habilidade sobre cada regra), validacao_previsoes.csv (por município) e
validacao_hiperparametros.csv (os escolhidos em cada parte).

Uso: python -X utf8 src/6_estimacao/validacao.py  (cerca de 10 minutos)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import BASES, N_JOBS, SEMENTE, VALIDACAO  # noqa: E402
from configuracao import CICLO, CONFIGURACAO, CONJUNTO    # noqa: E402
from definicoes import (ALVOS, MEDIA_DAS_3, REGRAS, TECNICAS, checa_entradas, checa_par, checa_so_treino,  # noqa: E402
                        mede_erros, partes_por_regiao, tecnicas_de)
from motor import Mudanca, original, prepara          # noqa: E402
from regras_simples import regras_na_validacao        # noqa: E402

checa_so_treino(__file__)
ENTRADAS = CONFIGURACAO["conjuntos"][CONJUNTO]
par = pd.read_csv(BASES / "par_2000_2010.csv")
checa_par(par, 10)
partes = partes_por_regiao(par.cod_imediata, 5, SEMENTE)


def preve_parte(alvo, tecnica, k, cols=ENTRADAS, cfg=CONFIGURACAO, par=par):
    """Escolhe e ajusta o modelo sem a parte k e prevê a parte k. Devolve as linhas da parte, a previsão (escala do
    modelo) e os hiperparâmetros."""
    treino, fora = partes[k]
    d = prepara(alvo, cols, par)
    internas = partes_por_regiao(par.cod_imediata.iloc[treino], 3, SEMENTE + 1 + k)
    m = Mudanca(tecnica, cfg).ajusta(d.X[treino], d.dz[treino], internas)
    return fora, m.preve(d, fora), m.params


def linha_de_erros(alvo, y0, y1, p, regras):
    e = mede_erros(alvo, y0, y1, p)
    linha = {"mae_cv": e["mae"], "mae_cv_mg": e["mae"], "r2_nivel": e["r2_nivel"], "r2_mudanca": e["r2_mudanca"],
             "mae_pct_cv": e["mae_pct"]}
    for regra, pr in regras.items():
        linha[f"mae_{REGRAS[regra]}"] = np.abs(pr - y1).mean()
        linha[f"hab_{REGRAS[regra]}"] = 1 - linha["mae_cv"] / linha[f"mae_{REGRAS[regra]}"]
    return linha


if __name__ == "__main__":
    checa_entradas(ENTRADAS)
    VALIDACAO.mkdir(parents=True, exist_ok=True)
    inicio = time.strftime("%Y-%m-%d %H:%M")
    (VALIDACAO / "configuracao.json").write_text(json.dumps({CICLO: CONFIGURACAO}, ensure_ascii=False, indent=1),
                                                 encoding="utf-8")
    tarefas = [(a, t, k) for a in ALVOS for t in TECNICAS for k in range(len(partes))]
    saida = Parallel(n_jobs=N_JOBS, batch_size=1)(delayed(preve_parte)(*t) for t in tarefas)

    z = {}                                             # (indicador, técnica) -> previsão dos 853, na escala do modelo
    for (alvo, tecnica, _), (fora, zp, _) in zip(tarefas, saida):
        z.setdefault((alvo, tecnica), np.full(len(par), np.nan))[fora] = zp
    pd.DataFrame([{"alvo": a, "tecnica": t, "conjunto": CONJUNTO, "parte_externa": k, "hiperparametros": str(params)}
                  for (a, t, k), (_, _, params) in zip(tarefas, saida)]
                 ).to_csv(VALIDACAO / "validacao_hiperparametros.csv", index=False)

    erros, previsoes = [], []
    for alvo in ALVOS:
        y0, y1, regras = regras_na_validacao(alvo, par, partes)
        for tecnica in [*TECNICAS, MEDIA_DAS_3]:
            p = original(np.mean([z[(alvo, t)] for t in tecnicas_de(tecnica)], axis=0), alvo)
            rotulos = {"ciclo": CICLO, "alvo": alvo, "tecnica": tecnica, "conjunto": CONJUNTO}
            erros.append({"data": inicio, **rotulos, "n_vars": len(ENTRADAS), "estrutura": CONFIGURACAO["estrutura"],
                          "transf": CONFIGURACAO["transf"], **linha_de_erros(alvo, y0, y1, p, regras)})
            previsoes.append(pd.DataFrame({**rotulos, "cod_ibge": par.cod_ibge, "no_recorte": par.no_recorte,
                                           "y0": y0, "y1": y1, "p1": p}))
    erros = pd.DataFrame(erros)
    erros.to_csv(VALIDACAO / "validacao_erros.csv", index=False)
    pd.concat(previsoes).to_csv(VALIDACAO / "validacao_previsoes.csv", index=False)
    print(erros[["alvo", "tecnica", "mae_cv", "hab_convergencia", "hab_tendencia_regional"]].round(3).to_string(index=False))
