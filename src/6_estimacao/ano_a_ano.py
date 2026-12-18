"""Compara dois jeitos de chegar a 2022 a partir do Censo de 2010, com o modelo treinado no par 2000 a 2010.

Âncora: um passo só, de 2010 a 2022, com o satélite de 2010 e 2022 (a mesma previsão do teste).
Encadeado: um ano por vez, de 2011 a 2022; o nível do próprio indicador é a estimativa do ano anterior e os outros
indicadores do Censo ficam nos valores de 2010.
Os dois são comparados com o Censo de 2022, e a média de Minas Gerais é guardada ano a ano.

Lê: par_2000_2010.csv, par_2010_2022.csv e anual_desde_2010.csv (dados/tratados/estimacao/), alvos_censo.csv
(dados/tratados/) e resultados/6_estimacao/validacao/escolhas_validacao.csv.
Grava em resultados/6_estimacao/teste/: ano_a_ano_erros.csv, ano_a_ano_previsoes.csv (por município) e
ano_a_ano_trajetoria.csv (média de Minas Gerais por ano).

Uso: python -X utf8 src/6_estimacao/ano_a_ano.py  (cerca de 10 minutos)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import BASES, N_JOBS, SEMENTE, TESTE, TRATADOS, VALIDACAO    # noqa: E402
from definicoes import ALVOS, PESO, checa_entradas, partes_por_regiao, tecnicas_de    # noqa: E402
from motor import Mudanca, original, prepara, prepara_passo    # noqa: E402

ANOS = range(2011, 2023)
p1, p2 = pd.read_csv(BASES / "par_2000_2010.csv"), pd.read_csv(BASES / "par_2010_2022.csv")
anual = pd.read_csv(BASES / "anual_desde_2010.csv")
SATELITE = {t: anual[anual.ano == t].set_index("cod_ibge").reindex(p2.cod_ibge) for t in range(2010, 2023)}


def preve_dos_dois_jeitos(r):
    """Para uma linha da escolha da validação (indicador e técnica), devolve a âncora de 2022 e o encadeado de cada
    ano, na unidade do indicador."""
    cfg = json.loads(r.config)
    cols = cfg["conjuntos"][r.conjunto]
    checa_entradas(cols)
    ancora, encadeado = [], []
    for tecnica in tecnicas_de(r.tecnica):
        treino = prepara(r.alvo, cols, p1)
        m = Mudanca(tecnica, cfg).ajusta(treino.X, treino.dz, partes_por_regiao(p1.cod_imediata, 5, SEMENTE))
        # o contexto (C__) do par de 2010 a 2022 é o Censo de 2010
        d = prepara_passo(r.alvo, cols, p2, SATELITE, 2010, 2022, p2[f"y0__{r.alvo}"].to_numpy())
        ancora.append(m.preve(d))
        encadeado.append(m.preve_ano_a_ano(r.alvo, cols, p2, SATELITE, ANOS, d.z0))
    return (original(np.mean(ancora, axis=0), r.alvo),
            {t: original(np.mean([e[t] for e in encadeado], axis=0), r.alvo) for t in ANOS})


if __name__ == "__main__":
    TESTE.mkdir(parents=True, exist_ok=True)
    escolhas = pd.read_csv(VALIDACAO / "escolhas_validacao.csv")
    censo = pd.read_csv(TRATADOS / "alvos_censo.csv")
    censo22 = censo[censo.ano == 2022].set_index("cod_ibge").reindex(p2.cod_ibge)
    saida = Parallel(n_jobs=N_JOBS, batch_size=1)(delayed(preve_dos_dois_jeitos)(r) for r in escolhas.itertuples())

    erros, previsoes, trajetoria = [], [], []
    for r, (ancora, encadeado) in zip(escolhas.itertuples(), saida):
        rotulos, renda = {"alvo": r.alvo, "tecnica": r.tecnica}, ALVOS[r.alvo][1] == "log"
        y22, y10 = censo22[r.alvo].to_numpy(), p2[f"y0__{r.alvo}"].to_numpy()
        y10 = np.exp(y10) if renda else y10
        p22 = encadeado[2022]
        linha = {**rotulos, "mae_ancora_2022": np.abs(ancora - y22).mean(), "mae_encadeado_2022": np.abs(p22 - y22).mean()}
        linha["encadeado_sobre_ancora"] = linha["mae_encadeado_2022"] / linha["mae_ancora_2022"] - 1
        if renda:
            linha["mae_pct_ancora_2022"] = np.abs(np.log(ancora) - np.log(y22)).mean() * 100
            linha["mae_pct_encadeado_2022"] = np.abs(np.log(p22) - np.log(y22)).mean() * 100
        erros.append(linha)
        previsoes.append(pd.DataFrame({**rotulos, "cod_ibge": p2.cod_ibge, "no_recorte": p2.no_recorte, "y2010": y10,
                                       "y2022": y22, "p_ancora": ancora, "p_encadeado": p22}))
        w = censo22[PESO[r.alvo]].to_numpy()
        trajetoria += [{**rotulos, "ano": t, "encadeado_media": np.average(encadeado[t], weights=w)} for t in ANOS]
        trajetoria.append({**rotulos, "ano": 2022, "ancora_media": np.average(ancora, weights=w),
                           "censo_2022_media": np.average(y22, weights=w), "censo_2010_media": np.average(y10, weights=w)})
    erros = pd.DataFrame(erros)
    erros.to_csv(TESTE / "ano_a_ano_erros.csv", index=False)
    pd.concat(previsoes).to_csv(TESTE / "ano_a_ano_previsoes.csv", index=False)
    pd.DataFrame(trajetoria).to_csv(TESTE / "ano_a_ano_trajetoria.csv", index=False)
    print(erros.round(3).to_string(index=False))
