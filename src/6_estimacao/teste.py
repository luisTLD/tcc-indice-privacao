"""Teste do modelo, de 2010 a 2022: treina com o par 2000 a 2010 e prevê o Censo de 2022 a partir do de 2010.

Para cada indicador e técnica, os hiperparâmetros são escolhidos só no par de treino, com 5 partes de regiões
imediatas inteiras. O resultado de cada técnica fica separado, sem escolher uma. As regras simples são ajustadas no
mesmo par de treino. A habilidade sobre cada regra tem intervalo de 95% por reamostragem de regiões imediatas inteiras.

Lê: par_2000_2010.csv e par_2010_2022.csv (dados/tratados/estimacao/) e
resultados/6_estimacao/validacao/escolhas_validacao.csv, que não pode ter mudado desde o registro
(escolhas_validacao.sha256, gravado pelo rodar_tudo.py). Sem o registro, para.
Grava em resultados/6_estimacao/teste/: teste_erros.csv (por indicador e técnica) e teste_previsoes.csv (por
município).

Uso: python -X utf8 src/6_estimacao/teste.py  (cerca de 10 minutos)
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import BASES, N_JOBS, SEMENTE, TESTE, VALIDACAO    # noqa: E402
from definicoes import (REGRAS, checa_entradas, checa_par, habilidade_boot, mede_erros, partes_por_regiao,  # noqa: E402
                        tecnicas_de)
from motor import Mudanca, original, prepara          # noqa: E402
from regras_simples import regras_no_teste            # noqa: E402

p1, p2 = pd.read_csv(BASES / "par_2000_2010.csv"), pd.read_csv(BASES / "par_2010_2022.csv")
checa_par(p1, 10)
checa_par(p2, 12)


def confere_registro():
    """A tabela da validação tem de ser a que foi registrada antes do teste. Sem o registro, para."""
    tabela = VALIDACAO / "escolhas_validacao.csv"
    registro = tabela.with_suffix(".sha256")
    if not registro.exists():
        sys.exit(f"Falta o {registro.name}, o registro da tabela da validação. O teste não abre sem ele. Na raiz, rode:\n"
                 "    python -X utf8 rodar_tudo.py --de registra_escolha.py\n"
                 "Isso grava a tabela e o registro e segue para o teste.")
    agora = hashlib.sha256(tabela.read_bytes()).hexdigest()
    registrado = registro.read_text(encoding="utf-8").splitlines()[-1].split()[0]    # a última linha é a que vale
    assert agora == registrado, f"{tabela.name} mudou depois de registrada ({agora} × {registrado}): o teste não abre"
    print(f"SHA-256 de {tabela.name} confere com o registrado antes do teste: {agora}")


def treina_e_preve(alvo, tecnica, cfg, cols, treino=p1, teste=p2):
    """Treina no par `treino` inteiro e prevê o fim do par `teste`. Devolve a previsão (escala do modelo) e os
    hiperparâmetros."""
    a, b = prepara(alvo, cols, treino), prepara(alvo, cols, teste)
    m = Mudanca(tecnica, cfg).ajusta(a.X, a.dz, partes_por_regiao(treino.cod_imediata, 5, SEMENTE))
    return m.preve(b), m.params


def linha_de_erros(alvo, y0, y1, p, regras):
    linha = {f"teste_{k}": v for k, v in mede_erros(alvo, y0, y1, p).items()}
    for regra, pr in regras.items():
        linha[f"teste_mae_{REGRAS[regra]}"] = np.abs(pr - y1).mean()
        hab, lo, hi = habilidade_boot(y1, p, pr, p2.cod_imediata)
        linha |= {f"teste_hab_{REGRAS[regra]}": hab, f"teste_hab_{REGRAS[regra]}_lo95": lo,
                  f"teste_hab_{REGRAS[regra]}_hi95": hi}
    return linha


def testa(r):
    """Para uma linha da escolha da validação (indicador e técnica), devolve a linha de erros e as previsões dos 853
    municípios."""
    cfg = json.loads(r.config)
    cols = cfg["conjuntos"][r.conjunto]
    checa_entradas(cols)
    z, params = zip(*[treina_e_preve(r.alvo, t, cfg, cols) for t in tecnicas_de(r.tecnica)])
    p = original(np.mean(z, axis=0), r.alvo)
    y0, y1, regras = regras_no_teste(r.alvo, p1, p2)
    erros = {"alvo": r.alvo, "tecnica": r.tecnica, "ciclo": r.ciclo, "estrutura": cfg["estrutura"],
             "transf": cfg["transf"], "mae_cv": r.mae_cv,
             "hiperparametros_teste": " | ".join(f"{t}: {x}" for t, x in zip(tecnicas_de(r.tecnica), params)),
             **linha_de_erros(r.alvo, y0, y1, p, regras)}
    previsoes = pd.DataFrame({"alvo": r.alvo, "tecnica": r.tecnica, "cod_ibge": p2.cod_ibge, "no_recorte": p2.no_recorte,
                              "cod_imediata": p2.cod_imediata, "y0": y0, "y1": y1, "p_frente": p,
                              **{f"p_{REGRAS[regra]}": v for regra, v in regras.items()}})
    return erros, previsoes


if __name__ == "__main__":
    confere_registro()
    TESTE.mkdir(parents=True, exist_ok=True)
    escolhas = pd.read_csv(VALIDACAO / "escolhas_validacao.csv")
    erros, previsoes = zip(*Parallel(n_jobs=N_JOBS, batch_size=1)(delayed(testa)(r) for r in escolhas.itertuples()))
    erros = pd.DataFrame(erros)
    erros.to_csv(TESTE / "teste_erros.csv", index=False)
    pd.concat(previsoes).to_csv(TESTE / "teste_previsoes.csv", index=False)
    print(erros[["alvo", "tecnica", "mae_cv", "teste_mae", "teste_hab_convergencia"]].round(3).to_string(index=False))
