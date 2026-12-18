"""Registra, antes do teste, o erro de validação e a configuração de cada indicador e técnica.

A configuração é a mesma em todos e nenhuma técnica é escolhida entre as outras: todas seguem para o teste e para as
estimativas, que leem esta tabela. O rodar_tudo.py grava ao lado o SHA-256 dela, e o teste.py só roda se ele conferir.

Lê: validacao_erros.csv e configuracao.json, de resultados/6_estimacao/validacao/ (nunca o par de teste).
Grava: resultados/6_estimacao/validacao/escolhas_validacao.csv.

Uso: python -X utf8 src/6_estimacao/registra_escolha.py  (cerca de 10 segundos)
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import VALIDACAO                          # noqa: E402
from definicoes import checa_entradas, checa_so_treino    # noqa: E402

checa_so_treino(__file__)

if __name__ == "__main__":
    erros = pd.read_csv(VALIDACAO / "validacao_erros.csv")
    configuracoes = json.loads((VALIDACAO / "configuracao.json").read_text(encoding="utf-8"))
    assert not erros.duplicated(["alvo", "tecnica"]).any(), "validacao_erros.csv com indicador × técnica repetido"
    linhas = []
    for r in erros.itertuples():
        cfg = configuracoes[r.ciclo]
        checa_entradas(cfg["conjuntos"][r.conjunto])
        linhas.append({"alvo": r.alvo, "tecnica": r.tecnica, "ciclo": r.ciclo, "conjunto": r.conjunto, "mae_cv": r.mae_cv,
                       "mae_pct_cv": r.mae_pct_cv, "hab_convergencia_cv": r.hab_convergencia,
                       "estrutura": cfg["estrutura"], "transf": cfg["transf"],
                       "config": json.dumps(cfg, ensure_ascii=False)})
    tabela = pd.DataFrame(linhas)
    tabela.to_csv(VALIDACAO / "escolhas_validacao.csv", index=False)
    print(tabela[["alvo", "tecnica", "mae_cv", "hab_convergencia_cv"]].round(3).to_string(index=False))
