"""Previsões por município sem as 13 entradas de satélite, ao lado das do modelo completo, na validação e no teste.

Refaz as previsões da variante sem_satelite com as funções do sem_satelite.py e confere que o erro médio é o que ele
gravou.

Lê: o mesmo que o sem_satelite.py, mais validacao/validacao_previsoes.csv, teste/teste_previsoes.csv e
sem_satelite/erros_por_entradas.csv (de resultados/6_estimacao/).
Grava: resultados/6_estimacao/sem_satelite/sem_satelite_previsoes.csv.

Uso: python -X utf8 src/6_estimacao/sem_satelite_previsoes.py  (cerca de 11 minutos)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import SEM_SATELITE, TESTE, VALIDACAO     # noqa: E402
from definicoes import ALVOS, MEDIA_DAS_3, TECNICAS, le_resultado    # noqa: E402
from sem_satelite import confere_igual, na_unidade, p1, p2, preve_variantes    # noqa: E402

if __name__ == "__main__":
    # período -> (par de Censos, previsões do modelo completo, coluna da previsão, coluna do erro em erros_por_entradas)
    validacao = le_resultado(VALIDACAO / "validacao_previsoes.csv", "validacao.py")
    teste = le_resultado(TESTE / "teste_previsoes.csv", "teste.py")
    PERIODOS = {"validação": (p1, validacao, "p1", "validacao_mae"), "teste": (p2, teste, "p_frente", "teste_mae")}
    erros = le_resultado(SEM_SATELITE / "erros_por_entradas.csv", "sem_satelite.py")
    erros = erros.set_index(["alvo", "tecnica", "variante"])
    z = preve_variantes(["sem_satelite"])
    linhas = []
    for alvo in ALVOS:
        for tecnica in [*TECNICAS, MEDIA_DAS_3]:
            for periodo, (par, previsoes, coluna, coluna_erro) in PERIODOS.items():
                sem = na_unidade(z, periodo, alvo, "sem_satelite", tecnica)
                d = previsoes[(previsoes.alvo == alvo) & (previsoes.tecnica == tecnica)]
                d = d.set_index("cod_ibge").reindex(par.cod_ibge)
                completo, y0, y1 = (d[c].to_numpy(float) for c in (coluna, "y0", "y1"))
                assert not np.isnan(sem).any() and not np.isnan(completo).any(), (alvo, tecnica, periodo)
                for variante, p in (("sem_satelite", sem), ("completo", completo)):
                    confere_igual(np.abs(p - y1).mean(), erros.loc[(alvo, tecnica, variante), coluna_erro],
                                  alvo, tecnica, periodo, variante)
                linhas.append(pd.DataFrame({"alvo": alvo, "tecnica": tecnica, "periodo": periodo, "cod_ibge": par.cod_ibge,
                                            "cod_imediata": par.cod_imediata, "y0": y0, "y1": y1,
                                            "p_completo": completo, "p_sem_satelite": sem}))
    tabela = pd.concat(linhas, ignore_index=True)
    tabela.to_csv(SEM_SATELITE / "sem_satelite_previsoes.csv", index=False)
    print("os erros médios com e sem satélite reproduzem o erros_por_entradas.csv (diferença menor que 1e-6)")
    print("linhas:", len(tabela))
