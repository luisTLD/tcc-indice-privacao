"""O que cada grupo de entradas acrescenta ao modelo: refaz a validação e o teste com entradas a menos.

Quatro variantes, para cada indicador e técnica (e a média das três):
- completo: as 21 entradas (tem de reproduzir os erros da validação e do teste);
- sem_satelite: sem a luz noturna e sem o MapBiomas; fica o Censo de partida;
- sem_contexto_censo: sem os outros indicadores do Censo; ficam o nível do próprio indicador e o satélite;
- satelite_embaralhado: as colunas de satélite trocadas de município por sorteio (a mesma troca para todas), o que
  mantém a distribuição e quebra a ligação com o município.
Junto vai a regra da convergência, que usa só o nível do próprio indicador. As contas são as da validacao.py e do
teste.py. É uma análise à parte: nada do modelo muda por causa dela.

Lê: o mesmo que a validacao.py e o teste.py, mais validacao/escolhas_validacao.csv e teste/teste_erros.csv (para
conferir a variante completa).
Grava: resultados/6_estimacao/sem_satelite/erros_por_entradas.csv.

Uso: python -X utf8 src/6_estimacao/sem_satelite.py  (cerca de 33 minutos)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import N_JOBS, SEM_SATELITE, SEMENTE, TESTE, VALIDACAO    # noqa: E402
from definicoes import ALVOS, MEDIA_DAS_3, TECNICAS, checa_entradas, le_resultado, tecnicas_de    # noqa: E402
from motor import original                             # noqa: E402
from regras_simples import regras_na_validacao, regras_no_teste    # noqa: E402
from teste import p1, p2, treina_e_preve              # noqa: E402
from validacao import partes, preve_parte             # noqa: E402

VARIANTES = ["completo", "sem_satelite", "sem_contexto_censo", "satelite_embaralhado"]
escolhas = le_resultado(VALIDACAO / "escolhas_validacao.csv", "registra_escolha.py").set_index(["alvo", "tecnica"])


def configuracao_da_variante(alvo, tecnica, variante):
    """A configuração do modelo e a lista de entradas da variante."""
    r = escolhas.loc[(alvo, tecnica)]
    cfg = json.loads(r.config)
    cols = cfg["conjuntos"][r.conjunto]
    if variante == "sem_satelite":
        cols = [c for c in cols if c.startswith("C__")]
    elif variante == "sem_contexto_censo":
        cols = [c for c in cols if not c.startswith("C__") or c in ("C__alvo", f"C__{alvo}")]
    checa_entradas(cols)
    return cfg, cols


def embaralha_satelite(df, cols, semente):
    """As colunas de satélite trocadas de linha, todas pela mesma permutação."""
    d = df.copy()
    sat = [c for c in cols if not c.startswith("C__")]
    d[sat] = d[sat].to_numpy()[np.random.default_rng(semente).permutation(len(d))]
    return d


def tarefa(alvo, variante, tecnica, k):
    """k = 0 a 4: prevê a parte k da validação; k = "teste": treina no par de 2000 a 2010 e prevê 2022.
    Devolve as linhas previstas e a previsão, na escala do modelo."""
    cfg, cols = configuracao_da_variante(alvo, tecnica, variante)
    embaralha = variante == "satelite_embaralhado"
    treino = embaralha_satelite(p1, cols, SEMENTE) if embaralha else p1
    if k == "teste":
        teste = embaralha_satelite(p2, cols, SEMENTE + 7) if embaralha else p2
        return slice(None), treina_e_preve(alvo, tecnica, cfg, cols, treino, teste)[0]
    fora, z, _ = preve_parte(alvo, tecnica, k, cols, cfg, treino)
    return fora, z


def preve_variantes(variantes):
    """{(período, indicador, variante, técnica): previsão dos 853 municípios, na escala do modelo}."""
    tarefas = [(a, v, t, k) for a in ALVOS for v in variantes for t in TECNICAS for k in [*range(len(partes)), "teste"]]
    print(f"{len(tarefas)} tarefas", flush=True)
    saida = Parallel(n_jobs=N_JOBS, batch_size=1)(delayed(tarefa)(*x) for x in tarefas)
    z = {}
    for (a, v, t, k), (linhas, previsto) in zip(tarefas, saida):
        periodo = "teste" if k == "teste" else "validação"
        z.setdefault((periodo, a, v, t), np.full(len(p1), np.nan))[linhas] = previsto
    return z


def na_unidade(z, periodo, alvo, variante, tecnica):
    """A previsão de uma técnica (ou da média das três) na unidade do indicador."""
    return original(np.mean([z[(periodo, alvo, variante, t)] for t in tecnicas_de(tecnica)], axis=0), alvo)


def confere_igual(a, b, *onde):
    assert abs(a - b) < 1e-6 * max(1, abs(b)), (*onde, a, b)


if __name__ == "__main__":
    erros_teste = le_resultado(TESTE / "teste_erros.csv", "teste.py").set_index(["alvo", "tecnica"])
    SEM_SATELITE.mkdir(parents=True, exist_ok=True)
    z = preve_variantes(VARIANTES)
    linhas = []
    for alvo in ALVOS:
        _, y_val, regras_val = regras_na_validacao(alvo, p1, partes)
        _, y_tes, regras_tes = regras_no_teste(alvo, p1, p2)
        conv_val = np.abs(regras_val["Convergência"] - y_val).mean()
        conv_tes = np.abs(regras_tes["Convergência"] - y_tes).mean()
        for tecnica in [*TECNICAS, MEDIA_DAS_3]:
            for variante in VARIANTES:
                e_val = np.abs(na_unidade(z, "validação", alvo, variante, tecnica) - y_val).mean()
                e_tes = np.abs(na_unidade(z, "teste", alvo, variante, tecnica) - y_tes).mean()
                linhas.append({"alvo": alvo, "tecnica": tecnica, "variante": variante,
                               "n_colunas": len(configuracao_da_variante(alvo, tecnica, variante)[1]),
                               "validacao_mae": e_val, "validacao_hab_convergencia": 1 - e_val / conv_val,
                               "teste_mae": e_tes, "teste_hab_convergencia": 1 - e_tes / conv_tes})
                if variante == "completo":
                    confere_igual(e_val, escolhas.loc[(alvo, tecnica)].mae_cv, alvo, tecnica, "validação")
                    confere_igual(e_tes, erros_teste.loc[(alvo, tecnica)].teste_mae, alvo, tecnica, "teste")
        linhas.append({"alvo": alvo, "tecnica": "—", "variante": "convergencia", "n_colunas": 1,
                       "validacao_mae": conv_val, "validacao_hab_convergencia": 0.0, "teste_mae": conv_tes,
                       "teste_hab_convergencia": 0.0})
    tabela = pd.DataFrame(linhas)
    tabela.to_csv(SEM_SATELITE / "erros_por_entradas.csv", index=False)
    print("a variante completa reproduz os erros da validação e do teste (diferença menor que 1e-6)")
    print(tabela.round(4).to_string(index=False))
