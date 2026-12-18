"""Ordenação dos municípios pelo TOPSIS e comparação com o índice de privação de pesos iguais, nos três Censos.

Critérios e pesos: as 6 privações do índice, com os pesos iguais entre as dimensões (src/comum/indices.py, onde está
também a conta do TOPSIS). Nota 0 = melhor situação, 1 = pior.
Referência (divisor, ideal e anti-ideal): os 3 Censos juntos, fixa, para as notas dos três anos serem comparáveis.
Lê dados/tratados/alvos_censo.csv. Grava, em resultados/3_indices/:
- topsis_concordancia.csv  índice contra TOPSIS em 2022: correlações de postos e municípios em comum nas listas dos piores
- topsis_mg.csv            a nota e o índice de Minas Gerais em cada Censo (médias ponderadas pela população)
- topsis_notas.csv         a nota de cada município nos três Censos e se ele está entre os 3 piores da região em 2022
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import RES_INDICES                                                         # noqa: E402
from indices import (ANOS, MUN, PESOS_IGUAIS, censo, compara_ordens, indice_pesos_iguais, privacoes,   # noqa: E402
                     topsis, tres_piores)

if __name__ == "__main__":
    RES_INDICES.mkdir(parents=True, exist_ok=True)
    dados = {a: censo(a) for a in ANOS}
    X = {a: privacoes(dados[a]) for a in ANOS}
    populacao = {a: dados[a].populacao.reindex(MUN.index) for a in ANOS}
    referencia = pd.concat([X[a] for a in ANOS])
    assert len(referencia) == 3 * 853 and referencia.notna().all().all()

    nota = {a: pd.Series(topsis(X[a], PESOS_IGUAIS, referencia), MUN.index) for a in ANOS}
    assert all(((n >= 0) & (n <= 1)).all() for n in nota.values())
    indice = {a: pd.Series(np.asarray(indice_pesos_iguais(dados[a].reindex(MUN.index)), float), MUN.index) for a in ANOS}
    assert np.allclose(indice[2022], X[2022].mul(PESOS_IGUAIS).sum(axis=1))    # o índice é a soma ponderada das 6 privações

    # o TOPSIS usual tira o divisor, o ideal e o anti-ideal só do conjunto que ordena: aqui, só do Censo de 2022
    nota_so_2022 = pd.Series(topsis(X[2022], PESOS_IGUAIS, X[2022]), MUN.index)
    concordancia = pd.DataFrame([
        compara_ordens("índice de privação × TOPSIS, Censo 2022", indice[2022], nota[2022]),
        compara_ordens("índice de privação × TOPSIS com a referência só do Censo 2022", indice[2022], nota_so_2022)])
    concordancia.to_csv(RES_INDICES / "topsis_concordancia.csv", index=False)

    minas = pd.DataFrame([{"ano": a, "nota_topsis_mg": float(np.average(nota[a], weights=populacao[a])),
                           "indice_privacao_mg": float(np.average(indice[a], weights=populacao[a]))} for a in ANOS])
    minas.to_csv(RES_INDICES / "topsis_mg.csv", index=False)

    piores_topsis, piores_indice = tres_piores(nota[2022]), tres_piores(indice[2022])
    pd.DataFrame({"cod_ibge": MUN.index, "municipio": MUN.nome.to_numpy(), "regiao": MUN.intermediaria.to_numpy(),
                  "topsis_2000": nota[2000].to_numpy(), "topsis_2010": nota[2010].to_numpy(),
                  "topsis_2022": nota[2022].to_numpy(), "indice_2022": indice[2022].to_numpy(),
                  "entre_os_3_piores_da_regiao_topsis_2022": [c in piores_topsis for c in MUN.index],
                  "entre_os_3_piores_da_regiao_indice_2022": [c in piores_indice for c in MUN.index]}
                 ).to_csv(RES_INDICES / "topsis_notas.csv", index=False)

    for nome, tabela in (("concordancia", concordancia), ("mg", minas)):
        print(f"\n== topsis_{nome}.csv")
        print(tabela.round(3).to_string(index=False))
