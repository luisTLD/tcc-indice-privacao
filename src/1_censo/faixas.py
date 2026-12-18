"""A porcentagem de pobres a partir de uma tabela de pessoas por faixa de rendimento.

Importado por indicadores.py; sozinho não lê nem grava nada.
"""
import numpy as np
import pandas as pd


def interp_cdf(cont, limites, z, sem_rend=None):
    """% de pessoas com renda per capita <= z, por interpolação linear da distribuição acumulada entre os limites das
    classes. cont: municípios x classes em ordem crescente (a última é a classe aberta do topo); limites: limite
    superior de cada classe fechada, em R$; sem_rend: pessoas sem rendimento (None = ficam de fora, como no Atlas)."""
    assert len(limites) == cont.shape[1] - 1 and z <= limites[-1]
    tot = cont.sum(axis=1) + (0 if sem_rend is None else sem_rend)
    f0 = 0 if sem_rend is None else sem_rend / tot
    F = cont.iloc[:, :-1].cumsum(axis=1).div(tot, axis=0).add(f0, axis=0)
    x = np.r_[0.0, limites]
    F = np.column_stack([np.zeros(len(cont)) + f0, F.values])
    return pd.Series([100 * np.interp(z, x, f) for f in F], index=cont.index)
