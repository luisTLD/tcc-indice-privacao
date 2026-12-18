"""Quantos treinos do SVM polinomial param no limite de iterações antes de convergir, e se isso muda o teste.

Refaz os treinos do SVM no teste de 2010 a 2022, com as 21 entradas (completo) e sem as de satélite (sem_satelite),
com o limite do modelo (definicoes.py) e com um limite VEZES vezes maior. São 61 treinos por indicador: 12
combinações em 5 partes e o ajuste final. A média das três técnicas treina o mesmo SVM outra vez; aqui ele conta uma
vez só. As contas são as do sem_satelite.py e só o limite muda. Nada do modelo muda por causa deste programa.

Para com erro se o erro de algum indicador, com qualquer dos dois limites, não for o gravado: assim se confirma que o
limite não muda os resultados do teste.

Lê: o mesmo que o sem_satelite.py, mais resultados/6_estimacao/sem_satelite/sem_satelite_previsoes.csv.
Grava: resultados/6_estimacao/conferencias/svm_iteracoes.csv.

Uso: python -X utf8 src/6_estimacao/svm_iteracoes.py  (menos de 1 minuto)
"""
import contextlib
import sys
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
import definicoes                                     # noqa: E402
from config import CONFERENCIAS, N_JOBS, SEM_SATELITE    # noqa: E402
from motor import original                            # noqa: E402
from sem_satelite import confere_igual, p2, tarefa    # noqa: E402

TECNICA = "SVM poli"
VARIANTES = {"completo": "p_completo", "sem_satelite": "p_sem_satelite"}       # variante -> coluna das previsões gravadas
VEZES = 10


def limite_do_modelo():
    return definicoes.nova_tecnica(TECNICA, {}).regressor["m"].max_iter


@contextlib.contextmanager
def conta_iteracoes(limite):
    """Enquanto vale, todo SVM criado pelo definicoes.py treina com este limite e anota na lista devolvida um par por
    treino: as iterações feitas e se parou no limite."""
    treinos = []

    class SVRContado(SVR):
        def fit(self, X, y, sample_weight=None):
            self.max_iter = limite
            super().fit(X, y, sample_weight)
            treinos.append((int(self.n_iter_), self.fit_status_ != 0))
            return self

    with mock.patch.object(definicoes, "SVR", SVRContado), warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)                    # quem para no limite é contado, sem aviso
        yield treinos


def treina(alvo, variante, limite):
    """A previsão de 2022, na unidade do indicador, e os treinos feitos para chegar a ela."""
    with conta_iteracoes(limite) as treinos:
        z = tarefa(alvo, variante, TECNICA, "teste")[1]
    return original(z, alvo), treinos


if __name__ == "__main__":
    publicado = definicoes.le_resultado(SEM_SATELITE / "sem_satelite_previsoes.csv", "sem_satelite_previsoes.py")
    publicado = publicado[(publicado.tecnica == TECNICA) & (publicado.periodo == "teste")].set_index(["alvo", "cod_ibge"])
    limite = limite_do_modelo()
    casos = [(a, v, n) for n in (limite, VEZES * limite) for v in VARIANTES for a in definicoes.ALVOS]
    saida = Parallel(n_jobs=N_JOBS, batch_size=1)(delayed(treina)(*c) for c in casos)
    linhas = []
    for (alvo, variante, n), (previsto, treinos) in zip(casos, saida):
        d = publicado.loc[alvo].reindex(p2.cod_ibge)
        confere_igual(np.abs(previsto - d.y1).mean(), np.abs(d[VARIANTES[variante]] - d.y1).mean(), alvo, variante, n)
        linhas += [{"variante": variante, "limite_de_iteracoes": n, "iteracoes": i, "parou": parou} for i, parou in treinos]
    tabela = pd.DataFrame(linhas).groupby(["variante", "limite_de_iteracoes"], sort=False).agg(
        treinos=("parou", "size"), pararam_no_limite=("parou", "sum"), maior_numero_de_iteracoes=("iteracoes", "max"))
    CONFERENCIAS.mkdir(parents=True, exist_ok=True)
    tabela.reset_index().to_csv(CONFERENCIAS / "svm_iteracoes.csv", index=False)
    print("com os dois limites, os erros do SVM no teste são os publicados (diferença menor que 1e-6)")
    print(tabela.to_string())
