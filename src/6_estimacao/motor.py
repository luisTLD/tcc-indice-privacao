"""Motor do modelo: escala, matriz de entradas, escolha dos hiperparâmetros, ajuste, previsão e intervalos.

A validação, o teste, o ano a ano, as estimativas e o modelo sem satélite usam estas mesmas funções, para que todos
façam exatamente a mesma conta. Nada aqui lê nem grava arquivo: quem chama decide quais linhas são treino e quais são
previstas.

Escala do modelo: log na renda; logit nos percentuais; o próprio valor nos moradores por domicílio.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from definicoes import ALVOS, RetaMaisTecnica, escala_do_par, grade, nova_tecnica


# ------------------------------------------------------------------ escala
def escala(y, alvo):
    """Valor observado -> escala do modelo. Nos percentuais, 0 e 100 vão para 0,5 e 99,5 antes do logit."""
    y = np.asarray(y, float)
    if ALVOS[alvo][1] == "log":
        return np.log(y)
    if ALVOS[alvo][2]:
        p = np.clip(y, 0.5, 99.5) / 100
        return np.log(p / (1 - p))
    return y


def original(z, alvo):
    """Volta da escala do modelo. Nos percentuais, a logística fica sempre entre 0 e 100, sem corte."""
    z = np.asarray(z, float)
    if ALVOS[alvo][1] == "log":
        return np.exp(z)
    if ALVOS[alvo][2]:
        return 100 / (1 + np.exp(-z))
    return z


def z_previsto(p, alvo):
    """Escala do modelo de um valor PREVISTO, sem o limite de 0,5 e 99,5: a previsão volta exatamente ao z do modelo, em
    volta do qual o intervalo é montado (o limite é só para valores observados, que podem ser 0 ou 100)."""
    if ALVOS[alvo][2]:
        q = np.clip(np.asarray(p, float), 1e-12, 100 - 1e-12) / 100
        return np.log(q / (1 - q))
    return escala(p, alvo)


def erro_na_escala(y, p, alvo):
    """|erro| na escala do modelo, base dos intervalos. O observado y passa pelo limite de 0,5 e 99,5; a previsão p, não:
    com o limite na previsão, o erro encolheria perto de 0 e de 100 e o intervalo sairia estreito demais."""
    return np.abs(escala(y, alvo) - z_previsto(p, alvo))


def intervalo(z, q, alvo):
    """Intervalo z +- q na escala do modelo, convertido de volta: nos percentuais nunca sai de 0 a 100."""
    z = np.asarray(z, float)
    return original(z - q, alvo), original(z + q, alvo)


# ------------------------------------------------------------------ entradas
def prepara(alvo, cols, df):
    """De um par de Censos (ou de linhas no mesmo formato), o que o modelo precisa:
    X: a primeira coluna é o nível próprio na escala do modelo; depois, as entradas de `cols`, nessa ordem, sem o C__alvo
       e sem o C__<indicador> do próprio alvo;
    z0, z1 (início e fim na escala do modelo), y0, y1 (na unidade do indicador), h (anos) e dz (mudança por ano em z)."""
    y0, y1 = df[f"y0__{alvo}"].to_numpy(), df[f"y1__{alvo}"].to_numpy()
    if ALVOS[alvo][1] == "log":                        # o par guarda a renda em log
        y0, y1 = np.exp(y0), np.exp(y1)
    z0, z1 = escala(y0, alvo), escala(y1, alvo)
    X = np.column_stack([z0] + [df[c].to_numpy(float) for c in cols if c not in ("C__alvo", f"C__{alvo}")])
    # Esta cópia fixa a ordem das somas na padronização do SVM polinomial e, com ela, os últimos dígitos dos
    # resultados: não trocar por X.
    X = X[:, np.arange(X.shape[1])]
    h = df["h"].to_numpy(float)
    return SimpleNamespace(X=X, z0=z0, z1=z1, y0=y0, y1=y1, h=h, dz=(z1 - z0) / h)


def prepara_passo(alvo, cols, contexto, satelite, t_ini, t_fim, nivel):
    """O mesmo que prepara, para prever t_fim a partir de t_ini: satélite em nível em t_ini e em variação por ano até
    t_fim; nível próprio = `nivel`, na escala em que o par guarda o indicador (definicoes.escala_do_par).
    contexto: tabela com as colunas C__<indicador> do último Censo conhecido; satelite: {ano: variáveis já
    transformadas}, as duas com os municípios na mesma ordem."""
    h = t_fim - t_ini
    x0, x1 = satelite[t_ini], satelite[t_fim]
    d = {c: contexto[c].to_numpy() for c in cols if c.startswith("C__") and c != "C__alvo"}
    for v in sorted({c.rsplit("__", 1)[0] for c in cols if not c.startswith("C__")}):
        d[f"{v}__t0"] = x0[v].to_numpy()
        d[f"{v}__d"] = (x1[v].to_numpy() - x0[v].to_numpy()) / h
    return prepara(alvo, cols, pd.DataFrame({**d, f"y0__{alvo}": nivel, f"y1__{alvo}": nivel, "h": h}))


# ------------------------------------------------------------------ ajuste
class Mudanca:
    """Modelo da mudança por ano: uma técnica com os hiperparâmetros escolhidos só com os dados de treino."""

    def __init__(self, tecnica, cfg):
        assert (cfg["estrutura"], cfg["transf"]) == ("residuo", "logit"), "configuração que o motor não faz"
        self.tecnica, self.cfg = tecnica, cfg

    def _modelo(self, params):
        return RetaMaisTecnica(nova_tecnica(self.tecnica, params))

    def ajusta(self, X, dz, partes):
        """Para cada combinação da grade: treina sem uma parte, prevê essa parte e soma o erro absoluto da mudança por
        ano nas partes. Fica a combinação de menor soma (no empate, a primeira da grade), reajustada em todas as linhas."""
        candidatos = grade(self.tecnica, self.cfg["grade"][self.tecnica])
        if self.tecnica == "Random Forest":
            candidatos = [{**p, "n_estimators": self.cfg["rf_arvores"]} for p in candidatos]
        erros = []
        for params in candidatos:
            e = 0.0
            for treino, fora in partes:
                m = self._modelo(params).fit(X[treino], dz[treino])
                e += np.abs(m.predict(X[fora]) - dz[fora]).sum()
            erros.append(e)
        self.params = candidatos[min(range(len(erros)), key=lambda i: erros[i])]
        self.modelo = self._modelo(self.params).fit(X, dz)
        return self

    def preve(self, d, linhas=slice(None)):
        """Valor no fim do período, na escala do modelo: z de partida + anos * mudança por ano. d vem de prepara; `linhas`
        escolhe os municípios (todos, se não for dito)."""
        return d.z0[linhas] + d.h[linhas] * self.modelo.predict(d.X[linhas])

    def preve_ano_a_ano(self, alvo, cols, contexto, satelite, anos, z_ini):
        """{ano: z}, um passo de um ano por vez a partir do Censo (z_ini): em cada passo, o nível próprio é a estimativa
        do ano anterior. A soma segue em z, sem o limite de 0,5 e 99,5 a cada passo."""
        z, saida = z_ini, {}
        for t in anos:
            nivel = escala_do_par(original(z, alvo), alvo)
            d = prepara_passo(alvo, cols, contexto, satelite, t - 1, t, nivel)
            z = z + d.h * self.modelo.predict(d.X)
            saida[t] = z
        return saida
