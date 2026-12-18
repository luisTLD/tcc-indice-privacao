"""As 4 regras simples, sem aprendizado de máquina, usadas como comparação para os modelos:
- persistência: o indicador repete o Censo de partida;
- tendência comum: todos os municípios mudam o mesmo por ano (a média do treino);
- convergência: a mudança por ano é uma reta no nível de partida;
- tendência regional: cada município muda a média da sua região intermediária.

Ajustadas na escala do modelo e devolvidas na unidade do indicador; a persistência é o próprio valor do Censo de partida.
Nenhuma usa as entradas do modelo: só o nível do próprio indicador e a região. Usadas pela validação, pelo teste e pelo
modelo sem satélite.
"""
import numpy as np
import pandas as pd

from definicoes import REGRAS
from motor import original, prepara

AJUSTADAS = [r for r in REGRAS if r != "Persistência"]


def preve_regra(regra, z0, dz, regiao, z0_novo, regiao_nova, h):
    """Previsão da regra, na escala do modelo, a partir de z0_novo e h anos à frente; ajustada em (z0, dz, regiao)."""
    media = dz.mean()
    if regra == "Tendência comum":
        return z0_novo + h * media
    if regra == "Convergência":
        b, a = np.polyfit(z0, dz, 1)
        return z0_novo + h * (a + b * z0_novo)
    assert regra == "Tendência regional", regra
    por_regiao = pd.Series(dz).groupby(regiao).mean()
    return z0_novo + h * pd.Series(regiao_nova).map(por_regiao).fillna(media).to_numpy()


def regras_na_validacao(alvo, par, partes):
    """Cada parte é prevista com as regras ajustadas nas outras. Devolve y0, y1 e {regra: previsão de y1}."""
    d = prepara(alvo, [], par)
    regiao = par.cod_intermediaria.to_numpy()
    prev = {r: np.full(len(par), np.nan) for r in AJUSTADAS}
    for treino, fora in partes:
        for r, z in prev.items():
            z[fora] = preve_regra(r, d.z0[treino], d.dz[treino], regiao[treino], d.z0[fora], regiao[fora], d.h[fora])
    return d.y0, d.y1, {"Persistência": d.y0, **{r: original(z, alvo) for r, z in prev.items()}}


def regras_no_teste(alvo, treino, teste):
    """Ajustadas no par `treino` inteiro e previstas para o fim do par `teste`. Devolve y0, y1 e {regra: previsão}."""
    a, b = prepara(alvo, [], treino), prepara(alvo, [], teste)
    reg_a, reg_b = treino.cod_intermediaria.to_numpy(), teste.cod_intermediaria.to_numpy()
    prev = {r: original(preve_regra(r, a.z0, a.dz, reg_a, b.z0, reg_b, b.h), alvo) for r in AJUSTADAS}
    return b.y0, b.y1, {"Persistência": b.y0, **prev}
