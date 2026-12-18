"""Prova independente: refaz por fora as contas do modelo e compara com o que os outros programas gravaram. Do código do
projeto, importa só os caminhos e a semente (config.py) e, com --busca, o sorteio das combinações de hiperparâmetros
(definicoes.grade) e quantas são (configuracao.py).

O método é o do artigo. O preparo dos dados foi escrito de novo aqui, igual ao do modelo: percentuais cortados em 0,5
e 99,5 antes do logit; entrada vazia trocada pela mediana; no SVM, cada entrada limitada à faixa do treino mais 25% da
amplitude para cada lado, padronização e limite de 300.000 iterações. Por isso a prova confere a conta, não essas
escolhas.

O que refaz, para os 8 indicadores com Random Forest, SVM polinomial, Gradient Boosting e a média dos três:
1. teste de 2010 a 2022: treina no par 2000 a 2010 com os hiperparâmetros registrados, prevê 2022 e compara município
   a município e no erro médio; compara também duas regras simples (convergência e persistência);
2. estimativas de 2023 a 2025: treina nos dois pares, estima dos dois jeitos (âncora em 2022 e encadeado) e compara
   município a município;
3. com --busca: refaz a escolha dos hiperparâmetros do teste e confere se a combinação vencedora é a registrada.

Lê: par_2000_2010.csv, par_2010_2022.csv e anual_desde_2022.csv (dados/tratados/estimacao/) e, de
resultados/6_estimacao/, teste/teste_erros.csv, teste/teste_previsoes.csv, estimativas/estimativas_municipios.csv e
estimativas/hiperparametros/.
Grava: resultados/6_estimacao/conferencias/prova_independente.csv.

Uso: python -X utf8 src/6_estimacao/prova_independente.py [--busca]  (cerca de 11 minutos com a busca)
"""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import BASES, CONFERENCIAS, ESTIMATIVAS, SEMENTE, TESTE    # noqa: E402

RENDA, MORADORES = "renda_pc_real", "moradores_por_domicilio"
ALVOS = [RENDA, "pct_pobres_linha_fixa", "pct_dom_agua_rede", "pct_dom_esgoto_rede", "pct_dom_lixo_coletado",
         "taxa_alfabetizacao_15mais", "pct_25mais_fund_completo", MORADORES]
TECNICAS = ["Random Forest", "SVM poli", "Gradient Boosting"]
MEDIA = "Média dos 3"
ANOS = (2023, 2024, 2025)
# as entradas, na ordem em que o modelo as recebe (a ordem importa nas técnicas que sorteiam colunas)
SATELITE = ["luz_soma_part_mg__t0", "luz_soma_part_mg__d", "mb_pct_urbano__t0", "mb_pct_urbano__d", "mb_urbano_km2__d",
            "mb_pct_agricultura__t0", "mb_pct_agricultura__d", "mb_pct_pastagem__t0", "mb_pct_pastagem__d",
            "mb_pct_floresta__t0", "mb_pct_floresta__d", "mb_pct_silvicultura__d", "mb_pct_mosaico_usos__d"]
CONTEXTO = [RENDA, "pct_pobres_linha_fixa", "pct_dom_lixo_coletado", "taxa_alfabetizacao_15mais",
            "pct_25mais_fund_completo", "pct_dom_agua_rede", "pct_dom_esgoto_rede", MORADORES]


# ------------------------------------------------------------------ o método, escrito de novo
def escala(y, alvo):
    y = np.asarray(y, float)
    if alvo == RENDA:
        return np.log(y)
    if alvo == MORADORES:
        return y
    p = np.clip(y, 0.5, 99.5) / 100
    return np.log(p / (1 - p))


def volta(z, alvo):
    if alvo == RENDA:
        return np.exp(z)
    if alvo == MORADORES:
        return z
    return 100 / (1 + np.exp(-z))


def nivel(df, quando, alvo):
    """Valor do indicador no início (y0) ou no fim (y1) do par, que guarda a renda em log."""
    v = df[f"{quando}__{alvo}"].to_numpy(float)
    return np.exp(v) if alvo == RENDA else v


def entradas(df, alvo):
    """As 21 entradas (nível próprio na escala do modelo, 13 de satélite e os outros 7 indicadores do Censo de partida) e
    o nível próprio."""
    z0 = escala(nivel(df, "y0", alvo), alvo)
    X = np.column_stack([z0] + [df[c].to_numpy(float) for c in SATELITE + [f"C__{a}" for a in CONTEXTO if a != alvo]])
    assert X.shape[1] == 21
    return X, z0


def mudanca(df, alvo, anos):
    """Mudança por ano do indicador no par, na escala do modelo."""
    return (escala(nivel(df, "y1", alvo), alvo) - escala(nivel(df, "y0", alvo), alvo)) / anos


def limita(X, lo, hi):
    return np.clip(X, lo, hi)


def ajusta_tecnica(tecnica, hp, X, y):
    """A técnica com o preparo das entradas: vazio vira a mediana; no SVM, faixa do treino +- 25% e padronização."""
    imputa = SimpleImputer(strategy="median")
    if tecnica == "Random Forest":
        return Pipeline([("imp", imputa), ("m", RandomForestRegressor(random_state=SEMENTE, n_jobs=1, **hp))]).fit(X, y)
    if tecnica == "Gradient Boosting":
        return Pipeline([("imp", imputa), ("m", GradientBoostingRegressor(random_state=SEMENTE, **hp))]).fit(X, y)
    Xi = imputa.fit_transform(X)
    lo, hi = Xi.min(axis=0), Xi.max(axis=0)
    faixa = FunctionTransformer(limita, kw_args={"lo": lo - 0.25 * (hi - lo), "hi": hi + 0.25 * (hi - lo)})
    svr = SVR(kernel="poly", cache_size=500, max_iter=300000, **hp)
    passos = Pipeline([("imp", SimpleImputer(strategy="median")), ("lim", faixa), ("pad", StandardScaler()), ("m", svr)])
    return TransformedTargetRegressor(regressor=passos, transformer=StandardScaler()).fit(X, y)


class Modelo:
    """Mudança por ano = reta no nível de partida (mínimos quadrados) + técnica no que sobra da reta."""

    def __init__(self, tecnica, hp):
        self.tecnica, self.hp = tecnica, hp

    def fit(self, X, dz):
        self.b, self.a = np.polyfit(X[:, 0], dz, 1)
        self.m = ajusta_tecnica(self.tecnica, self.hp, X, dz - (self.a + self.b * X[:, 0]))
        return self

    def predict(self, X):
        return self.a + self.b * X[:, 0] + self.m.predict(X)


def partes(grupos, k=5):
    """k partes com regiões imediatas inteiras; as regiões são embaralhadas com a semente."""
    grupos = np.asarray(grupos)
    uniq = np.unique(grupos)
    mapa = dict(zip(uniq, np.random.default_rng(SEMENTE).permutation(len(uniq))))
    return list(GroupKFold(n_splits=k).split(np.zeros(len(grupos)), groups=np.array([mapa[g] for g in grupos])))


def busca(tecnica, X, dz, grupos, candidatos):
    """A combinação de menor soma do erro absoluto da mudança por ano nas partes deixadas de fora."""
    folds = partes(grupos)
    melhor, erro = None, np.inf
    for hp in candidatos:
        e = sum(np.abs(Modelo(tecnica, hp).fit(X[a], dz[a]).predict(X[b]) - dz[b]).sum() for a, b in folds)
        if e < erro:
            melhor, erro = hp, e
    return melhor


def hiperparametros_do_teste(texto, tecnica):
    """Da coluna hiperparametros_teste ("técnica: {...} | técnica: {...}"), os de uma técnica."""
    return ast.literal_eval(dict(parte.split(": ", 1) for parte in texto.split(" | "))[tecnica])


# ------------------------------------------------------------------ comparação com o que está gravado
def compara(parte, alvo, metodo, o_que, refeito, gravado):
    refeito, gravado = np.asarray(refeito, float), np.asarray(gravado, float)
    d = float(np.max(np.abs(refeito - gravado) / np.maximum(1.0, np.abs(gravado))))
    return {"parte": parte, "alvo": alvo, "metodo": metodo, "comparado": o_que, "n": len(refeito),
            "dif_relativa_max": d, "igual": d < 1e-9}


def confere_teste(alvo, p1, p2, erros, previsoes):
    X1, z1 = entradas(p1, alvo)
    X2, z2 = entradas(p2, alvo)
    dz = mudanca(p1, alvo, 10)
    real = nivel(p2, "y1", alvo)
    gravado = previsoes[previsoes.alvo == alvo].set_index(["tecnica", "cod_ibge"])
    gravado = {t: gravado.loc[t].reindex(p2.cod_ibge) for t in [*TECNICAS, MEDIA]}
    b, a = np.polyfit(z1, dz, 1)
    regras = gravado[TECNICAS[0]]
    linhas = [compara("teste", alvo, "Convergência", "p_convergencia", volta(z2 + 12 * (a + b * z2), alvo),
                      regras.p_convergencia),
              compara("teste", alvo, "Repetir 2010", "p_persistencia", nivel(p2, "y0", alvo), regras.p_persistencia)]

    def preve(tecnica, linha):
        hp = hiperparametros_do_teste(erros.loc[(alvo, linha), "hiperparametros_teste"], tecnica)
        return z2 + 12 * Modelo(tecnica, hp).fit(X1, dz).predict(X2)

    for t in TECNICAS:
        p = volta(preve(t, t), alvo)
        linhas.append(compara("teste", alvo, t, "p_frente", p, gravado[t].p_frente))
        linhas.append(compara("teste", alvo, t, "teste_mae", [np.abs(p - real).mean()], [erros.loc[(alvo, t), "teste_mae"]]))
    media = volta(np.mean([preve(t, MEDIA) for t in TECNICAS], axis=0), alvo)
    return linhas + [compara("teste", alvo, MEDIA, "p_frente", media, gravado[MEDIA].p_frente)]


def confere_estimativas(alvo, p1, p2, anual, estimativas):
    satelite = {t: anual[anual.ano == t].set_index("cod_ibge").reindex(p2.cod_ibge) for t in (2022, *ANOS)}
    X = np.vstack([entradas(p1, alvo)[0], entradas(p2, alvo)[0]])
    dz = np.concatenate([mudanca(p1, alvo, 10), mudanca(p2, alvo, 12)])
    z22 = escala(nivel(p2, "y1", alvo), alvo)
    gravado = estimativas[estimativas.alvo == alvo].set_index(["tecnica", "jeito", "ano", "cod_ibge"]).valor

    def entradas_do_passo(t0, t1, z0):
        """Satélite no nível de t0 e em variação por ano até t1; os outros indicadores no Censo de 2022; nível próprio
        = z0."""
        colunas = []
        for c in SATELITE:
            v, tipo = c.rsplit("__", 1)
            x0, x1 = satelite[t0][v].to_numpy(float), satelite[t1][v].to_numpy(float)
            colunas.append(x0 if tipo == "t0" else (x1 - x0) / (t1 - t0))
        return np.column_stack([z0] + colunas + [p2[f"y1__{c}"].to_numpy(float) for c in CONTEXTO if c != alvo])

    linhas = []
    for metodo in [*TECNICAS, MEDIA]:
        ancora, encadeado = {t: [] for t in ANOS}, {t: [] for t in ANOS}
        for tecnica in (TECNICAS if metodo == MEDIA else [metodo]):
            hp = (ESTIMATIVAS / "hiperparametros" / f"{alvo}__{metodo}__{tecnica}.txt").read_text(encoding="utf-8")
            m = Modelo(tecnica, ast.literal_eval(hp)).fit(X, dz)
            z = z22
            for t in ANOS:
                ancora[t].append(z22 + (t - 2022) * m.predict(entradas_do_passo(2022, t, z22)))
                # no ano a ano, a entrada "nível próprio" é a estimativa do ano anterior passada de novo pela escala do
                # modelo (nos percentuais, limitada a 0,5 e 99,5); a soma continua sem esse limite
                z = z + m.predict(entradas_do_passo(t - 1, t, escala(volta(z, alvo), alvo)))
                encadeado[t].append(z)
        for t in ANOS:
            for jeito, zs in (("âncora", ancora[t]), ("encadeado", encadeado[t])):
                linhas.append(compara("estimativas", alvo, metodo, f"{jeito} {t}", volta(np.mean(zs, axis=0), alvo),
                                      gravado.loc[(metodo, jeito, t)].reindex(p2.cod_ibge)))
    return linhas


def confere_busca(alvos, p1, erros):
    from configuracao import CONFIGURACAO              # só o número de combinações de cada técnica
    from definicoes import grade                       # só o sorteio das combinações
    combinacoes = [(a, t) for a in alvos for t in TECNICAS]
    melhores = Parallel(n_jobs=12)(
        delayed(busca)(t, entradas(p1, a)[0], mudanca(p1, a, 10), p1.cod_imediata.to_numpy(),
                       grade(t, CONFIGURACAO["grade"][t])) for a, t in combinacoes)
    linhas = []
    for (a, t), melhor in zip(combinacoes, melhores):
        igual = melhor == hiperparametros_do_teste(erros.loc[(a, t), "hiperparametros_teste"], t)
        linhas.append({"parte": "busca", "alvo": a, "metodo": t, "comparado": "combinação escolhida", "n": 1,
                       "dif_relativa_max": 0.0 if igual else 1.0, "igual": igual})
    return linhas


if __name__ == "__main__":
    p1, p2 = pd.read_csv(BASES / "par_2000_2010.csv"), pd.read_csv(BASES / "par_2010_2022.csv")
    assert (p1.cod_ibge == p2.cod_ibge).all() and len(p1) == 853 and (p1.h == 10).all() and (p2.h == 12).all()
    anual = pd.read_csv(BASES / "anual_desde_2022.csv")
    erros = pd.read_csv(TESTE / "teste_erros.csv").set_index(["alvo", "tecnica"])
    previsoes = pd.read_csv(TESTE / "teste_previsoes.csv")
    estimativas = pd.read_csv(ESTIMATIVAS / "estimativas_municipios.csv",
                              usecols=["alvo", "tecnica", "jeito", "ano", "cod_ibge", "valor"])
    linhas = []
    for a in ALVOS:
        linhas += confere_teste(a, p1, p2, erros, previsoes)
        print(f"teste, {a}: feito", flush=True)
    for a in ALVOS:
        linhas += confere_estimativas(a, p1, p2, anual, estimativas)
        print(f"estimativas, {a}: feito", flush=True)
    if "--busca" in sys.argv:
        linhas += confere_busca(ALVOS, p1, erros)
    tabela = pd.DataFrame(linhas)
    CONFERENCIAS.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(CONFERENCIAS / "prova_independente.csv", index=False)
    print(tabela.groupby("parte", sort=False).agg(comparacoes=("igual", "size"), iguais=("igual", "sum"),
                                                  maior_diferenca=("dif_relativa_max", "max")).to_string())
    print("diferentes:", int((~tabela.igual).sum()))
