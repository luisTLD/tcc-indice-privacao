"""Definições comuns da estimação: os 8 indicadores, as entradas, as 3 técnicas, a busca de hiperparâmetros, a divisão em
partes por região, as medidas de erro e as travas contra entrada indevida (checa_entradas, checa_par, checa_so_treino).

Importado pelos outros programas da etapa; sozinho não lê nem grava nada. Caminhos e sementes: src/comum/config.py.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import N_BLOCOS, SEMENTE                   # noqa: E402

# ------------------------------------------------------------------ indicadores estimados
# coluna -> (rótulo, escala guardada nos pares, é percentual de 0 a 100?)
ALVOS = {
    "renda_pc_real": ("Renda per capita (R$ de jul/2022)", "log", False),
    "pct_pobres_linha_fixa": ("% pobres (linha fixa)", "nivel", True),
    "pct_dom_agua_rede": ("% domicílios com água da rede", "nivel", True),
    "pct_dom_esgoto_rede": ("% domicílios com esgoto na rede", "nivel", True),
    "pct_dom_lixo_coletado": ("% domicílios com lixo coletado", "nivel", True),
    "taxa_alfabetizacao_15mais": ("Alfabetização 15+ (%)", "nivel", True),
    "pct_25mais_fund_completo": ("% 25+ com fundamental completo", "nivel", True),
    "moradores_por_domicilio": ("Moradores por domicílio", "nivel", False),
}
# denominador de cada indicador, que é o peso do município nas médias de Minas Gerais
PESO = {"renda_pc_real": "pop_dpp_renda", "pct_pobres_linha_fixa": "pop_dpp_renda", "pct_dom_agua_rede": "n_domicilios",
        "pct_dom_esgoto_rede": "n_domicilios", "pct_dom_lixo_coletado": "n_domicilios",
        "taxa_alfabetizacao_15mais": "pop_15mais", "pct_25mais_fund_completo": "pop_25mais_instr",
        "moradores_por_domicilio": "n_domicilios"}
N_MUNICIPIOS = 853
REGIOES_MG = tuple(range(3101, 3114))                  # as 13 regiões intermediárias
ANOS_EST = [2023, 2024, 2025]                          # anos estimados: os que têm satélite depois do Censo de 2022

# ------------------------------------------------------------------ entradas
# variáveis de satélite usadas (luz noturna e MapBiomas) -> transformação (função transforma). A luz entra só como
# participação do município no total de Minas Gerais.
TRANSF = {
    "luz_soma_part_mg": "log1p100",
    "mb_pct_urbano": "log1p", "mb_urbano_km2": "log1p", "mb_pct_agricultura": "id", "mb_pct_pastagem": "id",
    "mb_pct_floresta": "id", "mb_pct_silvicultura": "log1p", "mb_pct_mosaico_usos": "id",
}
# trechos de nome que nunca podem aparecer numa entrada: só o Censo e o satélite entram
FORA_ESCOPO = ("massa_", "rem_media", "vinc_", "pct_mae", "pct_cesareo", "pct_prenatal", "frota", "bf_", "pib",
               "aneel", "snis", "anatel", "gd_", "tarifa", "lpt", "banda", "san_", "ob3_")

# A lista de entradas, a mesma em todos os modelos e nesta ordem (a ordem das colunas afeta o sorteio de colunas do
# Random Forest e do Gradient Boosting): o nível do próprio indicador no Censo de partida (C__alvo); o satélite, em
# nível no ano de partida (__t0) e em variação por ano (__d); e os 8 indicadores no Censo de partida (C__<indicador>),
# nunca no de chegada. Em cada modelo, o C__<indicador> do próprio alvo sai (motor.prepara), porque já entra como
# C__alvo: ficam 21 entradas.
SATELITE = ["luz_soma_part_mg__t0", "luz_soma_part_mg__d",
            "mb_pct_urbano__t0", "mb_pct_urbano__d", "mb_urbano_km2__d",
            "mb_pct_agricultura__t0", "mb_pct_agricultura__d", "mb_pct_pastagem__t0", "mb_pct_pastagem__d",
            "mb_pct_floresta__t0", "mb_pct_floresta__d", "mb_pct_silvicultura__d", "mb_pct_mosaico_usos__d"]
CENSO_PARTIDA = ["C__renda_pc_real", "C__pct_pobres_linha_fixa", "C__pct_dom_lixo_coletado",
                 "C__taxa_alfabetizacao_15mais", "C__pct_25mais_fund_completo",
                 "C__pct_dom_agua_rede", "C__pct_dom_esgoto_rede", "C__moradores_por_domicilio"]
ENTRADAS = ["C__alvo"] + SATELITE + CENSO_PARTIDA
assert len(set(ENTRADAS)) == 22, "ENTRADAS: 22 nomes, sem repetição"
assert {c.rsplit("__", 1)[0] for c in SATELITE} == set(TRANSF), "toda variável de satélite usada tem transformação"
assert {c[3:] for c in CENSO_PARTIDA} == set(ALVOS), "o contexto do Censo de partida são os 8 indicadores"

# ------------------------------------------------------------------ nomes das técnicas e das regras simples nas tabelas
TECNICAS = ["Random Forest", "SVM poli", "Gradient Boosting"]
MEDIA_DAS_3 = "Média dos 3"                            # média das previsões das três, na escala do modelo
REGRAS = {"Persistência": "persistencia", "Tendência comum": "tendencia_comum", "Convergência": "convergencia",
          "Tendência regional": "tendencia_regional"}  # nome -> sufixo das colunas (p_, mae_, hab_)


def tecnicas_de(nome):
    """As técnicas por trás de um nome de tabela: a própria ou, na média das três, as três."""
    return TECNICAS if nome == MEDIA_DAS_3 else [nome]


def le_resultado(arquivo, programa):
    """Lê uma tabela gravada por outro programa da etapa; se ela não existir, para dizendo qual programa rodar antes."""
    if not arquivo.exists():
        sys.exit(f"falta {arquivo}: rode antes src/6_estimacao/{programa}")
    return pd.read_csv(arquivo)


# ------------------------------------------------------------------ travas contra entrada indevida
def checa_entradas(cols):
    """Só entram o Censo de partida (os 8 indicadores) e as variáveis de satélite de TRANSF; nada do Censo de chegada
    nem da mudança; população e fontes de fora (FORA_ESCOPO) nunca são entrada."""
    for c in cols:
        assert not c.startswith(("y1__", "dy__", "y0__")), f"entrada do Censo-alvo/mudança: {c}"
        assert not any(p in c for p in FORA_ESCOPO), f"fora do escopo: {c}"
        assert "populacao" not in c and not c.startswith("pop"), f"população como entrada: {c}"
        if c.startswith("C__"):
            assert c == "C__alvo" or c[3:] in ALVOS, f"Censo de partida fora dos 8 indicadores: {c}"
        else:
            base, suf = c.rsplit("__", 1)
            assert suf in ("t0", "d") and base in TRANSF, f"entrada fora do escopo: {c}"


def checa_par(df, h):
    """Par de Censos: o número de anos certo (h) e os 853 municípios, sem repetição."""
    assert (df["h"] == h).all(), f"par com h diferente de {h}"
    assert df.cod_ibge.is_unique and len(df) == N_MUNICIPIOS


def checa_so_treino(caminho_script):
    """Um programa da validação não pode ler o par de teste: procura o nome do arquivo no texto do programa."""
    txt = Path(caminho_script).read_text(encoding="utf-8")
    assert "par_2010_2022" not in txt, "o programa da validação cita o par de teste"


# ------------------------------------------------------------------ transformações
def transforma(serie, tipo):
    """Transformação de uma variável de satélite (TRANSF): "log1p" = ln(1 + x); "log1p100" = ln(1 + 100*x), para
    participações em %, que são pequenas; "id" = o próprio valor. Texto vira vazio e negativo vira 0 antes do logaritmo
    (o audita_bases.py conta os dois casos)."""
    assert tipo in ("log1p", "log1p100", "id"), tipo
    s = pd.to_numeric(serie, errors="coerce").astype(float)
    if tipo == "log1p":
        return np.log1p(s.clip(lower=0))
    if tipo == "log1p100":
        return np.log1p(100 * s.clip(lower=0))
    return s


def escala_do_par(y, alvo):
    """Escala em que os pares guardam o indicador: a renda em log, os outros no próprio valor."""
    y = np.asarray(y, float)
    return np.log(y) if ALVOS[alvo][1] == "log" else y


# ------------------------------------------------------------------ técnicas
class LimitaFaixa(BaseEstimator, TransformerMixin):
    """Limita cada coluna à faixa do treino +- margem * amplitude (usado no SVM polinomial)."""

    def __init__(self, margem=0.25):
        self.margem = margem

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        lo, hi = np.nanmin(X, axis=0), np.nanmax(X, axis=0)
        self.min_, self.max_ = lo - self.margem * (hi - lo), hi + self.margem * (hi - lo)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, float), self.min_, self.max_)


class RetaMaisTecnica(BaseEstimator, RegressorMixin):
    """Mudança = reta de convergência no nível próprio (primeira coluna, mínimos quadrados) + técnica no que sobra da
    reta (a técnica recebe todas as colunas, inclusive o nível próprio)."""

    def __init__(self, modelo):
        self.modelo = modelo

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.b_, self.a_ = np.polyfit(X[:, 0], y, 1)
        self.modelo_ = clone(self.modelo).fit(X, y - (self.a_ + self.b_ * X[:, 0]))
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        return self.a_ + self.b_ * X[:, 0] + self.modelo_.predict(X)


def nova_tecnica(tecnica, params, semente=SEMENTE):
    """A técnica com o preparo das entradas: vazio vira a mediana do treino (as 3); no SVM polinomial, cada coluna é
    limitada à faixa do treino (LimitaFaixa) e padronizada, e a mudança prevista também é padronizada."""
    if tecnica == "SVM poli":
        svr = SVR(kernel="poly", cache_size=500, max_iter=300000, **params)
        reg = Pipeline([("imp", SimpleImputer(strategy="median")), ("lim", LimitaFaixa()), ("pad", StandardScaler()),
                        ("m", svr)])
        return TransformedTargetRegressor(regressor=reg, transformer=StandardScaler())
    if tecnica == "Random Forest":
        m = RandomForestRegressor(random_state=semente, n_jobs=1, **params)
    elif tecnica == "Gradient Boosting":
        m = GradientBoostingRegressor(random_state=semente, **params)
    else:
        raise ValueError(tecnica)
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("m", m)])


def grade(tecnica, n, semente=SEMENTE):
    """n combinações de hiperparâmetros sorteadas, sem repetidas (busca aleatória com semente fixa)."""
    rng = np.random.default_rng(semente)
    gamas = ["scale", 0.01, 0.03, 0.1]
    sorteadas = []
    for _ in range(n * 3):                             # sorteia a mais porque as repetidas saem
        if tecnica == "SVM poli":
            sorteadas.append({"C": float(10 ** rng.uniform(-1.5, 2)),
                              "epsilon": float(rng.choice([0.02, 0.05, 0.1, 0.2, 0.3])),
                              "degree": int(rng.choice([2, 3])), "coef0": float(rng.choice([0.0, 1.0])),
                              "gamma": gamas[int(rng.integers(len(gamas)))]})
        elif tecnica == "Random Forest":
            sorteadas.append({"n_estimators": 300,
                              "max_features": float(rng.choice([0.15, 0.25, 0.33, 0.5, 0.7, 1.0])),
                              "min_samples_leaf": int(rng.choice([1, 2, 3, 5, 8, 12, 20]))})
        elif tecnica == "Gradient Boosting":
            sorteadas.append({"n_estimators": int(rng.choice([150, 300, 500, 800])),
                              "learning_rate": float(rng.choice([0.01, 0.02, 0.03, 0.05, 0.1])),
                              "max_depth": int(rng.choice([2, 3, 4])),
                              "min_samples_leaf": int(rng.choice([5, 10, 20, 30])),
                              "subsample": float(rng.choice([0.6, 0.8, 1.0])),
                              "max_features": [None, 0.3, 0.6][int(rng.integers(3))],
                              "loss": str(rng.choice(["squared_error", "huber"]))})
        else:
            raise ValueError(tecnica)
    vistas, unicas = set(), []
    for g in sorteadas:
        chave = tuple(sorted((a, str(b)) for a, b in g.items()))
        if chave not in vistas:
            vistas.add(chave)
            unicas.append(g)
    return unicas[:n]


def partes_por_regiao(grupos, k=5, semente=SEMENTE):
    """k partes com regiões inteiras (validação cruzada em blocos espaciais): GroupKFold com as regiões embaralhadas."""
    grupos = np.asarray(grupos)
    rng = np.random.default_rng(semente)
    uniq = np.unique(grupos)
    mapa = dict(zip(uniq, rng.permutation(len(uniq))))
    g2 = np.array([mapa[g] for g in grupos])
    return list(GroupKFold(n_splits=k).split(np.zeros(len(g2)), groups=g2))


# ------------------------------------------------------------------ medidas de erro
def mede_erros(alvo, y0, y1, p):
    """Erro absoluto médio, R^2 do nível, R^2 da mudança e, na renda, erro absoluto médio em % (pelo log).
    y0 = valor na partida; y1 = valor real na chegada; p = previsão de y1."""
    d, dp = y1 - y0, p - y0
    return {"mae": np.abs(p - y1).mean(),
            "r2_nivel": 1 - ((y1 - p) ** 2).sum() / ((y1 - y1.mean()) ** 2).sum(),
            "r2_mudanca": 1 - ((d - dp) ** 2).sum() / ((d - d.mean()) ** 2).sum(),
            "mae_pct": np.abs(np.log(p) - np.log(y1)).mean() * 100 if ALVOS[alvo][1] == "log" else np.nan}


def habilidade_boot(y1, p_mod, p_ref, grupos, n=N_BLOCOS, semente=SEMENTE):
    """Habilidade (1 - erro do modelo / erro da referência) e intervalo de 95% por bootstrap pareado, que reamostra
    regiões inteiras."""
    a = np.abs(np.asarray(p_mod, float) - y1)
    b = np.abs(np.asarray(p_ref, float) - y1)
    hab = 1 - a.mean() / b.mean()
    g = np.asarray(grupos)
    sa, sb = (pd.Series(v).groupby(g).sum().to_numpy() for v in (a, b))
    k = len(sa)
    idx = np.random.default_rng(semente).integers(0, k, size=(n, k))
    hb = 1 - sa[idx].sum(axis=1) / sb[idx].sum(axis=1)
    return hab, float(np.quantile(hb, 0.025)), float(np.quantile(hb, 0.975))
