"""Quanto cada privação conta de fato em cada índice, ao lado do peso que recebeu, nos Censos de 2000, 2010 e 2022. Leva
cerca de 1 minuto e meio (quase tudo é o BoD refeito e a regressão local).

Peso não é influência. Numa soma ponderada, uma privação com peso pequeno pode mandar na ordem dos municípios se variar
muito de um para outro, ou se andar junto com as outras. Para cada privação j, com peso w_j, valores x_j e índice I:

Só nos índices que são soma com os mesmos pesos para todos os municípios (pesos iguais, AHP, MaxS e MaxIR):
- Parte do valor: w_j * média(x_j) / média(I). Quanto do tamanho do índice vem da privação. Sai de dois jeitos: com a
  média simples dos 853 municípios e com a média ponderada pela população;
- Parte da variação: w_j * cov(x_j, I) / var(I). Quanto da diferença entre os municípios vem da privação. As seis somam
  1; uma delas pode ser negativa.

Nos seis índices, a importância de Paruolo, Saisana e Saltelli (2013), S_j = Var(E[I | x_j]) / Var(I): quanto da
variação do índice se explica só com a privação j, de 0 a 1. As privações andam juntas, então os S_j não somam 1; para
pôr ao lado dos pesos, saem também divididos pela soma. Duas versões:
- linear: E[I | x_j] é uma reta, e S_j é o quadrado da correlação de Pearson;
- não linear: E[I | x_j] é uma curva, estimada por regressão local linear com núcleo gaussiano (ver curva_local). A
  largura da janela é a de menor erro ao prever cada município sem ele (ver escolhe_janela).

Distância entre peso e importância, como em Paruolo et al. (2013) e só nas somas com pesos comuns: a privação de maior
peso é a referência (no empate, a de maior S_j); comparam-se as razões w_j / w_ref e S_j / S_ref, e d_m é a maior
diferença entre as duas. S_j cresce com o quadrado do peso: mesmo com privações independentes e de mesma variância, as
duas razões só coincidem com pesos iguais. Parte da distância vem, então, da própria medida.

No BoD cada município tem os seus pesos. Para ele sai a parcela do escore de cada privação, w_ij * a_ij / B_i, em que
a_ij = 100 - x_ij é o que o município tem e B_i é o escore.

Lê dados/tratados/alvos_censo.csv e, em resultados/4_otimizacao/, pesos.csv e indices.csv. Grava, em
resultados/5_comparacao/:
- contribuicao.csv              as medidas de cada privação, por índice e Censo
- contribuicao_razoes.csv       as razões entre pesos e entre importâncias
- contribuicao_distancia.csv    o d_m de cada índice e Censo, e a privação em que ele acontece
- contribuicao_bod.csv          os quartis da parcela de cada privação no escore do BoD
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path += [str(SRC / "comum"), str(SRC / "4_otimizacao")]
from config import LIM_DIM, RES_COMPARACAO, RES_OTIMIZACAO            # noqa: E402
from indices import ANOS, DIMENSAO, MUN, PRIVACOES, censo, privacoes  # noqa: E402
from pesos_otimizados import GRUPOS, bod                              # noqa: E402

SOMAS = {"iguais": "fixo", "AHP": "fixo", "MaxS": "3 Censos", "MaxIR": "3 Censos"}   # índice: linhas de pesos.csv
INDICES = ["iguais", "AHP", "TOPSIS", "BoD", "MaxS", "MaxIR"]
# As janelas testadas, em pontos percentuais da privação, de 0,06 a 25,05: as de Paruolo et al. (2013, seção 3.2) para
# índices de 0 a 100.
JANELAS = 0.05 + np.linspace(0.1, 5, 50) ** 2


# ------------------------------------------------------------------------------------------------ somas com pesos comuns
def parte_do_valor(X, w, populacao=None):
    """Parte da média do índice X*w que vem de cada coluna de X; com população, a média é ponderada por ela."""
    medias = w * np.average(X, axis=0, weights=populacao)
    return medias / medias.sum()


def parte_da_variacao(X, w):
    """Parte da variância do índice X*w que vem de cada coluna de X. Soma 1."""
    Cw = np.cov(X.T) @ w
    return w * Cw / (w @ Cw)


# ------------------------------------------------------------------------------------------------ importância S_j
def s_linear(x, indices):
    """Quadrado da correlação de Pearson entre x e cada coluna de indices."""
    dx, dy = x - x.mean(), indices - indices.mean(axis=0)
    return (dx @ dy) ** 2 / ((dx @ dx) * (dy ** 2).sum(axis=0))


def curva_local(x, indices, janela, sem_o_proprio=False):
    """Regressão local linear: o valor da curva em cada ponto de x, para cada coluna de indices.

    Em cada ponto x_0, uma reta é ajustada a todos os municípios, com peso exp(-(x_i - x_0)^2 / (2 * janela^2)): os
    vizinhos contam mais. O valor da curva é o da reta em x_0. Nas bordas só há vizinhos de um lado; a inclinação da reta
    corrige isso, e nenhum município fica de fora. Se só um vizinho tem peso, não há reta possível: vale a média local.
    sem_o_proprio: em cada ponto, deixa de fora o próprio município.
    """
    d = x[None, :] - x[:, None]                       # linha = ponto da curva; coluna = município do ajuste
    expoente = -0.5 * (d / janela) ** 2
    if sem_o_proprio:
        np.fill_diagonal(expoente, -np.inf)
    k = np.exp(expoente - expoente.max(axis=1, keepdims=True))      # o vizinho mais próximo tem peso 1 antes da divisão
    k /= k.sum(axis=1, keepdims=True)
    media_d = (k * d).sum(axis=1, keepdims=True)
    kd = k * (d - media_d)
    variancia = (kd * d).sum(axis=1, keepdims=True)
    ha_reta = variancia > 1e-12 * janela ** 2
    inclinacao = np.where(ha_reta, kd @ indices / np.where(ha_reta, variancia, 1), 0)
    return k @ indices - inclinacao * media_d


def escolhe_janela(x, indices, janelas=JANELAS):
    """Para cada coluna de indices, a janela de menor erro quadrático médio ao prever cada município sem ele. Devolve as
    janelas escolhidas e a tabela de erros (janelas por colunas)."""
    erros = np.array([((indices - curva_local(x, indices, h, sem_o_proprio=True)) ** 2).mean(axis=0) for h in janelas])
    return np.asarray(janelas)[erros.argmin(axis=0)], erros


def s_da_curva(curva, indice):
    """Variação da curva ajustada dividida pela variação do índice."""
    return float(((curva - curva.mean()) ** 2).sum() / ((indice - indice.mean()) ** 2).sum())


def s_nao_linear(x, indices):
    """S_j com a curva local, para cada coluna de indices, e a janela usada em cada uma."""
    janelas, _ = escolhe_janela(x, indices)
    return np.array([s_da_curva(curva_local(x, indices[:, [k]], h)[:, 0], indices[:, k])
                     for k, h in enumerate(janelas)]), janelas


def razoes(w, s):
    """Razões dos pesos e das importâncias contra a privação de maior peso (no empate, a de maior s). Devolve a posição
    da referência, w / w_ref e s / s_ref."""
    w, s = np.asarray(w, float), np.asarray(s, float)
    empatadas = np.flatnonzero(np.isclose(w, w.max(), rtol=1e-9, atol=0))
    ref = int(empatadas[s[empatadas].argmax()])
    return ref, w / w[ref], s / s[ref]


# ------------------------------------------------------------------------------------------------ BoD
def parcelas_do_bod(X):
    """Parcela do escore do BoD que vem de cada privação (linhas = municípios, com os Censos empilhados) e o escore.
    Os programas lineares são resolvidos de novo, porque a etapa 4 não grava os pesos de cada município."""
    A = 100 - np.vstack(list(X.values()))
    escore, w = bod(A, A, GRUPOS, LIM_DIM)
    return w * A / escore[:, None], escore


def tabela_do_bod(parcelas, anos=ANOS):
    n = len(parcelas) // len(anos)
    return pd.DataFrame([{"ano": a, "privacao": p, "dimensao": DIMENSAO[p],
                          **dict(zip(["q1", "mediana", "q3"], np.quantile(parcelas[i * n:(i + 1) * n, j],
                                                                          [0.25, 0.5, 0.75])))}
                         for i, a in enumerate(anos) for j, p in enumerate(PRIVACOES)])


# ------------------------------------------------------------------------------------------------ as tabelas
def calcula_contribuicoes(X, V, pesos, populacao):
    """As tabelas contribuicao, contribuicao_razoes e contribuicao_distancia.

    X: {Censo: municípios por privações, em %}; V: {Censo: municípios por INDICES}; pesos: {soma: vetor de pesos};
    populacao: {Censo: população}.
    """
    medidas, linhas_razoes, distancias = [], [], []
    for a in X:
        linear = np.array([s_linear(X[a][:, j], V[a]) for j in range(len(PRIVACOES))])        # privações por índices
        pares = [s_nao_linear(X[a][:, j], V[a]) for j in range(len(PRIVACOES))]
        curva, janela = np.array([s for s, _ in pares]), np.array([h for _, h in pares])
        for k, nome in enumerate(INDICES):
            w = pesos.get(nome)
            colunas = {"s_linear": linear[:, k], "s_linear_dividido_pela_soma": linear[:, k] / linear[:, k].sum(),
                       "s_nao_linear": curva[:, k], "s_nao_linear_dividido_pela_soma": curva[:, k] / curva[:, k].sum(),
                       "janela": janela[:, k]}
            if w is not None:
                colunas = {"peso": w, "parte_do_valor": parte_do_valor(X[a], w),
                           "parte_do_valor_pela_populacao": parte_do_valor(X[a], w, populacao[a]),
                           "parte_da_variacao": parte_da_variacao(X[a], w), **colunas}
                for versao, s in (("linear", linear[:, k]), ("não linear", curva[:, k])):
                    ref, razao_peso, razao_s = razoes(w, s)
                    diferenca = np.abs(razao_peso - razao_s)
                    linhas_razoes += [{"ano": a, "indice": nome, "versao": versao, "referencia": PRIVACOES[ref],
                                       "privacao": p, "razao_peso": razao_peso[j], "razao_s": razao_s[j],
                                       "diferenca": diferenca[j]} for j, p in enumerate(PRIVACOES)]
                    distancias.append({"ano": a, "indice": nome, "versao": versao, "referencia": PRIVACOES[ref],
                                       "d_m": diferenca.max(), "privacao_do_d_m": PRIVACOES[int(diferenca.argmax())]})
            medidas += [{"ano": a, "indice": nome, "privacao": p, "dimensao": DIMENSAO[p],
                         **{c: v[j] for c, v in colunas.items()}} for j, p in enumerate(PRIVACOES)]
    ordem = ["ano", "indice", "privacao", "dimensao", "peso", "parte_do_valor", "parte_do_valor_pela_populacao",
             "parte_da_variacao", "s_linear", "s_linear_dividido_pela_soma", "s_nao_linear",
             "s_nao_linear_dividido_pela_soma", "janela"]
    return {"contribuicao": pd.DataFrame(medidas)[ordem], "contribuicao_razoes": pd.DataFrame(linhas_razoes),
            "contribuicao_distancia": pd.DataFrame(distancias)}


def le_entradas():
    """Privações, índices, pesos das somas e população, na ordem dos municípios de MUN."""
    dados = {a: censo(a).reindex(MUN.index) for a in ANOS}
    X = {a: privacoes(dados[a])[PRIVACOES].to_numpy(float) for a in ANOS}
    d = pd.read_csv(RES_OTIMIZACAO / "indices.csv")
    V = {a: d[d.ano == a].set_index("cod_ibge").reindex(MUN.index)[INDICES].to_numpy(float) for a in ANOS}
    p = pd.read_csv(RES_OTIMIZACAO / "pesos.csv").set_index(["metodo", "base", "privacao"]).peso
    pesos = {nome: np.array([p[nome, base, j] for j in PRIVACOES]) for nome, base in SOMAS.items()}
    return X, V, pesos, {a: dados[a].populacao.to_numpy(float) for a in ANOS}


if __name__ == "__main__":
    RES_COMPARACAO.mkdir(parents=True, exist_ok=True)
    X, V, pesos, populacao = le_entradas()
    for a in ANOS:
        for nome, w in pesos.items():
            assert np.allclose(X[a] @ w, V[a][:, INDICES.index(nome)], rtol=0, atol=1e-9)

    tabelas = calcula_contribuicoes(X, V, pesos, populacao)
    parcelas, escore = parcelas_do_bod(X)
    gravado = 1 - np.concatenate([V[a][:, INDICES.index("BoD")] for a in ANOS])
    assert np.allclose(escore, gravado, rtol=0, atol=1e-7) and np.allclose(parcelas.sum(axis=1), 1)
    tabelas["contribuicao_bod"] = tabela_do_bod(parcelas)

    t = tabelas["contribuicao"]
    assert np.allclose(t[t.indice.isin(list(SOMAS))].groupby(["ano", "indice"]).parte_da_variacao.sum(), 1, rtol=0,
                       atol=1e-12)
    for nome, tabela in tabelas.items():
        tabela.to_csv(RES_COMPARACAO / f"{nome}.csv", index=False)
        print(f"\n== {nome}.csv")
        print(tabela.round(3).to_string(index=False))
    print(f"\njanela no fim da grade ({JANELAS[-1]:.2f}): {int((t.janela == JANELAS[-1]).sum())} de {len(t)}; "
          f"no começo ({JANELAS[0]:.2f}): {int((t.janela == JANELAS[0]).sum())}")
