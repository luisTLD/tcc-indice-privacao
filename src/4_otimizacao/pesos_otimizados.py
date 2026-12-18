"""Pesos por otimização: BoD com restrição, máxima estabilidade (MaxS) e informação retida máxima (MaxIR), ao lado dos
pesos iguais, do AHP e do TOPSIS, nos Censos de 2000, 2010 e 2022. Leva de 3 a 11 minutos (a maior parte é a MaxS).

Dados: as 6 privações em % (maior = pior), sem outra normalização: já estão na mesma unidade e no mesmo sentido.
Dimensões: renda (pobres), serviços (água, esgoto, lixo) e educação (analfabetismo, fundamental).

Índices (todos com maior = pior):
- pesos iguais: I = soma de w_j x_j, w = (1/3; 1/9 para cada um dos 3 serviços; 1/6 para cada um dos 2 de educação);
- AHP: a mesma soma com os pesos do grupo de julgadores (ahp_pesos.csv);
- TOPSIS: a nota com pesos iguais e referência nos 3 Censos (topsis_notas.csv);
- BoD (Benefit of the Doubt, D'Angelo et al. 2025, eq. 9 a 11): para cada município e Censo i,
  CI_i = máx soma_j w_j a_ij, a_ij = 100 - x_ij (o que o município tem: o BoD sempre maximiza), sujeito a
  soma_j w_j a_kj <= 1 para os 2.559 pares município-Censo k (fronteira comum aos 3 Censos), w_j >= 0 e participação de
  cada dimensão no escore do próprio município entre os limites (sem essa restrição o escore vira o melhor indicador do
  município). Índice de privação BoD = 1 - CI_i (0 = na fronteira). Programa linear (scipy linprog, HiGHS);
- MaxS (máxima estabilidade, D'Angelo et al. 2025, eq. 12 e 13): pesos comuns que minimizam a diferença média de
  posição para os índices de REFERENCIAS_MAXS, na média dos 3 Censos; evolução diferencial, porque a função de posições
  não tem gradiente e o SLSQP não sai do ponto inicial;
- MaxIR (informação retida máxima; medida ave de Libório et al. 2026, eq. 12): pesos comuns que maximizam a média dos
  quadrados das correlações de Pearson do índice com as 6 privações, na média dos 3 Censos; SLSQP a partir de N_INICIOS
  pontos sorteados, conferido pela evolução diferencial.
Restrições de MaxS e MaxIR: pesos >= 0, somam 1, e a soma dos pesos de cada dimensão fica entre os limites. As duas
funções objetivo não mudam se todos os pesos forem multiplicados pelo mesmo número; por isso a evolução diferencial
procura pesos em [0, 1] com as restrições das dimensões escritas como participação (0,2 soma(w) <= W_d <= 0,5 soma(w)),
e o resultado é dividido pela soma.
Também os pesos de MaxS e MaxIR otimizados em cada Censo separado, só para ver se mudam no tempo.

Os limites das dimensões, 0,2 e 0,5, estão em src/comum/config.py (LIM_DIM); calcula_indices aceita outros.
Lê dados/tratados/alvos_censo.csv e, em resultados/3_indices/, ahp_pesos.csv e topsis_notas.csv. Grava, em
resultados/4_otimizacao/:
- pesos.csv             os pesos comuns de cada método, nos 3 Censos juntos e em cada um
- indices.csv           os 6 índices de cada município em cada Censo
- bod_participacao.csv  a participação das dimensões no BoD e quantos municípios estão na fronteira
- otimizacao.csv        o valor de cada função objetivo, ao lado do melhor de N_SORTEIO vetores de pesos sorteados
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, differential_evolution, linprog, minimize
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import LIM_DIM, RES_INDICES, RES_OTIMIZACAO, SEMENTE   # noqa: E402
from indices import (ANOS, DIMENSAO, DIMENSOES, MUN, PESOS_IGUAIS, PRIVACOES, censo, indice_pesos_iguais,   # noqa: E402
                     privacoes, topsis)

REFERENCIAS_MAXS = ["iguais", "AHP", "TOPSIS", "BoD"]  # índices de referência da máxima estabilidade
N_INICIOS = 200                                        # pontos de partida do SLSQP no MaxIR
N_SORTEIO = 20000                                      # vetores sorteados para a conferência por força bruta
JUNTOS, FIXO = "3 Censos", "fixo"                      # coluna base de pesos.csv
GRUPOS = [[j for j, p in enumerate(PRIVACOES) if DIMENSAO[p] == d] for d in DIMENSOES]   # colunas de cada dimensão
assert GRUPOS == [[0], [1, 2, 3], [4, 5]]


# ------------------------------------------------------------------------------------------------ BoD
def bod(A_aval, A_ref, grupos, limites, metodo="highs-ds"):
    """BoD com restrição de participação das dimensões. A_aval: linhas avaliadas; A_ref: a fronteira (todas as
    linhas). Devolve o escore CI (0 a 1, maior = melhor) e os pesos de cada linha avaliada."""
    A_aval, A_ref = np.asarray(A_aval, float), np.asarray(A_ref, float)
    n = A_ref.shape[1]
    lo, hi = limites
    ci, pesos = np.empty(len(A_aval)), np.empty((len(A_aval), n))
    for i, a in enumerate(A_aval):
        linhas = [A_ref]
        for g in grupos:                               # lo*(a.w) <= soma em g de a_j w_j <= hi*(a.w)
            ag = np.zeros(n)
            ag[g] = a[g]
            linhas += [(lo * a - ag)[None], (ag - hi * a)[None]]
        A_ub = np.vstack(linhas)
        b_ub = np.r_[np.ones(len(A_ref)), np.zeros(2 * len(grupos))]
        r = linprog(-a, A_ub=A_ub, b_ub=b_ub, bounds=[(0, None)] * n, method=metodo)
        assert r.status == 0, r.message
        ci[i], pesos[i] = -r.fun, r.x
    return ci, pesos


def participacao_das_dimensoes(A, ci, pesos):
    """Parte do escore do BoD que vem de cada dimensão, por linha."""
    return np.column_stack([(pesos[:, g] * A[:, g]).sum(axis=1) for g in GRUPOS]) / ci[:, None]


def confere_bod(A, ci, pesos, participacao, limites):
    """Os resultados respeitam a fronteira e os limites, e 30 linhas sorteadas dão o mesmo por outro algoritmo."""
    assert (A @ pesos.T <= 1 + 1e-7).all()
    assert (participacao >= limites[0] - 1e-7).all() and (participacao <= limites[1] + 1e-7).all()
    assert np.allclose((pesos * A).sum(axis=1), ci) and (ci <= 1 + 1e-9).all() and np.isclose(ci.max(), 1)
    k30 = np.random.default_rng(SEMENTE).choice(len(A), 30, replace=False)
    assert np.allclose(bod(A[k30], A, GRUPOS, limites, metodo="highs-ipm")[0], ci[k30], atol=1e-7)


# ------------------------------------------------------------------------------------------------ funções objetivo
def posicoes(v):
    return rankdata(v, method="average")


def incerteza(w, X, refs):
    """Média, nos Censos e nos índices de referência, da diferença média de posição (D'Angelo et al. 2025, eq. 12)."""
    w = np.asarray(w, float)
    return float(np.mean([np.mean(np.abs(posicoes(X[a] @ w) - r)) for a in X for r in refs[a]]))


def info_retida_dos_pesos(w, covariancias):
    """Média dos quadrados das correlações de Pearson entre o índice de pesos w e cada privação (medida ave de Libório et
    al. 2026, eq. 12), na média dos Censos. covariancias: {Censo: matriz de covariância das privações}."""
    w = np.asarray(w, float)
    out = []
    for C in covariancias.values():
        Cw = C @ w
        out.append(np.mean(Cw ** 2 / ((w @ Cw) * np.diag(C))))
    return float(np.mean(out))


# ------------------------------------------------------------------------------------------------ pesos comuns
def restricoes_da_evolucao(limites):
    """Restrições lineares para a evolução diferencial, com w em [0, 1]: participação de cada dimensão entre os limites e
    soma(w) >= 0,05 (só para afastar o vetor nulo; o resultado é dividido pela soma)."""
    lo, hi = limites
    M, lb, ub = [], [], []
    for g in GRUPOS:
        e = np.zeros(6)
        e[g] = 1
        M += [e - lo, e - hi]
        lb += [0, -np.inf]
        ub += [np.inf, 0]
    M.append(np.ones(6))
    lb.append(0.05)
    ub.append(np.inf)
    return LinearConstraint(np.array(M), lb, ub)


def respeita_restricoes(w, limites=LIM_DIM, tol=1e-7):
    w = np.asarray(w, float)
    dim = [w[g].sum() for g in GRUPOS]
    return (w >= -tol).all() and abs(w.sum() - 1) < tol and all(limites[0] - tol <= d <= limites[1] + tol for d in dim)


def sorteia_pesos(n, rng, limites=LIM_DIM):
    """n vetores de pesos que respeitam as restrições: dimensões por Dirichlet(1, 1, 1) dentro dos limites e, dentro de
    cada dimensão, Dirichlet(1, ..., 1)."""
    out = []
    while sum(len(o) for o in out) < n:
        d = rng.dirichlet(np.ones(3), size=4 * n)
        d = d[((d >= limites[0]) & (d <= limites[1])).all(axis=1)]
        s, e = rng.dirichlet(np.ones(3), size=len(d)), rng.dirichlet(np.ones(2), size=len(d))
        out.append(np.column_stack([d[:, 0], d[:, [1]] * s, d[:, [2]] * e]))
    return np.vstack(out)[:n]


def evolucao_diferencial(f, limites, semente):
    """Minimiza f com as restrições das dimensões. Devolve os pesos (soma 1) e como foi a busca."""
    t0 = time.time()
    r = differential_evolution(f, bounds=[(0, 1)] * 6, constraints=restricoes_da_evolucao(limites), seed=semente,
                               popsize=25, maxiter=1000, tol=1e-10, polish=False)
    w = r.x / r.x.sum()
    return w, {"nit": r.nit, "nfev": r.nfev, "sucesso": bool(r.success), "segundos": round(time.time() - t0, 1)}


def pesos_maxs(X, refs, limites=LIM_DIM, semente=SEMENTE):
    """Pesos de máxima estabilidade. X: {Censo: privações}; refs: {Censo: [posições em cada índice de referência]}."""
    return evolucao_diferencial(lambda w: incerteza(w / w.sum(), X, refs), limites, semente)


def pesos_maxir(covariancias, limites=LIM_DIM, semente=SEMENTE):
    """Pesos de informação retida máxima, pelo melhor SLSQP entre N_INICIOS pontos de partida."""
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    for g in GRUPOS:
        cons += [{"type": "ineq", "fun": lambda w, g=g: w[g].sum() - limites[0]},
                 {"type": "ineq", "fun": lambda w, g=g: limites[1] - w[g].sum()}]
    t0, melhor = time.time(), None
    for w0 in sorteia_pesos(N_INICIOS, np.random.default_rng(semente), limites):
        r = minimize(lambda w: -info_retida_dos_pesos(w, covariancias), w0, method="SLSQP", bounds=[(0, 1)] * 6,
                     constraints=cons, options={"ftol": 1e-12, "maxiter": 1000})
        if r.success and respeita_restricoes(r.x, limites, 1e-6) and (melhor is None or r.fun < melhor.fun):
            melhor = r
    w = np.clip(melhor.x, 0, None)
    w = w / w.sum()
    return w, {"nit": int(melhor.nit), "nfev": int(melhor.nfev), "sucesso": True, "segundos": round(time.time() - t0, 1)}


# ------------------------------------------------------------------------------------------------ os seis índices
def calcula_indices(X, pesos_fixos, limites=LIM_DIM, nota_topsis=None, por_censo=True):
    """Os 6 índices em cada Censo, com os pesos otimizados dentro dos limites das dimensões.

    X: {Censo: matriz municípios por 6 privações, em %}; pesos_fixos: {"iguais": w, "AHP": w}; limites: menor e maior
    participação de uma dimensão; nota_topsis: {Censo: notas já calculadas} (sem ela, o TOPSIS de pesos iguais é
    calculado aqui); por_censo: otimizar também em cada Censo separado.
    Devolve {"indices": {Censo: {índice: valores}}, "pesos": {(método, base): w}, "otimizacao": [linhas da tabela],
    "bod": {"escore", "pesos", "participacao"}}, as três do BoD com os Censos empilhados na ordem de X.
    """
    anos, todos = tuple(X), np.vstack(list(X.values()))
    n = len(X[anos[0]])
    if nota_topsis is None:
        nota_topsis = {a: topsis(X[a], pesos_fixos["iguais"], todos) for a in anos}
    ind = {a: {**{nome: X[a] @ w for nome, w in pesos_fixos.items()}, "TOPSIS": nota_topsis[a]} for a in anos}
    pesos = {(nome, FIXO): w for nome, w in pesos_fixos.items()}

    t0 = time.time()
    A = 100 - todos                                      # o que o município tem (maior = melhor)
    ci, pesos_bod = bod(A, A, GRUPOS, limites)
    segundos = round(time.time() - t0, 1)
    participacao = participacao_das_dimensoes(A, ci, pesos_bod)
    confere_bod(A, ci, pesos_bod, participacao, limites)
    for i, a in enumerate(anos):
        ind[a]["BoD"] = 1 - ci[i * n:(i + 1) * n]
    print(f"BoD: {len(A)} programas lineares em {segundos} s; fronteira, limites e segunda conta (HiGHS-IPM): ok")

    refs = {a: [posicoes(ind[a][f]) for f in REFERENCIAS_MAXS] for a in anos}
    cov = {a: np.cov(X[a].T) for a in anos}
    otimizacao, sorteio = [], sorteia_pesos(N_SORTEIO, np.random.default_rng(SEMENTE + 1), limites)
    for base, quais in [(JUNTOS, anos)] + ([(str(a), (a,)) for a in anos] if por_censo else []):
        Xb, refs_b, cov_b = {a: X[a] for a in quais}, {a: refs[a] for a in quais}, {a: cov[a] for a in quais}
        w_s, busca_s = pesos_maxs(Xb, refs_b, limites)
        w_i, busca_i = pesos_maxir(cov_b, limites)
        w_i_de, _ = evolucao_diferencial(lambda w: -info_retida_dos_pesos(w / w.sum(), cov_b), limites, SEMENTE)
        assert respeita_restricoes(w_s, limites) and respeita_restricoes(w_i, limites)
        u, u_sorteio = incerteza(w_s, Xb, refs_b), min(incerteza(w, Xb, refs_b) for w in sorteio)
        ir, ir_de = info_retida_dos_pesos(w_i, cov_b), info_retida_dos_pesos(w_i_de, cov_b)
        ir_sorteio = max(info_retida_dos_pesos(w, cov_b) for w in sorteio)
        assert u <= u_sorteio + 1e-9, (base, u, u_sorteio)             # a busca não perde para o sorteio
        assert ir >= max(ir_de, ir_sorteio) - 1e-6, (base, ir, ir_de, ir_sorteio)
        pesos["MaxS", base], pesos["MaxIR", base] = w_s, w_i
        otimizacao += [{"metodo": "MaxS", "base": base, "objetivo": "incerteza da ordem (menor melhor)", "valor": u,
                        "melhor_do_sorteio": u_sorteio, "solver": "differential_evolution", **busca_s},
                       {"metodo": "MaxIR", "base": base, "objetivo": "informação retida (maior melhor)", "valor": ir,
                        "melhor_do_sorteio": ir_sorteio, "evolucao_diferencial": ir_de, "solver": "SLSQP", **busca_i}]
        print(f"{base}: MaxS {u:.3f} (sorteio {u_sorteio:.3f}, {busca_s['segundos']} s); "
              f"MaxIR {ir:.4f} (evolução diferencial {ir_de:.4f}, sorteio {ir_sorteio:.4f})")
    for a in anos:
        ind[a]["MaxS"] = X[a] @ pesos["MaxS", JUNTOS]
        ind[a]["MaxIR"] = X[a] @ pesos["MaxIR", JUNTOS]
    return {"indices": ind, "pesos": pesos, "otimizacao": otimizacao,
            "bod": {"escore": ci, "pesos": pesos_bod, "participacao": participacao}}


def tabela_pesos(pesos):
    return pd.DataFrame([{"metodo": metodo, "base": base, "privacao": j, "dimensao": DIMENSAO[j], "peso": p}
                         for (metodo, base), w in pesos.items() for j, p in zip(PRIVACOES, w)])


def tabela_bod(resultado_bod, anos=ANOS, limites=LIM_DIM):
    """Quartis da participação de cada dimensão, parte dos municípios em cada limite e municípios na fronteira."""
    ci, participacao = resultado_bod["escore"], resultado_bod["participacao"]
    n, linhas = len(ci) // len(anos), []
    for i, a in enumerate(anos):
        do_ano = slice(i * n, (i + 1) * n)
        for k, d in enumerate(DIMENSOES):
            p = participacao[do_ano, k]
            q = np.quantile(p, [0.25, 0.5, 0.75])
            linhas.append({"ano": a, "dimensao": d, "q1": q[0], "mediana": q[1], "q3": q[2],
                           "no_limite_inferior": float(np.mean(p < limites[0] + 1e-6)),
                           "no_limite_superior": float(np.mean(p > limites[1] - 1e-6))})
        linhas.append({"ano": a, "dimensao": "na fronteira (CI = 1)", "municipios": int(np.sum(ci[do_ano] > 1 - 1e-7))})
    return pd.DataFrame(linhas)


def tabela_indices(indices):
    return pd.concat([pd.DataFrame({"cod_ibge": MUN.index, "municipio": MUN.nome.to_numpy(),
                                    "cod_intermediaria": MUN.cod_intermediaria.to_numpy(),
                                    "regiao": MUN.intermediaria.to_numpy(), "ano": a, **do_ano})
                      for a, do_ano in indices.items()])


if __name__ == "__main__":
    RES_OTIMIZACAO.mkdir(parents=True, exist_ok=True)
    dados = {a: censo(a) for a in ANOS}
    X = {a: privacoes(dados[a])[PRIVACOES].to_numpy(float) for a in ANOS}
    assert all(x.shape == (853, 6) and np.isfinite(x).all() for x in X.values())
    ahp = pd.read_csv(RES_INDICES / "ahp_pesos.csv")
    pesos_fixos = {"iguais": PESOS_IGUAIS[PRIVACOES].to_numpy(float),
                   "AHP": ahp[ahp.julgador == "grupo"].set_index("privacao").peso_ahp[PRIVACOES].to_numpy(float)}
    assert all(respeita_restricoes(w) for w in pesos_fixos.values())

    # as notas do TOPSIS são as que a etapa 3 gravou; aqui só se confere que são destes dados
    notas = pd.read_csv(RES_INDICES / "topsis_notas.csv").set_index("cod_ibge").reindex(MUN.index)
    nota_topsis = {a: notas[f"topsis_{a}"].to_numpy(float) for a in ANOS}
    for a in ANOS:
        assert np.allclose(nota_topsis[a], topsis(X[a], pesos_fixos["iguais"], np.vstack(list(X.values()))))
        assert np.allclose(X[a] @ pesos_fixos["iguais"],
                           np.asarray(indice_pesos_iguais(dados[a].reindex(MUN.index)), float))
    assert np.allclose(X[2022] @ pesos_fixos["iguais"], notas.indice_2022)

    r = calcula_indices(X, pesos_fixos, nota_topsis=nota_topsis)
    pesos, otimizacao, participacao = tabela_pesos(r["pesos"]), pd.DataFrame(r["otimizacao"]), tabela_bod(r["bod"])
    pesos.to_csv(RES_OTIMIZACAO / "pesos.csv", index=False)
    otimizacao.to_csv(RES_OTIMIZACAO / "otimizacao.csv", index=False)
    participacao.to_csv(RES_OTIMIZACAO / "bod_participacao.csv", index=False)
    tabela_indices(r["indices"]).to_csv(RES_OTIMIZACAO / "indices.csv", index=False)

    print("\n== pesos.csv (3 Censos e fixos)")
    print(pesos[pesos.base.isin([FIXO, JUNTOS])].pivot(index="privacao", columns="metodo", values="peso")
          .reindex(PRIVACOES).round(3).to_string())
    print("\n== otimizacao.csv")
    print(otimizacao.round(4).to_string(index=False))
    print("\n== bod_participacao.csv")
    print(participacao.round(3).to_string(index=False))
