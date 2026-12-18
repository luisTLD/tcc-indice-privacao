"""Pesos das privações pelo AHP e a ordenação com esses pesos, ao lado da ordenação de pesos iguais.

AHP (Analytic Hierarchy Process, Saaty 1980): o julgador compara os critérios dois a dois, na escala de 1 (igual
importância) a 9 (importância extrema); das comparações saem os pesos.

Estrutura (a mesma do índice de privação): 3 dimensões (renda, serviços, educação) e os indicadores dentro de cada uma.
São 3 matrizes e 7 comparações por julgador: 3 entre as dimensões; 3 dentro de serviços (água, esgoto, lixo); 1 dentro
de educação (alfabetização, fundamental). A renda tem um só indicador (% de pobres).
Conta:
  1. matriz recíproca: se a vale v contra b, b vale 1/v contra a;
  2. pesos = autovetor principal da matriz, normalizado para somar 1;
  3. índice de consistência IC = (lambda_max - n) / (n - 1); razão de consistência RC = IC / 0,58 nas matrizes de 3
     (com 2 critérios a matriz é sempre consistente: RC = 0);
  4. peso final do indicador = peso da dimensão * peso dele dentro da dimensão;
  5. vários julgadores: média geométrica de cada comparação; a conta é refeita na matriz do grupo.

Lê dados/julgamentos/ahp_julgamentos.csv (uma linha por comparação e por julgador; julgador por código, sem nome),
dados/tratados/alvos_censo.csv e, só para conferir, as tabelas do topsis.py em resultados/3_indices/. Sem julgamentos,
nada é calculado nem gravado. Grava, em resultados/3_indices/:
- ahp_matrizes.csv      pesos, lambda_max, IC e RC de cada matriz, por julgador e no grupo
- ahp_pesos.csv         o peso final das 6 privações, ao lado do peso igual
- ahp_concordancia.csv  o quanto a ordem de 2022 muda com os pesos do AHP, no índice e no TOPSIS
- ahp_mg.csv            o índice e o TOPSIS de Minas Gerais em cada Censo, com os pesos do AHP e com os iguais
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import JULGAMENTOS, RAIZ, RES_INDICES      # noqa: E402
from indices import ANOS, DIMENSAO, MUN, PESOS_IGUAIS, PRIVACOES, censo, compara_ordens, privacoes, topsis   # noqa: E402

ENTRADA = JULGAMENTOS / "ahp_julgamentos.csv"
COLUNAS = ["julgador", "data", "matriz", "criterio_a", "criterio_b", "mais_importante", "intensidade"]
MATRIZES = {"dimensões": ["renda", "serviços", "educação"], "serviços": ["água", "esgoto", "lixo"],
            "educação": ["alfabetização", "fundamental"]}
PRIVACAO = {"renda": "pobres", "água": "sem_agua", "esgoto": "sem_esgoto", "lixo": "sem_lixo",
            "alfabetização": "analf", "fundamental": "sem_fund"}
INDICE_ALEATORIO = {2: 0.0, 3: 0.58}                   # Saaty (1980), matrizes de 2 e de 3
GRUPO = "grupo"


# ---------------------------------------------------------------- a conta do AHP
def pesos_ahp(A):
    """Pesos (autovetor principal, soma 1), lambda_max, IC e RC de uma matriz recíproca de comparações."""
    A = np.asarray(A, float)
    n = len(A)
    assert (A > 0).all() and np.allclose(A * A.T, 1), "a matriz de comparações tem de ser positiva e recíproca"
    valores, vetores = np.linalg.eig(A)
    k = int(np.argmax(valores.real))
    w = np.abs(vetores[:, k].real)
    lambda_max = float(valores[k].real)
    ic = (lambda_max - n) / (n - 1)
    assert ic > -1e-9                                   # numa matriz recíproca positiva, lambda_max >= n
    ic = max(ic, 0.0)
    return w / w.sum(), lambda_max, ic, (ic / INDICE_ALEATORIO[n] if INDICE_ALEATORIO[n] else 0.0)


def pesos_finais(matrizes):
    """Peso final das 6 privações: peso da dimensão * peso do indicador dentro dela. matrizes: {nome: A}."""
    da_dimensao = dict(zip(MATRIZES["dimensões"], pesos_ahp(matrizes["dimensões"])[0]))
    out = {PRIVACAO["renda"]: da_dimensao["renda"]}
    for dim in ("serviços", "educação"):
        for criterio, peso in zip(MATRIZES[dim], pesos_ahp(matrizes[dim])[0]):
            out[PRIVACAO[criterio]] = da_dimensao[dim] * peso
    return pd.Series(out)[PRIVACOES]


def matriz_do_grupo(julgadores):
    """Média geométrica de cada comparação entre os julgadores."""
    return {nome: np.exp(np.mean([np.log(m[nome]) for m in julgadores.values()], axis=0)) for nome in MATRIZES}


# ---------------------------------------------------------------- entrada e tabelas
def le_julgamentos(origem):
    """Lê o arquivo de julgamentos e devolve {julgador: {matriz: A}}. Para com mensagem clara se algo estiver errado."""
    j = pd.read_csv(origem, dtype=str, keep_default_na=False)
    assert list(j.columns) == COLUNAS, f"colunas esperadas: {COLUNAS}"
    j = j.apply(lambda c: c.str.strip())
    out = {}
    for jul, g in j.groupby("julgador", sort=True):
        assert re.fullmatch(r"J\d+", jul), f"julgador '{jul}': usar um código (J1, J2, ...), sem nome"
        assert set(g.matriz) <= set(MATRIZES), f"{jul}: matriz desconhecida em {sorted(set(g.matriz) - set(MATRIZES))}"
        out[jul] = {}
        for nome, crit in MATRIZES.items():
            A, pares = np.ones((len(crit), len(crit))), set()
            for r in g[g.matriz == nome].itertuples():
                a, b = r.criterio_a, r.criterio_b
                assert a in crit and b in crit and a != b, f"{jul}, {nome}: par inválido ({a}, {b})"
                assert frozenset((a, b)) not in pares, f"{jul}, {nome}: par repetido ({a}, {b})"
                pares.add(frozenset((a, b)))
                if r.mais_importante == "igual":
                    assert r.intensidade in ("", "1"), f"{jul}, {nome}, ({a}, {b}): 'igual' vai com intensidade 1"
                    v = 1.0
                else:
                    assert r.mais_importante in (a, b), f"{jul}, {nome}, ({a}, {b}): mais_importante = {a}, {b} ou igual"
                    assert r.intensidade in list("123456789"), f"{jul}, {nome}, ({a}, {b}): intensidade inteira de 1 a 9"
                    v = float(r.intensidade) if r.mais_importante == a else 1 / float(r.intensidade)
                A[crit.index(a), crit.index(b)], A[crit.index(b), crit.index(a)] = v, 1 / v
            falta = len(crit) * (len(crit) - 1) // 2 - len(pares)
            assert falta == 0, f"{jul}, {nome}: faltam {falta} comparações"
            out[jul][nome] = A
    return out


def tabelas_de_pesos(julgadores):
    """Pesos de cada julgador e do grupo nas 3 matrizes; o peso final das 6 privações, ao lado do peso igual; e os pesos
    finais do grupo."""
    todos = {**julgadores, GRUPO: matriz_do_grupo(julgadores)}
    por_matriz, finais = [], []
    for jul, matrizes in todos.items():
        for nome, crit in MATRIZES.items():
            w, lambda_max, ic, rc = pesos_ahp(matrizes[nome])
            por_matriz += [{"julgador": jul, "matriz": nome, "criterio": c, "peso": w[i], "lambda_max": lambda_max,
                            "ic": ic, "rc": rc} for i, c in enumerate(crit)]
        wf = pesos_finais(matrizes)
        finais += [{"julgador": jul, "privacao": p, "dimensao": DIMENSAO[p], "peso_ahp": wf[p],
                    "peso_igual": PESOS_IGUAIS[p]} for p in PRIVACOES]
    return pd.DataFrame(por_matriz), pd.DataFrame(finais), pesos_finais(todos[GRUPO])


def compara_com_pesos_iguais(w):
    """A ordem de 2022 e o valor de Minas Gerais com os pesos w, ao lado dos pesos iguais: (concordância, Minas)."""
    dados = {a: censo(a) for a in ANOS}
    X = {a: privacoes(dados[a]) for a in ANOS}
    populacao = {a: dados[a].populacao.reindex(MUN.index) for a in ANOS}
    referencia = pd.concat([X[a] for a in ANOS])

    def indice(ano, pesos):
        return pd.Series(np.asarray(X[ano].mul(pesos).sum(axis=1), float), MUN.index)

    def nota(ano, pesos):
        return pd.Series(topsis(X[ano], pesos[list(X[ano].columns)], referencia), MUN.index)

    indice_ahp, indice_igual = indice(2022, w), indice(2022, PESOS_IGUAIS)
    nota_ahp, nota_igual = nota(2022, w), nota(2022, PESOS_IGUAIS)
    concordancia = pd.DataFrame([
        compara_ordens("índice com pesos do AHP × índice de pesos iguais, Censo 2022", indice_ahp, indice_igual),
        compara_ordens("TOPSIS com pesos do AHP × TOPSIS de pesos iguais, Censo 2022", nota_ahp, nota_igual),
        compara_ordens("índice × TOPSIS, os dois com pesos do AHP, Censo 2022", indice_ahp, nota_ahp)])
    minas = pd.DataFrame([{"ano": a, "indice_ahp_mg": float(np.average(indice(a, w), weights=populacao[a])),
                           "topsis_ahp_mg": float(np.average(nota(a, w), weights=populacao[a])),
                           "indice_igual_mg": float(np.average(indice(a, PESOS_IGUAIS), weights=populacao[a])),
                           "topsis_igual_mg": float(np.average(nota(a, PESOS_IGUAIS), weights=populacao[a]))}
                          for a in ANOS])
    return concordancia, minas


def confere_com_topsis():
    """Com os pesos iguais, as contas daqui têm de reproduzir o que o topsis.py gravou: acusa tabela de outra rodada."""
    concordancia, minas = compara_com_pesos_iguais(PESOS_IGUAIS)
    gravado = pd.read_csv(RES_INDICES / "topsis_mg.csv")
    assert (np.allclose(minas.topsis_ahp_mg, gravado.nota_topsis_mg)
            and np.allclose(minas.indice_ahp_mg, gravado.indice_privacao_mg)), "topsis_mg.csv não é desta rodada"
    linha, aqui = pd.read_csv(RES_INDICES / "topsis_concordancia.csv").iloc[0], concordancia.iloc[2]
    assert (abs(aqui.spearman - linha.spearman) < 1e-12
            and aqui.tres_piores_em_comum_de_39 == linha.tres_piores_em_comum_de_39), \
        "topsis_concordancia.csv não é desta rodada"


if __name__ == "__main__":
    confere_com_topsis()
    julgadores = le_julgamentos(ENTRADA)
    if not julgadores:
        velhos = sorted(p.name for p in RES_INDICES.glob("ahp_*.csv"))
        assert not velhos, f"não há julgamentos, mas há resultados antigos do AHP em resultados/3_indices: {velhos}"
        print(f"sem julgamentos em {ENTRADA.relative_to(RAIZ).as_posix()}: os pesos do AHP não foram calculados e nada "
              "foi gravado")
    else:
        RES_INDICES.mkdir(parents=True, exist_ok=True)
        por_matriz, finais, w_grupo = tabelas_de_pesos(julgadores)
        assert abs(w_grupo.sum() - 1) < 1e-12 and (w_grupo > 0).all()
        concordancia, minas = compara_com_pesos_iguais(w_grupo)
        print(f"julgadores: {len(julgadores)} ({', '.join(julgadores)})")
        for nome, tabela in (("matrizes", por_matriz), ("pesos", finais), ("concordancia", concordancia), ("mg", minas)):
            tabela.to_csv(RES_INDICES / f"ahp_{nome}.csv", index=False)
            print(f"\n== ahp_{nome}.csv")
            print(tabela.round(3).to_string(index=False))
