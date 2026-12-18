"""O que muda nos resultados se os limites das dimensões forem outros? Leva cerca de 15 minutos, com oito processos.

Nos índices otimizados, cada dimensão (renda, serviços e educação) fica entre 20% e 50% do total. Esses limites são uma
escolha. Aqui os três índices otimizados (BoD, MaxS e MaxIR) são refeitos por inteiro com oito pares de limites (LIMITES),
do mais apertado até nenhum limite. Dois deles mudam só o limite de baixo ou só o de cima, para ver qual dos dois manda.
Sem limite, o BoD tende a pôr tudo no melhor indicador de cada município: serve de extremo, não de alternativa.

As contas são as de src/4_otimizacao/pesos_otimizados.py, com as mesmas sementes e os mesmos parâmetros. Na MaxS, o BoD que
entra como referência é o dos mesmos limites. O caso de 0,20 a 0,50 tem de repetir as tabelas já gravadas, e o programa
para se não repetir. Cada busca é feita outra vez com uma segunda semente, para ver se chega ao mesmo lugar.

Sete conclusões do trabalho são testadas em cada par de limites (ver conclusoes): valem ou não valem, com o número.

Lê dados/tratados/alvos_censo.csv e as tabelas de resultados/3_indices/, 4_otimizacao/ e 5_comparacao/ (do medidas.py).
Grava, em resultados/5_comparacao/, quando os oito casos terminam:
- limites_pesos.csv         os pesos de MaxS e MaxIR e as dimensões que encostam num limite
- limites_bod.csv           a participação das dimensões no BoD e os municípios na fronteira
- limites_medidas.csv       as medidas dos seis índices em cada Censo e a concordância com os pesos iguais
- limites_estabilidade.csv  o quanto a ordem de cada índice se mantém entre os Censos
- limites_otimizacao.csv    o valor de cada função objetivo, contra o sorteio e contra a segunda semente
- limites_conclusoes.csv    as sete conclusões em cada par de limites
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path += [str(SRC / "comum"), str(SRC / "4_otimizacao")]
import pesos_otimizados as po                                                                     # noqa: E402
from config import LIM_DIM, N_JOBS, RES_COMPARACAO, RES_INDICES, RES_OTIMIZACAO, SEMENTE          # noqa: E402
from indices import ANOS, DIMENSAO, MUN, PESOS_IGUAIS, PRIVACOES, br, censo, privacoes            # noqa: E402
from medidas import INDICES, calcula_medidas                                                      # noqa: E402

# (menor, maior) participação de uma dimensão
LIMITES = [(0.30, 0.40), (0.25, 0.45), (0.20, 0.50), (0.15, 0.55), (0.10, 0.60), (0.0, 1.0), (0.10, 0.50), (0.20, 0.60)]
SEGUNDA_SEMENTE = SEMENTE + 8
ENCOSTA = 1e-4                                        # a menos disso de um limite, a dimensão "encosta" nele
CHAVE = ["limite_inferior", "limite_superior"]

CONCLUSOES = {
    1: "As somas com pesos comuns têm Spearman de 0,99 ou mais com os pesos iguais em 2022",
    2: "O BoD é o que mais se afasta dos pesos iguais na ordem e na lista em 2022",
    3: "A MaxIR põe a renda no limite inferior",
    4: "A MaxS fica mais perto dos pesos iguais do que a MaxIR",
    5: "No BoD de 2022, a mediana da renda encosta no limite superior",
    6: "O Spearman entre Censos é maior que 0,9 em todos os índices",
    7: "Com limite inferior menor que 0,2, a MaxIR põe ainda menos peso na renda"}


def encosta(valor, limites):
    """Em que limite o valor encosta: "inferior", "superior" ou "não"."""
    if abs(valor - limites[0]) < ENCOSTA:
        return "inferior"
    return "superior" if abs(valor - limites[1]) < ENCOSTA else "não"


def le_entradas():
    """Privações, pesos iguais e do AHP, e as notas do TOPSIS, que não dependem dos limites."""
    X = {a: privacoes(censo(a))[PRIVACOES].to_numpy(float) for a in ANOS}
    ahp = pd.read_csv(RES_INDICES / "ahp_pesos.csv")
    pesos_fixos = {"iguais": PESOS_IGUAIS[PRIVACOES].to_numpy(float),
                   "AHP": ahp[ahp.julgador == "grupo"].set_index("privacao").peso_ahp[PRIVACOES].to_numpy(float)}
    notas = pd.read_csv(RES_INDICES / "topsis_notas.csv").set_index("cod_ibge").reindex(MUN.index)
    return X, pesos_fixos, {a: notas[f"topsis_{a}"].to_numpy(float) for a in ANOS}


def calcula_um_limite(limites):
    """Os seis índices com estes limites e, com a segunda semente, as buscas de MaxS e MaxIR de novo."""
    inicio = time.time()
    X, pesos_fixos, nota_topsis = le_entradas()
    r = po.calcula_indices(X, pesos_fixos, limites, nota_topsis, por_censo=False)
    refs = {a: [po.posicoes(r["indices"][a][f]) for f in po.REFERENCIAS_MAXS] for a in ANOS}
    covariancias = {a: np.cov(X[a].T) for a in ANOS}
    w_s, _ = po.pesos_maxs(X, refs, limites, SEGUNDA_SEMENTE)
    w_i, _ = po.pesos_maxir(covariancias, limites, SEGUNDA_SEMENTE)
    r["segunda"] = {"MaxS": (w_s, po.incerteza(w_s, X, refs)), "MaxIR": (w_i, po.info_retida_dos_pesos(w_i, covariancias))}
    r["segundos"] = time.time() - inicio
    return r


# ------------------------------------------------------------------------------------------------ as tabelas
def tabelas_de_um_limite(limites, r, X):
    """As tabelas de um par de limites, sem as colunas dos limites."""
    pesos = po.tabela_pesos({(m, po.JUNTOS): r["pesos"][m, po.JUNTOS] for m in ("MaxS", "MaxIR")}).drop(columns="base")
    pesos["peso_da_dimensao"] = pesos.groupby(["metodo", "dimensao"]).peso.transform("sum")
    pesos["dimensao_encosta"] = [encosta(p, limites) for p in pesos.peso_da_dimensao]

    participacao = po.tabela_bod(r["bod"], limites=limites)
    participacao.insert(5, "mediana_encosta", [None if np.isnan(m) else encosta(m, limites) for m in participacao.mediana])

    m = calcula_medidas({a: pd.DataFrame(r["indices"][a], index=MUN.index)[INDICES] for a in ANOS}, X)
    com_iguais = (m["concordancia"].query("indice_a == 'iguais'").drop(columns="indice_a")
                  .rename(columns={"indice_b": "indice", "spearman": "spearman_com_iguais",
                                   "dif_media_posicao": "dif_media_posicao_com_iguais",
                                   "tres_piores_em_comum_de_39": "tres_piores_em_comum_com_iguais_de_39"}))

    otimizacao = pd.DataFrame(r["otimizacao"])[["metodo", "objetivo", "valor", "melhor_do_sorteio", "evolucao_diferencial",
                                                "nit", "sucesso"]]
    segunda = [r["segunda"][metodo] for metodo in otimizacao.metodo]
    otimizacao["valor_segunda_semente"] = [valor for _, valor in segunda]
    otimizacao["maior_dif_de_peso_segunda_semente"] = [np.abs(w - r["pesos"][metodo, po.JUNTOS]).max()
                                                       for metodo, (w, _) in zip(otimizacao.metodo, segunda)]
    return {"pesos": pesos, "bod": participacao, "medidas": m["qualidade"].merge(com_iguais, "left", ["indice", "ano"]),
            "estabilidade": m["estabilidade"], "otimizacao": otimizacao}


def conclusoes(limites, t):
    """As sete conclusões, com as tabelas de um par de limites: vale, não vale ou não se aplica, e os números."""
    pesos = t["pesos"].pivot(index="privacao", columns="metodo", values="peso").loc[PRIVACOES]
    de_2022 = t["medidas"][t["medidas"].ano == 2022].set_index("indice")
    ordem, lista = de_2022.spearman_com_iguais.drop("iguais"), de_2022.tres_piores_em_comum_com_iguais_de_39.drop("iguais")
    menor_das_somas = ordem[["AHP", "MaxS", "MaxIR"]].min()
    outros_ordem, outros_lista = ordem.drop("BoD"), lista.drop("BoD")
    renda = pesos.MaxIR["pobres"]
    distancia = pesos.sub(PESOS_IGUAIS[PRIVACOES], axis=0).abs().sum()
    mediana = t["bod"].query("ano == 2022 and dimensao == 'renda'").mediana.item()
    entre_censos = t["estabilidade"].loc[t["estabilidade"].spearman.idxmin()]
    linhas = {
        1: (menor_das_somas >= 0.99, f"menor Spearman: {br(menor_das_somas, 4)} ({ordem[['AHP', 'MaxS', 'MaxIR']].idxmin()})"),
        2: (ordem["BoD"] < outros_ordem.min() and lista["BoD"] < outros_lista.min(),
            f"BoD: {br(ordem['BoD'], 3)} e {lista['BoD']:.0f} dos 39; o mais próximo dele: {br(outros_ordem.min(), 3)} "
            f"({outros_ordem.idxmin()}) e {outros_lista.min():.0f} ({outros_lista.idxmin()})"),
        3: (encosta(renda, limites) == "inferior", f"renda: {br(renda, 4)}; limite: {br(limites[0], 2)}"),
        4: (distancia.MaxS < distancia.MaxIR,
            f"soma das diferenças: MaxS {br(distancia.MaxS, 3)}; MaxIR {br(distancia.MaxIR, 3)}"),
        5: (encosta(mediana, limites) == "superior", f"mediana: {br(mediana, 4)}; limite: {br(limites[1], 2)}"),
        6: (entre_censos.spearman > 0.9, f"menor Spearman: {br(entre_censos.spearman, 4)} ({entre_censos.indice}, de "
                                         f"{entre_censos.de} para {entre_censos.para})"),
        7: (renda < LIM_DIM[0] if limites[0] < LIM_DIM[0] else None, f"renda: {br(renda, 4)}; no artigo: {br(LIM_DIM[0], 2)}")}
    return pd.DataFrame([{"numero": n, "conclusao": CONCLUSOES[n],
                          "resultado": "não se aplica" if vale is None else "vale" if vale else "não vale", "numeros": texto}
                         for n, (vale, texto) in linhas.items()])


def confere_limites_do_trabalho(t):
    """Com os limites usados no trabalho, tudo tem de repetir as tabelas das etapas 4 e 5."""
    def igual(minha, gravada, chaves, colunas):
        a, b = minha.set_index(chaves)[colunas].sort_index(), gravada.set_index(chaves)[colunas].sort_index()
        pd.testing.assert_frame_equal(a, b.loc[a.index], check_dtype=False, rtol=0, atol=1e-9)

    le = {n: pd.read_csv(RES_OTIMIZACAO / f"{n}.csv") for n in ("pesos", "otimizacao", "bod_participacao")}
    le |= {n: pd.read_csv(RES_COMPARACAO / f"{n}.csv") for n in ("qualidade", "concordancia", "estabilidade")}
    igual(t["pesos"], le["pesos"][le["pesos"].base == po.JUNTOS], ["metodo", "privacao"], ["peso"])
    igual(t["otimizacao"], le["otimizacao"][le["otimizacao"].base == po.JUNTOS], ["metodo"],
          ["valor", "melhor_do_sorteio", "evolucao_diferencial", "nit"])
    igual(t["bod"], le["bod_participacao"], ["ano", "dimensao"], list(le["bod_participacao"].columns[2:]))
    igual(t["medidas"], le["qualidade"], ["indice", "ano"], ["info_retida", "discriminante", "incerteza_ordem"])
    c = le["concordancia"].query("indice_a == 'iguais'").rename(columns={
        "indice_b": "indice", "spearman": "spearman_com_iguais", "dif_media_posicao": "dif_media_posicao_com_iguais",
        "tres_piores_em_comum_de_39": "tres_piores_em_comum_com_iguais_de_39"})
    igual(t["medidas"].query("indice != 'iguais'"), c, ["indice", "ano"],
          ["spearman_com_iguais", "dif_media_posicao_com_iguais", "tres_piores_em_comum_com_iguais_de_39"])
    igual(t["estabilidade"], le["estabilidade"], ["indice", "de", "para"], list(le["estabilidade"].columns[3:]))


if __name__ == "__main__":
    X = le_entradas()[0]
    inicio, prontas = time.time(), {}
    with ProcessPoolExecutor(min(N_JOBS, len(LIMITES))) as processos:
        tarefas = {processos.submit(calcula_um_limite, limites): limites for limites in LIMITES}
        for tarefa in as_completed(tarefas):
            limites, r = tarefas[tarefa], tarefa.result()
            prontas[limites] = tabelas_de_um_limite(limites, r, X)
            if limites == LIM_DIM:
                confere_limites_do_trabalho(prontas[limites])
                print("os limites do trabalho repetem as tabelas das etapas 4 e 5: ok")
            print(f"pronto: {limites[0]:.2f} a {limites[1]:.2f}, {r['segundos']:.0f} s de conta; "
                  f"{time.time() - inicio:.0f} s desde o começo", flush=True)
    for limites in LIMITES:
        prontas[limites]["conclusoes"] = conclusoes(limites, prontas[limites])

    RES_COMPARACAO.mkdir(parents=True, exist_ok=True)
    for nome in prontas[LIMITES[0]]:
        tabela = pd.concat([prontas[limites][nome].assign(limite_inferior=limites[0], limite_superior=limites[1])
                            for limites in LIMITES])
        tabela = tabela[CHAVE + [c for c in tabela.columns if c not in CHAVE]]
        tabela.to_csv(RES_COMPARACAO / f"limites_{nome}.csv", index=False)
    c = pd.concat([prontas[limites]["conclusoes"].assign(limites=f"{limites[0]:.2f} a {limites[1]:.2f}") for limites in LIMITES])
    print(c[["numero", "limites", "resultado", "numeros"]].sort_values("numero", kind="stable").to_string(index=False))
