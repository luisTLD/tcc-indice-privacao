"""Mede quanto tempo levam o BoD, a MaxS e a MaxIR, e junta os tempos dos outros programas e a descrição da máquina.

Só roda a pedido: não faz parte do rodar_tudo.py, porque o tempo muda a cada rodada e de máquina para máquina.

- BoD, MaxS e MaxIR, com os limites do artigo: N_REPETICOES vezes cada, uma conta de cada vez, num processo só. Vale a
  mediana. Para antes de gravar se os pesos ou o índice não forem os de resultados/4_otimizacao/.
- Os outros programas: o tempo da última rodada de cada um, do resultados/rodar_tudo_log.txt, que o rodar_tudo.py escreve.
- A máquina: lida do sistema. Nada de nome do computador, usuário ou número de série.

Lê as entradas e os resultados dos índices e o rodar_tudo_log.txt. Grava em resultados/tempos/:
- medicoes.csv   cada repetição: segundos de relógio e segundos de processador
- tempos.csv     uma linha por conta: o que o tempo inclui, o tamanho do problema, o algoritmo, os processos e o tempo
- programas.csv  o tempo de cada programa do rodar_tudo.py
- maquina.csv    processador, núcleos, memória, sistema e versões

Uso, sem outro programa pesado aberto:
    python -X utf8 src/comum/mede_tempos.py                 mede e grava tudo (cerca de 30 minutos)
    python -X utf8 src/comum/mede_tempos.py --so-tabelas    refaz tempos.csv e programas.csv sem medir de novo
"""
import argparse
import ctypes
import os
import platform
import re
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import cpu_count

RAIZ = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(RAIZ)] + [str(RAIZ / "src" / p) for p in ("comum", "4_otimizacao", "5_comparacao", "6_estimacao")]
import pesos_otimizados as po                                                     # noqa: E402
from config import LIM_DIM, N_JOBS, RES_OTIMIZACAO, RESULTADOS, SEMENTE           # noqa: E402
from configuracao import CONFIGURACAO                                             # noqa: E402
from definicoes import ALVOS, TECNICAS, grade                                     # noqa: E402
from indices import ANOS, MUN, PRIVACOES                                          # noqa: E402
from limites import le_entradas                                                   # noqa: E402
from rodar_tudo import LOG, PASSOS                                                # noqa: E402

TEMPOS = RESULTADOS / "tempos"
N_REPETICOES = 3
BIBLIOTECAS = ["numpy", "scipy", "pandas", "scikit-learn", "joblib"]


# ------------------------------------------------------------------------------------------------ medição
def cronometra(conta):
    """O resultado da conta, os segundos de relógio e os segundos de processador deste processo."""
    relogio, processador = time.perf_counter(), time.process_time()
    saida = conta()
    return saida, time.perf_counter() - relogio, time.process_time() - processador


def mede():
    """Uma linha por conta e repetição. Confere, em cada uma, que o resultado é o que está publicado."""
    X, pesos_fixos, topsis = le_entradas()
    indices = {a: {**{nome: X[a] @ w for nome, w in pesos_fixos.items()}, "TOPSIS": topsis[a]} for a in ANOS}
    A = 100 - np.vstack([X[a] for a in ANOS])
    cov = {a: np.cov(X[a].T) for a in ANOS}
    publicado = pd.read_csv(RES_OTIMIZACAO / "indices.csv").set_index(["ano", "cod_ibge"]).BoD
    publicado = np.concatenate([publicado[a].reindex(MUN.index).to_numpy() for a in ANOS])
    pesos = pd.read_csv(RES_OTIMIZACAO / "pesos.csv").set_index(["metodo", "base", "privacao"]).peso.sort_index()

    def confere_pesos(metodo, por_base):
        for base, w in por_base.items():
            assert np.allclose(w, pesos[metodo, base][PRIVACOES], rtol=0, atol=1e-12), (metodo, base)

    linhas = []
    for repeticao in range(1, N_REPETICOES + 1):
        def anota(conta, funcao):
            saida, relogio, processador = cronometra(funcao)
            linhas.append({"conta": conta, "repeticao": repeticao, "segundos": round(relogio, 2),
                           "segundos_de_processador": round(processador, 2),
                           "medido_em": time.strftime("%d/%m/%Y %H:%M")})
            print(f"{repeticao}  {conta}: {relogio:.1f} s (processador {processador:.1f} s)", flush=True)
            return saida

        ci, _ = anota("BoD", lambda: po.bod(A, A, po.GRUPOS, LIM_DIM))
        assert np.allclose(1 - ci, publicado, rtol=0, atol=1e-12)
        for i, a in enumerate(ANOS):
            indices[a]["BoD"] = 1 - ci[i * len(MUN):(i + 1) * len(MUN)]
        refs = {a: [po.posicoes(indices[a][f]) for f in po.REFERENCIAS_MAXS] for a in ANOS}

        confere_pesos("MaxS", {po.JUNTOS: anota("MaxS", lambda: po.pesos_maxs(X, refs)[0])})
        confere_pesos("MaxIR", {po.JUNTOS: anota("MaxIR", lambda: po.pesos_maxir(cov)[0])})
        confere_pesos("MaxS", anota("MaxS, um Censo por vez", lambda: {
            str(a): po.pesos_maxs({a: X[a]}, {a: refs[a]})[0] for a in ANOS}))
        confere_pesos("MaxIR", anota("MaxIR, um Censo por vez", lambda: {
            str(a): po.pesos_maxir({a: cov[a]})[0] for a in ANOS}))
        anota("Sorteio de conferência", lambda: [
            (po.incerteza(w, X, refs), po.info_retida_dos_pesos(w, cov))
            for w in po.sorteia_pesos(po.N_SORTEIO, np.random.default_rng(SEMENTE + 1))])
    return pd.DataFrame(linhas)


# ------------------------------------------------------------------------------------------------ o que cada tempo inclui
def treinos_por_busca(partes):
    """Treinos para escolher os hiperparâmetros das três técnicas e ajustar cada uma no fim: cada combinação é treinada
    uma vez por parte, e a escolhida, uma vez mais."""
    return sum(len(grade(t, CONFIGURACAO["grade"][t])) * partes + 1 for t in TECNICAS)


def descricoes():
    """Uma linha por conta. As que têm programa tiram o tempo do rodar_tudo_log.txt; as outras, do medicoes.csv."""
    validacao = len(ALVOS) * 5 * treinos_por_busca(3)
    teste = len(ALVOS) * 2 * treinos_por_busca(5)      # duas vezes: cada técnica sozinha e de novo na média das três
    buscas = "não inclui o sorteio de conferência"

    def mil(n):
        return f"{n:,}".replace(",", ".")

    tres = "Random Forest, SVM polinomial e Gradient Boosting"
    return pd.DataFrame([
        ("BoD", "", "as 2.559 otimizações, uma por município e Censo; não inclui a conferência por um segundo algoritmo",
         "2.559 problemas, cada um com 6 pesos e 2.565 restrições", "programação linear (HiGHS, simplex dual)", 1),
        ("MaxS", "", f"1 evolução diferencial, com os três Censos juntos; {buscas}",
         "1 problema com 6 pesos", "evolução diferencial", 1),
        ("MaxIR", "", f"1 busca com os três Censos juntos, de {po.N_INICIOS} pontos de partida; não inclui as conferências",
         "1 problema com 6 pesos", f"SLSQP, {po.N_INICIOS} partidas", 1),
        ("MaxS, um Censo por vez", "", f"3 evoluções diferenciais, uma por Censo; {buscas}",
         "3 problemas com 6 pesos", "evolução diferencial", 1),
        ("MaxIR, um Censo por vez", "", f"3 buscas, uma por Censo, cada uma de {po.N_INICIOS} pontos de partida",
         "3 problemas com 6 pesos", f"SLSQP, {po.N_INICIOS} partidas", 1),
        ("Sorteio de conferência", "", "sortear os vetores de pesos e calcular os objetivos da MaxS e da MaxIR em cada um, com os "
         "três Censos juntos", f"{mil(po.N_SORTEIO)} vetores de pesos", "sorteio", 1),
        ("Validação do modelo", "src/6_estimacao/validacao.py", "o programa inteiro: escolher os hiperparâmetros, treinar, "
         "prever e gravar", f"{mil(validacao)} treinos", tres, N_JOBS),
        ("Teste do modelo", "src/6_estimacao/teste.py", "o programa inteiro: escolher os hiperparâmetros, treinar, prever, "
         "calcular os intervalos e gravar", f"{mil(teste)} treinos", tres, N_JOBS),
        ("Estimativas de 2023 a 2025", "src/6_estimacao/estimativas.py", "o programa inteiro, com a distância de cada "
         "município ao treino, que usa mais 32 florestas", f"{mil(teste + 32)} treinos", tres, N_JOBS),
    ], columns=["conta", "programa", "inclui", "tamanho", "algoritmo", "processos"])


# ------------------------------------------------------------------------------------------------ tabelas
def tempos_do_log(texto):
    """{programa: (segundos, data)} da última rodada que terminou bem, do texto do rodar_tudo_log.txt. A data é a do começo
    da rodada."""
    data, ultimos = "", {}
    for linha in texto.splitlines():
        if m := re.match(r"===== rodar_tudo (\d\d/\d\d/\d{4})", linha):
            data = m[1]
        elif m := re.match(r"ok  (\S+)  (\d+) s$", linha):
            ultimos[m[1]] = int(m[2]), data
    return ultimos


def tabela_programas(ultimos):
    falta = [p for _, p, *_ in PASSOS if p not in ultimos]
    assert not falta, f"sem tempo no {LOG.name}: {falta}. Rode esses programas pelo rodar_tudo.py"
    return pd.DataFrame([{"etapa": etapa, "programa": p, "segundos": ultimos[p][0], "medido_em": ultimos[p][1]}
                         for etapa, p, *_ in PASSOS])


def tabela_tempos(medicoes, programas):
    """Uma linha por conta, com a mediana das repetições; os programas inteiros têm uma só."""
    linhas = []
    for c in descricoes().to_dict("records"):
        if c["programa"]:
            p = programas.set_index("programa").loc[c["programa"]]
            t = {"repeticoes": 1, "segundos": p.segundos, "medido_em": p.medido_em}
        else:
            m = medicoes[medicoes.conta == c["conta"]]
            assert len(m) == N_REPETICOES, c["conta"]
            t = {"repeticoes": len(m), "segundos": m.segundos.median(), "menor": m.segundos.min(), "maior": m.segundos.max(),
                 "nucleos_ocupados": round(m.segundos_de_processador.sum() / m.segundos.sum(), 2),
                 "medido_em": m.medido_em.iloc[0].split()[0]}
        linhas.append({**c, **t})
    return pd.DataFrame(linhas)[["conta", "programa", "inclui", "tamanho", "algoritmo", "processos", "repeticoes", "segundos",
                                 "menor", "maior", "nucleos_ocupados", "medido_em"]]


# ------------------------------------------------------------------------------------------------ máquina
def processador():
    """O nome comercial do processador."""
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    info = Path("/proc/cpuinfo")
    nomes = re.findall(r"model name\s*:\s*(.+)", info.read_text()) if info.exists() else []
    return nomes[0] if nomes else platform.processor() or platform.machine()


def memoria_gb():
    """Memória física, em GB (2^30 bytes)."""
    if sys.platform == "win32":
        class Estado(ctypes.Structure):
            _fields_ = [("tamanho", ctypes.c_ulong), ("uso", ctypes.c_ulong)] + [
                (nome, ctypes.c_ulonglong) for nome in ("total", "livre", "a", "b", "c", "d", "e")]
        e = Estado(tamanho=ctypes.sizeof(Estado))
        assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(e))
        return e.total / 2 ** 30
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30


def sistema():
    """Nome e versão do sistema. No Windows 11, o Python 3.11 responde "10": quem diz a verdade é o número da compilação."""
    nome, compilacao = platform.release(), platform.version()
    if sys.platform == "win32" and nome == "10" and int(compilacao.split(".")[2]) >= 22000:
        nome = "11"
    return f"{platform.system()} {nome} ({compilacao}), {platform.machine()}"


def tabela_maquina():
    return pd.DataFrame([("processador", processador()),
                         ("núcleos físicos", cpu_count(only_physical_cores=True)),
                         ("processadores lógicos", os.cpu_count()),
                         ("memória (GB)", f"{memoria_gb():.1f}"),
                         ("sistema", sistema()),
                         ("Python", platform.python_version()),
                         *[(b, version(b)) for b in BIBLIOTECAS],
                         ("lido em", time.strftime("%d/%m/%Y"))], columns=["item", "valor"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Mede os tempos do BoD, da MaxS e da MaxIR e descreve a máquina.")
    ap.add_argument("--so-tabelas", action="store_true", help="refaz tempos.csv e programas.csv sem medir de novo")
    args = ap.parse_args()
    if not LOG.exists():
        sys.exit(f"Falta o resultados/{LOG.name}, que o rodar_tudo.py escreve. Rode antes:\n    python -X utf8 rodar_tudo.py")
    programas = tabela_programas(tempos_do_log(LOG.read_text(encoding="utf-8")))
    TEMPOS.mkdir(parents=True, exist_ok=True)
    if not args.so_tabelas:
        maquina, medicoes = tabela_maquina(), mede()
        medicoes.to_csv(TEMPOS / "medicoes.csv", index=False)
        maquina.to_csv(TEMPOS / "maquina.csv", index=False)
    tempos = tabela_tempos(pd.read_csv(TEMPOS / "medicoes.csv"), programas)
    programas.to_csv(TEMPOS / "programas.csv", index=False)
    tempos.to_csv(TEMPOS / "tempos.csv", index=False)
    print(pd.read_csv(TEMPOS / "maquina.csv").to_string(index=False))
    print(tempos.drop(columns=["inclui", "programa"]).to_string(index=False))
    print(f"todos os programas do rodar_tudo.py, somados: {programas.segundos.sum() / 60:.0f} min")
