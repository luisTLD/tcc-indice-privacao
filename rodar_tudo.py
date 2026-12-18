"""Roda o projeto inteiro, dos arquivos brutos até os índices, a estimação e as figuras. Para no primeiro erro.

Uso (na raiz do repositório):
    python -X utf8 rodar_tudo.py                                     roda tudo (de 2 h 30 min a 3 h 15 min)
    python -X utf8 rodar_tudo.py --de indices                        recomeça de uma etapa
    python -X utf8 rodar_tudo.py --de teste.py                       recomeça de um programa
    python -X utf8 rodar_tudo.py --so indices,otimizacao,comparacao  roda só as etapas pedidas
Etapas, nesta ordem: censo, satelite, indices, otimizacao, comparacao, estimacao, figuras e artigo. O número da etapa
também serve (--de 3). Os índices (etapas 3 a 5) e as figuras (7) não usam o satélite nem a estimação (2 e 6).
Os passos que leem arquivos brutos rodam pelo src/comum/roda_sem_rede.py, que bloqueia a rede e grava em
resultados/arquivos_lidos/ a lista dos arquivos abertos. O tempo de cada passo vai para resultados/rodar_tudo_log.txt.
Quando a estimação roda desde o primeiro programa, os resultados anteriores dela são movidos para
resultados_antes_<data>/. Se faltar um arquivo de dados/brutos/ que os passos pedidos leem, para antes de começar e diz
como baixar. A etapa do artigo é pulada se a pasta artigo/ não existir.
"""
import argparse
import csv
import hashlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src" / "comum"))
from config import BRUTOS, RES_ESTIMACAO, RESULTADOS, VALIDACAO    # noqa: E402

LIDOS = RESULTADOS / "arquivos_lidos"
LOG = RESULTADOS / "rodar_tudo_log.txt"
SEM_REDE = RAIZ / "src" / "comum" / "roda_sem_rede.py"

# (etapa, programa, argumentos, roda sem rede e com registro?)
PASSOS = [
    ("censo", "src/1_censo/municipios.py", [], True),                  # os 853 municípios e as regiões
    ("censo", "src/1_censo/indicadores.py", [], True),                 # os indicadores do Censo 2000, 2010 e 2022
    ("censo", "src/1_censo/tabela_indicadores.py", [], True),          # a tabela que os índices e o modelo leem
    ("satelite", "src/2_satelite/luz_noturna.py", [], True),           # luz noturna 2000 a 2025 (cerca de 7 min)
    ("satelite", "src/2_satelite/uso_do_solo.py", [], True),           # uso do solo 2000 a 2025
    ("satelite", "src/2_satelite/painel.py", [], True),                # junta o Censo e o satélite
    ("satelite", "src/2_satelite/confere_painel.py", [], True),        # conferências do painel
    ("indices", "src/3_indices/pesos_iguais.py", [], True),            # índice de privação de pesos iguais
    ("indices", "src/3_indices/topsis.py", [], True),                  # ordenação pelo TOPSIS
    ("indices", "src/3_indices/ahp.py", [], True),                     # pesos pelo AHP
    ("otimizacao", "src/4_otimizacao/pesos_otimizados.py", [], True),  # BoD, MaxS e MaxIR (3 a 11 min)
    ("comparacao", "src/5_comparacao/medidas.py", [], True),           # medidas para comparar os índices
    ("comparacao", "src/5_comparacao/contribuicao.py", [], True),      # quanto cada privação conta em cada índice
    ("comparacao", "src/5_comparacao/normalizacao.py", [], True),      # soma ou distância, com e sem normalizar
    ("comparacao", "src/5_comparacao/limites.py", [], False),          # outros limites das dimensões (cerca de 15 min)
    ("comparacao", "src/5_comparacao/agua.py", [], True),              # a outra definição de água de 2022 (cerca de 6 min)
    ("estimacao", "src/6_estimacao/bases.py", [], True),               # os pares 2000-2010 e 2010-2022 e as séries anuais
    ("estimacao", "src/6_estimacao/audita_bases.py", [], True),        # conferência dos dados; para se houver erro
    ("estimacao", "src/6_estimacao/validacao.py", [], False),          # validação 2000-2010 (cerca de 10 min)
    ("estimacao", "src/6_estimacao/registra_escolha.py", [], True),    # tabela da validação; depois, o SHA-256
    ("estimacao", "src/6_estimacao/teste.py", [], False),              # teste 2010-2022 (cerca de 10 min)
    ("estimacao", "src/6_estimacao/ano_a_ano.py", [], False),          # ano a ano de 2011 a 2022 (cerca de 10 min)
    ("estimacao", "src/6_estimacao/estimativas.py", [], False),        # estimativas de 2023 a 2025 (cerca de 20 min)
    ("estimacao", "src/6_estimacao/sem_satelite.py", [], False),       # o modelo sem o satélite (cerca de 33 min)
    ("estimacao", "src/6_estimacao/prova_independente.py", ["--busca"], False),    # contas refeitas por fora (11 min)
    ("estimacao", "src/6_estimacao/sem_satelite_previsoes.py", [], False),         # previsões sem o satélite (11 min)
    ("estimacao", "src/6_estimacao/svm_iteracoes.py", [], False),      # o SVM que para no limite de iterações (1 min)
    ("estimacao", "src/6_estimacao/confere_estimacao.py", [], False),  # satélite com intervalo e definição da água
    ("figuras", "src/7_figuras/etapas.py", [], True),                  # as etapas do estudo
    ("figuras", "src/7_figuras/mapa_indice.py", [], True),             # mapa do índice em 2022
    ("figuras", "src/7_figuras/pesos.py", [], True),                   # pesos por método; peso e parte da variação
    ("figuras", "src/7_figuras/mapa_listas.py", [], True),             # mapa das listas de prioridade em 2022
    ("artigo", "artigo/gera_artigo.py", [], False),                    # gera o artigo, se a pasta artigo/ existir
]
ETAPAS = list(dict.fromkeys(etapa for etapa, *_ in PASSOS))
PROGRAMAS = [Path(programa).stem for _, programa, *_ in PASSOS]


def anota(s):
    print(s, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def nome_da_etapa(texto):
    """Nome da etapa a partir do nome ou do número da pasta."""
    etapa = ETAPAS[int(texto) - 1] if texto.isdigit() and 1 <= int(texto) <= len(ETAPAS) else texto
    if etapa not in ETAPAS:
        sys.exit(f"etapa ou programa desconhecido: {texto}\netapas: {', '.join(ETAPAS)}\n"
                 f"programas: {', '.join(PROGRAMAS)}")
    return etapa


def escolhe_passos(de=None, so=None):
    """Os passos a rodar. de: etapa ou programa por onde começar; so: etapas separadas por vírgula."""
    if so is not None:
        etapas = {nome_da_etapa(x) for x in so.split(",")}
        return [p for p in PASSOS if p[0] in etapas]
    if de is None:
        return PASSOS
    if Path(de).stem in PROGRAMAS:
        return PASSOS[PROGRAMAS.index(Path(de).stem):]
    etapa = nome_da_etapa(de)
    return PASSOS[[p[0] for p in PASSOS].index(etapa):]


def brutos_que_faltam(passos, brutos=BRUTOS):
    """Os arquivos de dados/brutos/ que estes passos leem e não estão na pasta (linhas do MANIFESTO.csv)."""
    programas = {programa for _, programa, *_ in passos}
    with open(brutos / "MANIFESTO.csv", encoding="utf-8-sig", newline="") as f:
        return [m for m in csv.DictReader(f)
                if programas & set(m["lido_por"].split("; ")) and not (brutos / m["arquivo"]).exists()]


def aviso_dos_brutos(faltam):
    """O que falta, o comando que baixa e o que dá para rodar sem eles."""
    pastas = ",".join(dict.fromkeys(m["pasta"] for m in faltam))
    com_conta = sum(not m["url"] for m in faltam)
    aviso = (f"Faltam {len(faltam)} arquivos originais em dados/brutos/. Nada foi rodado.\n"
             f"Para baixar:\n    python -X utf8 src/comum/baixa_brutos.py --so {pastas}\n")
    if com_conta:
        aviso += (f"{com_conta} deles vêm do Google Earth Engine e exigem conta: ver o começo de "
                  "src/comum/baixa_brutos.py.\n")
    return aviso + ("Os índices não usam esses arquivos:\n"
                    "    python -X utf8 rodar_tudo.py --so indices,otimizacao,comparacao")


def guarda_estimacao():
    """Move os resultados anteriores da estimação, para que nenhum passo leia resultado de outra rodada."""
    if RES_ESTIMACAO.exists() and any(RES_ESTIMACAO.iterdir()):
        destino = RAIZ / f"resultados_antes_{time.strftime('%Y%m%d_%H%M%S')}"
        destino.mkdir()
        shutil.move(str(RES_ESTIMACAO), str(destino / RES_ESTIMACAO.name))
        anota(f"resultados anteriores da estimação guardados em {destino.name}/")


def registra_sha256():
    """O SHA-256 da tabela da validação fica registrado antes do teste, que só abre se ele conferir."""
    tabela = VALIDACAO / "escolhas_validacao.csv"
    h = hashlib.sha256(tabela.read_bytes()).hexdigest()
    with open(tabela.with_suffix(".sha256"), "a", encoding="utf-8") as f:
        f.write(f"{h}  {tabela.name}  {time.strftime('%d/%m/%Y %H:%M:%S')}\n")
    anota(f"SHA-256 do {tabela.name} antes do teste: {h}")


def roda(programa, extra, sem_rede):
    prog, t = RAIZ / programa, time.time()
    cmd = [sys.executable, "-X", "utf8", prog.name, *extra]
    if sem_rede:
        registro = LIDOS / f"{prog.parent.name}__{prog.stem}.txt"
        registro.unlink(missing_ok=True)
        cmd = [sys.executable, "-X", "utf8", str(SEM_REDE), str(prog.parent), prog.name, str(registro), *extra]
    codigo = subprocess.run(cmd, cwd=prog.parent).returncode
    if codigo:
        anota(f"FALHOU  {programa} (código {codigo})")
        sys.exit(1)
    anota(f"ok  {programa}  {time.time() - t:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Roda o projeto inteiro ou uma parte dele.")
    grupo = ap.add_mutually_exclusive_group()
    grupo.add_argument("--de", metavar="ETAPA_OU_PROGRAMA", help="começa desta etapa ou deste programa")
    grupo.add_argument("--so", metavar="ETAPAS", help="só estas etapas, separadas por vírgula")
    args = ap.parse_args()
    passos = escolhe_passos(args.de, args.so)
    if faltam := brutos_que_faltam(passos):
        sys.exit(aviso_dos_brutos(faltam))

    LIDOS.mkdir(parents=True, exist_ok=True)
    anota(f"\n===== rodar_tudo {time.strftime('%d/%m/%Y %H:%M:%S')} "
          f"etapas: {', '.join(dict.fromkeys(p[0] for p in passos))} (a partir de {Path(passos[0][1]).name})")
    if not (RAIZ / "artigo").exists() and any(p[0] == "artigo" for p in passos):
        anota("aviso: a pasta artigo/ não existe; a etapa do artigo foi pulada")
        passos = [p for p in passos if p[0] != "artigo"]
    if any(Path(p[1]).name == "bases.py" for p in passos):             # bases.py é o primeiro programa da estimação
        guarda_estimacao()
    inicio = time.time()
    for _, programa, extra, sem_rede in passos:
        roda(programa, extra, sem_rede)
        if Path(programa).name == "registra_escolha.py":
            registra_sha256()
    anota(f"===== fim: {(time.time() - inicio) / 60:.1f} min")
