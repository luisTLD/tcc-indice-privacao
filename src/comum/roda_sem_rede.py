"""Roda um programa do repositório com a rede bloqueada e com o registro de todo arquivo aberto pelo Python.

Serve para provar duas coisas: (1) o programa roda sem internet, só com o que está no repositório; (2) ele não lê nada
de fora (a não ser o próprio Python e os pacotes). O registro vai para o arquivo de log, uma linha por arquivo: "r"
(lido) ou "w" (gravado), tabulação, caminho. Arquivos abertos por bibliotecas em C (rasterio, GDAL) não passam pelo
registro: aqui eles são as imagens de luz noturna e as malhas, que estão em dados/brutos/.

Uso: python roda_sem_rede.py <pasta do script> <script.py> <arquivo de log> [argumentos do script]
"""
import os
import runpy
import socket
import sys
from pathlib import Path

pasta, script, log = Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3]).resolve()
log.parent.mkdir(parents=True, exist_ok=True)
vistos = set()
crus = set()                                          # (caminho como veio, modo): evita refazer a conta a cada abertura


def gancho(evento, args):
    if evento != "open":
        return
    cru = (args[0], args[1] if len(args) > 1 else None)
    try:
        if cru in crus:
            return
        crus.add(cru)
    except TypeError:
        pass
    if not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    try:
        p = Path(os.fsdecode(args[0])).resolve()
    except Exception:
        return
    modo = args[1] if len(args) > 1 and isinstance(args[1], str) else "r"
    chave = (str(p), "w" if any(c in modo for c in "wax+") else "r")
    if chave not in vistos and p != log:
        vistos.add(chave)
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"{chave[1]}\t{chave[0]}\n")


def sem_rede(*a, **k):
    raise OSError("REDE BLOQUEADA: o programa tem de rodar sem internet")


sys.addaudithook(gancho)
socket.socket.connect = sem_rede
socket.create_connection = sem_rede
os.chdir(pasta)
sys.path.insert(0, str(pasta))
sys.argv = [script] + sys.argv[4:]
runpy.run_path(str(pasta / script), run_name="__main__")
