"""Baixa os arquivos de dados/brutos/ que faltam e confere cada um pelo SHA-256 do MANIFESTO.csv.

Só é preciso para refazer as etapas 1 e 2 (censo e satelite): as outras usam dados/tratados/, que já vem no repositório.

O MANIFESTO.csv diz o endereço, o tamanho e o SHA-256 de cada arquivo. O que já está na pasta não é baixado de novo. Um
arquivo que chega diferente do registrado (a fonte pode ter revisto o dado) não entra em dados/brutos/: fica em
dados/brutos_diferentes/.

Luz noturna: os arquivos são os da versão 10.1 do conjunto, pelo número de cada um (dados/apoio/luz_noturna_arquivos.csv).
Cada ano é um zip de cerca de 115 MB com o mundo inteiro: o programa confere o MD5 do zip, recorta Minas Gerais com folga
de 0,1 grau, grava só o recorte e apaga o zip.

Quatro arquivos vêm do Google Earth Engine, que exige conta, e não são baixados aqui: quem os busca são os programas
luz_noturna.py e uso_do_solo.py, quando rodados sozinhos, com o nome do projeto do Earth Engine no arquivo ee_project.txt,
na raiz.

Uso:
  python -X utf8 src/comum/baixa_brutos.py --lista                   mostra o que falta, sem baixar
  python -X utf8 src/comum/baixa_brutos.py                           baixa tudo o que falta
  python -X utf8 src/comum/baixa_brutos.py --so sidra_mg,ipeadata    baixa só destas pastas de dados/brutos/
"""
import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
import rasterio
import requests
from rasterio.windows import from_bounds

from config import APOIO, BRUTOS, TRATADOS
from fontes import get, json_para_gravar

DIFERENTES = BRUTOS.parent / "brutos_diferentes"
LUZ = "luz_noturna_chen_v2"
FOLGA = 0.1                                           # graus em volta da caixa de Minas Gerais


def resumo(arquivo, algoritmo="sha256"):
    h = hashlib.new(algoritmo)
    with open(arquivo, "rb") as f:
        while pedaco := f.read(1 << 22):
            h.update(pedaco)
    return h.hexdigest()


def baixa(url, destino):
    """Grava em destino o que está em url. JSON: com a mesma quebra de linha dos arquivos guardados."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    if destino.suffix == ".json":
        destino.write_bytes(json_para_gravar(get(url)))
        return
    with get(url, stream=True, timeout=600) as r, open(destino, "wb") as f:
        for bloco in r.iter_content(1 << 20):
            f.write(bloco)


def caixa_de_minas():
    """Retângulo em volta do estado (oeste, sul, leste, norte), em graus, com a folga."""
    x0, y0, x1, y1 = gpd.read_file(TRATADOS / "municipios_mg.gpkg").to_crs("EPSG:4326").total_bounds
    return x0 - FOLGA, y0 - FOLGA, x1 + FOLGA, y1 + FOLGA


def recorta(zip_do_ano, destino, caixa):
    """Lê a imagem global de dentro do zip, sem extrair, e grava só o retângulo de Minas."""
    with zipfile.ZipFile(zip_do_ano) as z:
        interno = next(n for n in z.namelist() if n.endswith(".tif"))
    with rasterio.open(f"zip://{Path(zip_do_ano).resolve().as_posix()}!{interno}") as r:
        janela = from_bounds(*caixa, r.transform).round_offsets().round_lengths()
        a = r.read(1, window=janela)
        perfil = r.profile | {"width": a.shape[1], "height": a.shape[0], "transform": r.window_transform(janela),
                              "compress": "deflate", "predictor": 3, "tiled": True, "blockxsize": 256,
                              "blockysize": 256, "BIGTIFF": "NO"}
    destino.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(destino, "w", **perfil) as o:
        o.write(a, 1)


def baixa_luz(url, destino):
    """Baixa o zip de um ano, confere o MD5 publicado na versão 10.1 e grava o recorte."""
    arquivos = pd.read_csv(APOIO / "luz_noturna_arquivos.csv").set_index("id_arquivo")
    dados = arquivos.loc[int(url.rsplit("/", 1)[1])]
    zip_do_ano = destino.parent / dados.arquivo
    baixa(url, zip_do_ano)
    if resumo(zip_do_ano, "md5") != dados.md5:
        raise ValueError(f"{dados.arquivo}: o MD5 não é o da versão {dados.versao_dataset}")
    recorta(zip_do_ano, destino, caixa_de_minas())
    zip_do_ano.unlink()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Baixa os arquivos de dados/brutos/ que faltam.")
    ap.add_argument("--lista", action="store_true", help="só mostra o que falta")
    ap.add_argument("--so", metavar="PASTAS", help="só estas pastas de dados/brutos/, separadas por vírgula")
    args = ap.parse_args()

    manifesto = pd.read_csv(BRUTOS / "MANIFESTO.csv", keep_default_na=False)
    if args.so:
        pastas = set(args.so.split(","))
        if pastas - set(manifesto.pasta):
            sys.exit(f"pastas que existem: {', '.join(manifesto.pasta.unique())}")
        manifesto = manifesto[manifesto.pasta.isin(pastas)]
    faltam = manifesto[[not (BRUTOS / a).exists() for a in manifesto.arquivo]]
    print(f"{len(manifesto) - len(faltam)} de {len(manifesto)} arquivos já estão em dados/brutos/")
    com_conta = faltam[faltam.url == ""]
    if args.lista:
        for m in faltam.itertuples():
            print(f"  falta {m.arquivo}  ({m.tamanho_bytes / 1e6:.1f} MB)" + ("" if m.url else "  [Earth Engine]"))
        sys.exit()

    problemas = 0
    for m in faltam[faltam.url != ""].itertuples():
        novo = DIFERENTES / m.arquivo
        try:
            (baixa_luz if m.pasta == LUZ else baixa)(m.url, novo)
        except (requests.RequestException, ValueError) as erro:
            print(f"  NÃO BAIXOU  {m.arquivo}: {str(erro)[:200]}")
            problemas += 1
            continue
        if resumo(novo) == m.sha256:
            (BRUTOS / m.arquivo).parent.mkdir(parents=True, exist_ok=True)
            novo.replace(BRUTOS / m.arquivo)
            print(f"  ok          {m.arquivo}", flush=True)
        else:
            print(f"  DIFERENTE   {m.arquivo}: guardado em dados/brutos_diferentes/", flush=True)
            problemas += 1
    for a in com_conta.arquivo:
        print(f"  COM CONTA   {a}: vem do Google Earth Engine (ver o começo deste programa)")
    if DIFERENTES.exists():                           # tira as pastas que ficaram vazias
        for pasta in sorted((p for p in DIFERENTES.rglob("*") if p.is_dir()), reverse=True) + [DIFERENTES]:
            if not any(pasta.iterdir()):
                pasta.rmdir()
    sys.exit(1 if problemas or len(com_conta) else 0)
