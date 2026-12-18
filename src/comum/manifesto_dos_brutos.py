"""Gera dados/brutos/MANIFESTO.csv: um arquivo por linha, com tamanho, SHA-256, origem, endereço de download e quem o lê.

O endereço (coluna url) vem do MANIFESTO.csv anterior; o da luz noturna, de dados/apoio/luz_noturna_arquivos.csv. Vazio
quer dizer que o arquivo vem do Google Earth Engine, ou que é novo: nesse caso, escrever o endereço à mão.

"Quem lê" vem do registro da execução (resultados/arquivos_lidos/, gravado pelo rodar_tudo.py). As imagens e as malhas
são abertas por bibliotecas que não passam pelo registro (rasterio, geopandas): para elas, vale a tabela FIXO abaixo.
Também avisa se há arquivo bruto que nenhum programa leu.
Uso: python -X utf8 src/comum/manifesto_dos_brutos.py   (depois de rodar_tudo.py)
"""
import hashlib
from pathlib import Path

import pandas as pd

from config import APOIO, RESULTADOS
from config import BRUTOS as BR

ORIGEM = {
    "sidra_mg": "IBGE, banco de tabelas SIDRA (API de agregados): respostas guardadas, municípios de MG",
    "ipeadata": "Ipeadata (API): séries do Atlas do Desenvolvimento Humano (PNUD, Ipea e FJP), feitas a partir do Censo",
    "ibge_cidades": "IBGE Cidades (API): 2 indicadores usados em conferências do Censo",
    "ibge_localidades": "IBGE, API de localidades: municípios de MG e suas regiões",
    "ibge_malhas": "IBGE, malha municipal de MG",
    "luz_noturna_chen_v2": "Chen et al., luz noturna harmonizada, versão 2 (Harvard Dataverse, doi:10.7910/DVN/YGIVCD): "
                           "recortes de MG; em referencias/, o VIIRS anual de 2022 do EOG na grade do recorte e séries de conferência",
    "bases_prontas": "MapBiomas, Coleção 11 (estatística por município); Banco Mundial, Black Marble por município "
                     "(ntl_adm2_annual.csv, só conferência da luz)",
    "ghsl_built_s": "GHSL (Comissão Europeia), área construída por município: só conferência do MapBiomas",
}
FIXO = {"luz_noturna_chen_v2": "src/2_satelite/luz_noturna.py", "ibge_malhas": "src/1_censo/municipios.py"}

if __name__ == "__main__":
    quem = {}
    for log in sorted((RESULTADOS / "arquivos_lidos").glob("*.txt")):
        script = "src/" + log.stem.replace("__", "/") + ".py"
        for ln in log.read_text(encoding="utf-8").splitlines():
            if "\t" not in ln:
                continue
            p = Path(ln.split("\t", 1)[1])
            try:
                rel = p.relative_to(BR).as_posix()
            except ValueError:
                continue
            quem.setdefault(rel, set()).add(script)
    enderecos = {}
    if (BR / "MANIFESTO.csv").exists():
        enderecos = pd.read_csv(BR / "MANIFESTO.csv", keep_default_na=False).set_index("arquivo").url.to_dict()
    for z in pd.read_csv(APOIO / "luz_noturna_arquivos.csv").itertuples():
        enderecos[f"luz_noturna_chen_v2/chen_v2_{z.ano}_mg.tif"] = (
            f"https://dataverse.harvard.edu/api/access/datafile/{z.id_arquivo}")
    lin, sem = [], []
    for p in sorted(BR.rglob("*")):
        if not p.is_file() or p.name == "MANIFESTO.csv":
            continue
        rel = p.relative_to(BR).as_posix()
        pasta = rel.split("/")[0]
        lido = "; ".join(sorted(quem.get(rel, []))) or FIXO.get(pasta, "")
        if not lido:
            sem.append(rel)
        lin.append({"pasta": pasta, "arquivo": rel, "tamanho_bytes": p.stat().st_size,
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "origem": ORIGEM[pasta],
                    "url": enderecos.get(rel, ""), "lido_por": lido})
    d = pd.DataFrame(lin)
    d.to_csv(BR / "MANIFESTO.csv", index=False)
    print(f"MANIFESTO.csv: {len(d)} arquivos, {d.tamanho_bytes.sum() / 1e6:.0f} MB")
    print("sem leitor registrado:", sem if sem else "nenhum")
    print("sem endereço:", d.arquivo[d.url == ""].tolist())
