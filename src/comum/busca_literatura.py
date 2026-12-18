"""As 40 consultas da busca de literatura na base aberta OpenAlex. Não pede chave nem conta. Só roda a pedido e usa a internet.

  python -X utf8 src/comum/busca_literatura.py conta  PASTA             só quantos trabalhos cada consulta tem
  python -X utf8 src/comum/busca_literatura.py coleta PASTA [CÓDIGO]    baixa os registros, por faixas de ano se não couberem

PASTA é uma pasta sua, de preferência fora do projeto. Cada resposta vai para PASTA/CÓDIGO_ANOS.json, e cada pedido vira uma
linha em PASTA/consultas.csv. Uma consulta já baixada não é pedida de novo. Se a base recusar por cota, o programa para.

Os pedidos feitos em 12/12/2026 e a decisão sobre cada trabalho estão em dados/literatura/. A base cresce: as contagens de hoje
podem ser outras. A triagem foi feita por uma ferramenta de inteligência artificial e não é refeita por este programa.
"""
import csv
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ANOS = (2000, 2026)
POR_PAGINA = 200                                          # o máximo da base
TIPOS = "article|review|preprint|book-chapter|dissertation|report"
CAMPOS = "id,doi,title,publication_year,type,language,authorships,primary_location,cited_by_count,abstract_inverted_index,open_access"

IC = '("composite indicator" OR "composite indicators" OR "composite index" OR "composite indices" OR "composite indexes")'
MUN = "(municipality OR municipalities OR municipal OR district OR districts OR county OR counties OR province OR provinces)"
BR = "(Brazil OR Brazilian)"
MUNBR = "(municipality OR municipalities OR municipal)"
MUNPT = "(município OR municípios OR municipal OR municipais)"

CONSULTAS = {
    "B1a": f'("benefit of the doubt" OR "benefit-of-the-doubt") AND {IC} AND ({MUN} OR regions OR regional OR "over time" '
           "OR dynamic OR panel OR longitudinal OR intertemporal)",
    "B1b": '"benefício da dúvida" AND (índice OR índices OR indicador OR indicadores) AND (pesos OR ponderação OR municípios '
           'OR DEA OR "envoltória de dados")',
    "B2a": f'{IC} AND (weights OR weighting) AND ("rank stability" OR "ranking stability" OR "stability of rankings" OR '
           '"robustness of rankings" OR "ranking robustness" OR "rank robustness" OR "rank reversal" OR "uncertainty analysis" '
           'OR "ranking uncertainty" OR "rank uncertainty" OR "sensitivity of rankings")',
    "B2b": '"multidimensional poverty" AND (weights OR weighting) AND (ranking OR rankings OR rank OR ranks) AND (robustness '
           "OR robust OR sensitivity OR stability)",
    "B2c": '("indicador composto" OR "indicadores compostos" OR "índice composto" OR "índices compostos" OR "indicador '
           'sintético" OR "índice sintético") AND (pesos OR ponderação OR ponderações)',
    "B3a": '("multidimensional poverty" OR "multiple deprivation" OR "deprivation index" OR "material deprivation") AND '
           f"{BR} AND {MUNBR}",
    "B3b": '("pobreza multidimensional" OR "índice de privação" OR "privação social" OR "privação material") AND ' + MUNPT,
    "B4a": f'{IC} AND (AHP OR "analytic hierarchy process" OR TOPSIS OR "benefit of the doubt") AND (entropy OR "principal '
           'component analysis" OR PCA OR "equal weights" OR "equal weighting" OR TOPSIS) AND (compare OR compared OR '
           "comparing OR comparison OR comparative)",
    "B4b": '(poverty OR deprivation) AND (AHP OR "analytic hierarchy process" OR TOPSIS OR "benefit of the doubt" OR "data '
           'envelopment analysis") AND (weights OR weighting OR entropy OR "principal component analysis") AND '
           f"{MUN} AND (index OR indicator OR indices OR indicators)",
    "B4c": f'{IC} AND ("maximum stability" OR "S-CI-MaxS" OR "information retention" OR "informational power" OR '
           '"information loss" OR "discriminating power" OR "discriminatory power") AND (weights OR weighting)',
    "B4d": '(AHP OR TOPSIS OR "análise envoltória de dados" OR entropia OR "componentes principais") AND (pobreza OR '
           f'privação OR "vulnerabilidade social") AND {MUNPT} AND (índice OR indicador)',
    "B5a": f'({IC} OR "deprivation index" OR "poverty index" OR "poverty maps" OR "poverty map" OR "multidimensional '
           'poverty") AND ("priority areas" OR "priority municipalities" OR "priority list" OR "priority lists" OR '
           'prioritization OR prioritisation OR targeting OR "resource allocation") AND (stability OR robustness OR overlap '
           'OR agreement OR "sensitivity analysis")',
    "B5b": '(índice OR indicador OR ranking) AND ("municípios prioritários" OR "áreas prioritárias" OR "regiões '
           'prioritárias" OR priorização) AND (pobreza OR privação OR vulnerabilidade)',
    "B6a": f'(census OR censuses) AND {BR} AND {MUNBR} AND ("machine learning" OR "deep learning" OR "random forest" OR '
           '"nighttime lights" OR "night-time lights" OR "nighttime light" OR "satellite imagery" OR "satellite images" OR '
           '"small area estimation") AND (poverty OR income OR socioeconomic OR sanitation OR literacy OR education OR '
           '"human development")',
    "B6b": '(intercensal OR "inter-census" OR "between censuses" OR postcensal OR "post-census" OR "census years") AND '
           f"{BR} AND {MUNBR}",
    "B6c": '(intercensitário OR intercensitária OR intercensitários OR intercensitárias OR "entre censos" OR "entre os '
           'censos" OR "pequenas áreas" OR "luzes noturnas" OR "luz noturna" OR "aprendizado de máquina") AND '
           f'{MUNPT} AND (renda OR pobreza OR saneamento OR educação OR "desenvolvimento humano")',
    "B7": f'({IC} OR "deprivation index" OR "multidimensional poverty index") AND (weights OR weighting) AND (census OR '
          'censuses) AND (years OR "over time" OR trend OR trends OR decades OR temporal)',
    # consultas extras, para achar trabalhos conhecidos que as primeiras não acharam
    "B8": f'{IC} AND ("weighting scheme" OR "weighting schemes" OR "weighting method" OR "weighting methods" OR "weighting '
          'approach" OR "weighting approaches")',
    "B3c": '("multidimensional poverty" OR "pobreza multidimensional") AND "Minas Gerais"',
    # palavras comuns, sem exigir "composite indicator"
    "B1c": '("data envelopment analysis" OR "benefit of the doubt") AND (poverty OR deprivation) AND (municipalities OR '
           "districts OR census)",
    "B1d": '("data envelopment analysis" OR "benefit of the doubt") AND (poverty OR deprivation) AND (states OR regions OR '
           "territorial)",
    "B1e": '("análise envoltória de dados" OR "data envelopment analysis" OR "benefício da dúvida" OR "benefit of the '
           'doubt") AND (pobreza OR privação OR privações) AND (município OR municípios OR municipal OR municipais OR '
           "distritos OR censo OR censos OR estados OR regiões OR territorial)",
}
TODOS_OS_TIPOS = ("B8", "B3c", "B1c", "B1d", "B1e")
OUTROS = ",".join(f"type:!{t}" for t in TIPOS.split("|"))
for _c in [c for c in CONSULTAS if c not in TODOS_OS_TIPOS]:
    CONSULTAS[_c + "-outros"] = CONSULTAS[_c]             # a mesma consulta nos tipos de obra que não estão em TIPOS
# quem cita oito trabalhos já conhecidos: o identificador de cada um no OpenAlex
CITADOS = ("W4403147466", "W4388455348", "W4414978545", "W4290841274", "W4400335085", "W4391590134", "W7125488741", "W2522266670")
CONSULTAS["C1"] = "cites"


def endereco(codigo, de, ate, por_pagina, campos):
    consulta = CONSULTAS[codigo]
    tipos = OUTROS if codigo.endswith("-outros") else f"type:{TIPOS}"
    if codigo in TODOS_OS_TIPOS:
        filtro = f"title_and_abstract.search.exact:{consulta},publication_year:{de}-{ate}"
    elif codigo == "C1":
        filtro = f"cites:{'|'.join(CITADOS)},publication_year:{de}-{ate}"
    else:
        filtro = f"title_and_abstract.search.exact:{consulta},publication_year:{de}-{ate},{tipos}"
    return "https://api.openalex.org/works?" + urllib.parse.urlencode(
        {"filter": filtro, "per-page": por_pagina, "select": campos}, quote_via=urllib.parse.quote)


def pede(url):
    """Uma requisição. Erro de cota (429) ou de acesso para tudo: não insistir."""
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            resto = {k: v for k, v in r.headers.items() if "ratelimit" in k.lower()}
            return json.load(r), resto
    except urllib.error.HTTPError as e:
        sys.exit(f"PAROU: HTTP {e.code}: {e.read()[:600].decode('utf-8', 'replace')}\n{url}")


def registra(pasta, codigo, de, ate, modo, contagem, recebidos, url):
    p = pasta / "consultas.csv"
    novo = not p.exists()
    with open(p, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        if novo:
            w.writerow(["hora", "codigo", "de", "ate", "modo", "contagem", "recebidos", "endereco"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), codigo, de, ate, modo, contagem, recebidos, url])


def conta(pasta, codigo, de=ANOS[0], ate=ANOS[1]):
    url = endereco(codigo, de, ate, 1, "id")
    d, resto = pede(url)
    registra(pasta, codigo, de, ate, "conta", d["meta"]["count"], len(d["results"]), url)
    print(f"{codigo} {de}-{ate}: {d['meta']['count']}  {resto}", flush=True)
    time.sleep(1)
    return d["meta"]["count"]


def coleta(pasta, codigo, de=ANOS[0], ate=ANOS[1]):
    """Baixa uma consulta; se não couber numa página, divide a faixa de anos ao meio."""
    arq = pasta / f"{codigo}_{de}-{ate}.json"
    if not arq.exists():
        url = endereco(codigo, de, ate, POR_PAGINA, CAMPOS)
        d, _ = pede(url)
        registra(pasta, codigo, de, ate, "coleta", d["meta"]["count"], len(d["results"]), url)
        arq.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        time.sleep(1)
    d = json.loads(arq.read_text(encoding="utf-8"))
    n, r = d["meta"]["count"], len(d["results"])
    print(f"{codigo} {de}-{ate}: {n} na base, {r} recebidos", flush=True)
    if n > r:
        if de == ate:
            sys.exit(f"PAROU: {codigo} em {de} não cabe numa página")
        meio = (de + ate) // 2 if ate - de < 8 else ate - (ate - de) // 3      # há mais trabalhos nos anos recentes
        coleta(pasta, codigo, de, meio)
        coleta(pasta, codigo, meio + 1, ate)


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("conta", "coleta"):
        sys.exit(__doc__)
    pasta = Path(sys.argv[2])
    pasta.mkdir(exist_ok=True)
    for c in sys.argv[3:] or CONSULTAS:
        (conta if sys.argv[1] == "conta" else coleta)(pasta, c)
