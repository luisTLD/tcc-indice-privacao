"""Funções comuns das etapas 1 e 2: baixar com cache, consultar o SIDRA e gravar uma tabela por fonte.

Tudo o que é baixado fica em dados/brutos/ e, na rodada seguinte, é lido de lá: com os brutos no lugar, nada usa a rede.
Para baixar todos os brutos de uma vez e conferir cada um: baixa_brutos.py.

Formato das tabelas por fonte (dados/tratados/por_fonte/<fonte>.csv), conferido por salvar():
- formato longo: uma linha por município e ano, colunas cod_ibge (7 dígitos), ano e as variáveis da fonte;
- os 853 municípios de Minas Gerais;
- toda variável descrita em <fonte>_dicionario.csv (descrição, unidade, fonte, anos).
"""
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import requests
import truststore

from config import BRUTOS, POR_FONTE, TRATADOS

truststore.inject_into_ssl()  # usa os certificados do Windows (a API do IBGE manda a cadeia incompleta)

ANOS_CENSO = (2000, 2010, 2022)
ANOS = tuple(range(2000, 2026))                      # anos das séries de satélite
UA = {"User-Agent": "Mozilla/5.0 (pesquisa academica)"}


# ---------------------------------------------------------------- download
def get(url, params=None, tentativas=4, timeout=120, **kw):
    """GET com novas tentativas e espera crescente (APIs públicas são instáveis)."""
    kw.setdefault("headers", UA)
    for i in range(tentativas):
        try:
            r = requests.get(url, params=params, timeout=timeout, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if i == tentativas - 1:
                raise
            time.sleep(3 * 2 ** i)


def json_para_gravar(resposta):
    """O texto da resposta em UTF-8, com a quebra de linha do Windows, onde os brutos foram baixados: assim o SHA-256 de
    um arquivo baixado de novo, em qualquer sistema, é o mesmo do MANIFESTO.csv se o conteúdo não mudou. O Ipeadata
    escreve o próprio endereço na primeira linha, às vezes com www e às vezes sem: fica sem."""
    texto = resposta.text.replace("http://www.ipeadata.gov.br/api/odata4/$metadata",
                                  "http://ipeadata.gov.br/api/odata4/$metadata")
    return texto.replace("\n", "\r\n").encode("utf-8")


def get_json(url, cache, tentativas=4):
    """Baixa um JSON e guarda em cache; se o cache existe, lê dele. Resposta vazia ou inválida não vai para o cache."""
    cache = Path(cache)
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    r = get(url, tentativas=tentativas)
    js = r.json()                                    # erro aqui se a resposta não for JSON
    if js in (None, [], {}):
        raise ValueError(f"resposta vazia: {url}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(json_para_gravar(r))
    return js


# ---------------------------------------------------------------- municípios
def municipios_mg():
    """Os 853 municípios de MG com as regiões (tabela gravada por 1_censo/municipios.py)."""
    return pd.read_csv(TRATADOS / "municipios_mg.csv")


# ---------------------------------------------------------------- SIDRA (API de agregados v3)
def _valor_sidra(v):
    """'-' é zero absoluto; '...', '..', 'X' (sigilo) e vazio viram NaN."""
    if v is None:
        return float("nan")
    v = str(v).strip()
    if v == "-":
        return 0.0
    try:
        return float(v)
    except ValueError:
        return float("nan")


def sidra(tabela, periodos, variaveis="all", classificacao=None, nivel="N6[N3[31]]"):
    """Consulta uma tabela do SIDRA pela API servicodados (municípios de MG por padrão) e devolve formato longo.

    periodos: lista de anos ou "all"; variaveis: lista de ids ou "all"; classificacao: texto da API, ex. "61[all]"
    ou "1[0]|61[92853]". Cache em dados/brutos/sidra_mg/. Colunas: cod_ibge, ano, var_id, variavel, unidade,
    uma coluna por classificação (nome da categoria) e valor.
    """
    per = periodos if isinstance(periodos, str) else "|".join(map(str, periodos))
    var = variaveis if isinstance(variaveis, str) else "|".join(map(str, variaveis))
    url = f"https://servicodados.ibge.gov.br/api/v3/agregados/{tabela}/periodos/{per}/variaveis/{var}?localidades={nivel}"
    if classificacao:
        url += f"&classificacao={classificacao}"
    nome = f"t{tabela}_p{per}_v{var}_c{classificacao or ''}_{nivel}".replace("|", "-")
    nome = "".join(c if c.isalnum() or c in "-_" else "_" for c in nome)
    curto = f"{nome[:150]}_{hashlib.md5(url.encode()).hexdigest()[:10]}"   # o hash da URL evita colisão de nomes
    js = get_json(url, BRUTOS / "sidra_mg" / f"{curto}.json")
    linhas = []
    for v in js:
        for res in v["resultados"]:
            cats = {}
            for c in res["classificacoes"]:
                (cid, cnome), = c["categoria"].items()
                cats[c["nome"]] = cnome
            for s in res["series"]:
                cod = int(s["localidade"]["id"])
                for ano, val in s["serie"].items():
                    linhas.append({"cod_ibge": cod, "ano": int(ano), "var_id": int(v["id"]), "variavel": v["variavel"],
                                   "unidade": v["unidade"], **cats, "valor": _valor_sidra(val)})
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------- saída padronizada
def salvar(df, fonte, dicionario, completo=True):
    """Confere o formato e grava dados/tratados/por_fonte/<fonte>.csv e <fonte>_dicionario.csv.

    dicionario: lista de dicts com variavel, descricao, unidade, fonte (url ou nome), anos.
    completo=True exige os 853 municípios em todo ano presente.
    """
    mg = set(municipios_mg().cod_ibge)
    df = df.copy()
    df["cod_ibge"] = df["cod_ibge"].astype(int)
    df["ano"] = df["ano"].astype(int)
    assert not df.duplicated(["cod_ibge", "ano"]).any(), f"{fonte}: cod_ibge x ano duplicado"
    fora = set(df.cod_ibge) - mg
    assert not fora, f"{fonte}: códigos fora de MG {sorted(fora)[:5]}"
    if completo:
        for ano, g in df.groupby("ano"):
            falta = mg - set(g.cod_ibge)
            assert not falta, f"{fonte} {ano}: faltam {len(falta)} municípios"
    vars_ = [c for c in df.columns if c not in ("cod_ibge", "ano")]
    dic = pd.DataFrame(dicionario)
    assert set(vars_) == set(dic.variavel), f"{fonte}: dicionário não bate {set(vars_) ^ set(dic.variavel)}"
    for c in vars_:
        assert pd.api.types.is_numeric_dtype(df[c]), f"{fonte}: {c} não é numérica"
    POR_FONTE.mkdir(parents=True, exist_ok=True)
    df.sort_values(["cod_ibge", "ano"]).to_csv(POR_FONTE / f"{fonte}.csv", index=False)
    dic.to_csv(POR_FONTE / f"{fonte}_dicionario.csv", index=False, encoding="utf-8-sig")
    nulos = df[vars_].isna().mean().mul(100).round(1)
    print(f"[ok] {fonte}: {len(df)} linhas, anos {df.ano.min()}–{df.ano.max()}, {len(vars_)} variáveis"
          + (f" | % nulos: {nulos[nulos > 0].to_dict()}" if (nulos > 0).any() else ""))
