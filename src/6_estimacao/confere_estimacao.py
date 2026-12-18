"""Duas conferências dos resultados da estimação.

1. O que o satélite acrescenta: quanto o erro muda sem as entradas de satélite, na validação e no teste, com intervalo
   de 95% por reamostragem de regiões imediatas inteiras.
2. Água: se o resultado do teste depende da definição de "água da rede" usada no Censo de 2022. O treino, de 2000 a
   2010, não depende dela: as previsões são as mesmas e muda só o valor real de 2022.

Lê: teste/teste_previsoes.csv e sem_satelite/sem_satelite_previsoes.csv (resultados/6_estimacao/) e
dados/tratados/alvos_censo.csv.
Grava em resultados/6_estimacao/: sem_satelite/sem_satelite_intervalos.csv, conferencias/agua_definicao.csv e
conferencias/numeros_do_texto.csv (os números citados no artigo, cada um com um nome).

Uso: python -X utf8 src/6_estimacao/confere_estimacao.py  (cerca de 5 segundos)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import CONFERENCIAS, N_BLOCOS, SEM_SATELITE, SEMENTE, TESTE, TRATADOS    # noqa: E402
from definicoes import MEDIA_DAS_3, TECNICAS, le_resultado    # noqa: E402

INDICADORES = {"renda_pc_real": "Renda", "pct_pobres_linha_fixa": "Pobres", "pct_dom_agua_rede": "Água",
               "pct_dom_esgoto_rede": "Esgoto", "pct_dom_lixo_coletado": "Lixo",
               "taxa_alfabetizacao_15mais": "Alfabetização", "pct_25mais_fund_completo": "Fundamental",
               "moradores_por_domicilio": "Moradores"}
SIGLAS = {"Random Forest": "RF", "SVM poli": "SVM", "Gradient Boosting": "GB", MEDIA_DAS_3: "Média 3"}
AGUA = "pct_dom_agua_rede"


def br(x, casas):
    return f"{x:.{casas}f}".replace(".", ",")


def variacao_do_erro(a, b, regioes):
    """Soma dos erros a / soma dos erros b - 1, em %, com intervalo de 95% por reamostragem de regiões inteiras."""
    g = np.asarray(regioes)
    sa, sb = (pd.Series(np.asarray(v, float)).groupby(g).sum().to_numpy() for v in (a, b))
    idx = np.random.default_rng(SEMENTE).integers(0, len(sa), size=(N_BLOCOS, len(sa)))
    r = 100 * (sa[idx].sum(1) / sb[idx].sum(1) - 1)
    return 100 * (sa.sum() / sb.sum() - 1), np.percentile(r, 2.5), np.percentile(r, 97.5)


def leitura(lo, hi):
    """O que o intervalo da variação do erro diz."""
    return "piora" if lo > 0 else "melhora" if hi < 0 else "empata"


def confere_satelite(previsoes):
    """A tabela da variação do erro sem o satélite e, nas 24 combinações de indicador e técnica de cada período, quantas
    pioram, empatam e melhoram."""
    linhas, contagem = [], {p: {"piora": 0, "empata": 0, "melhora": 0} for p in ("validação", "teste")}
    for a, rotulo in INDICADORES.items():
        linha = {"Indicador": rotulo}
        for periodo in contagem:
            for t, sigla in SIGLAS.items():
                d = previsoes[(previsoes.alvo == a) & (previsoes.tecnica == t) & (previsoes.periodo == periodo)]
                v, lo, hi = variacao_do_erro(np.abs(d.p_sem_satelite - d.y1), np.abs(d.p_completo - d.y1), d.cod_imediata)
                linha[f"{periodo} {sigla}"] = f"{br(v, 1)} ({leitura(lo, hi)})"
                if t in TECNICAS:
                    contagem[periodo][leitura(lo, hi)] += 1
        linhas.append(linha)
    return pd.DataFrame(linhas), contagem


def confere_agua(teste, censo22):
    """As previsões do teste contra as duas definições da água em 2022: a tabela e os números que o texto cita."""
    d = teste[teste.alvo == AGUA]
    base = d[d.tecnica == TECNICAS[0]].set_index("cod_ibge")
    metodos = {"Repetir 2010": base.p_persistencia, "Convergência": base.p_convergencia}
    metodos |= {t: d[d.tecnica == t].set_index("cod_ibge").p_frente.reindex(base.index) for t in SIGLAS}
    metodos = {m: p.to_numpy(float) for m, p in metodos.items()}
    censo22 = censo22.reindex(base.index)
    y0, y1 = base.y0.to_numpy(float), base.y1.to_numpy(float)
    outra = censo22.pct_dom_agua_rede_principal.to_numpy(float)
    assert np.allclose(censo22[AGUA].to_numpy(float), y1) and not np.isnan(outra).any()

    resultado = {"melhora": "erra menos", "piora": "erra mais", "empata": "empata"}
    linhas, numeros = [], {}
    for chave, rotulo, y in (("base", "ligação à rede (a do artigo)", y1), ("alt", "rede como forma principal", outra)):
        mg, mudanca, queda = br(np.average(y, weights=censo22.n_domicilios), 2), br((y - y0).mean(), 2), int((y < y0).sum())
        linha = {"Definição da água em 2022": rotulo, "Minas Gerais (%)": mg,
                 "Mudança média 2010 a 2022 (p.p.)": mudanca, "Municípios em queda": queda}
        numeros |= {f"agua_{chave}_mudanca": mudanca, f"agua_{chave}_queda": str(queda), f"agua_{chave}_mg": mg}
        for m, p in metodos.items():
            nome = SIGLAS.get(m, m)
            linha[nome] = numeros[f"agua_{chave}_eam_{nome}"] = br(np.abs(p - y).mean(), 2)
        for regra in ("Repetir 2010", "Convergência"):
            lidos = [resultado[leitura(*variacao_do_erro(np.abs(metodos[t] - y), np.abs(metodos[regra] - y),
                                                         base.cod_imediata)[1:])] for t in TECNICAS]
            linha[f"RF, SVM e GB × {regra.lower()}"] = ", ".join(lidos)
            for v in resultado.values():
                numeros[f"agua_{chave}_{regra.split(' ')[0].lower()}_{v.replace(' ', '_')}"] = str(lidos.count(v))
        linhas.append(linha)
    return pd.DataFrame(linhas), numeros


if __name__ == "__main__":
    teste = le_resultado(TESTE / "teste_previsoes.csv", "teste.py")
    sem_satelite = le_resultado(SEM_SATELITE / "sem_satelite_previsoes.csv", "sem_satelite_previsoes.py")
    censo = pd.read_csv(TRATADOS / "alvos_censo.csv")
    CONFERENCIAS.mkdir(parents=True, exist_ok=True)

    tabela, contagem = confere_satelite(sem_satelite)
    tabela.to_csv(SEM_SATELITE / "sem_satelite_intervalos.csv", index=False)
    print("Variação do erro sem o satélite (%) e leitura pelo intervalo de 95%:")
    print(tabela.to_string(index=False))
    for periodo, n in contagem.items():
        print(f"{periodo}, nas 24 combinações: sem o satélite o erro piora em {n['piora']}, empata em {n['empata']} e "
              f"melhora em {n['melhora']}")

    tabela, numeros = confere_agua(teste, censo[censo.ano == 2022].set_index("cod_ibge"))
    tabela.to_csv(CONFERENCIAS / "agua_definicao.csv", index=False)
    print("\nAs previsões do teste contra as duas definições da água em 2022 (erro absoluto médio, p.p.):")
    print(tabela.to_string(index=False))

    for periodo, n in contagem.items():
        numeros |= {f"sat_{periodo}_{k}": str(v) for k, v in n.items()}
    pd.DataFrame({"nome": list(numeros), "valor": list(numeros.values())}
                 ).to_csv(CONFERENCIAS / "numeros_do_texto.csv", index=False)
