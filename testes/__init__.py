"""Testes do repositório. Na raiz: python -X utf8 -m unittest (cerca de 10 segundos).

test_faixas, test_topsis, test_ahp, test_otimizacao, test_medidas, test_contribuicao, test_normalizacao,
test_limites, test_agua, test_estimacao
    as funções de cada etapa, com exemplos pequenos conferidos à mão e, em alguns casos, a mesma conta por outro caminho.
test_tempos
    as tabelas de resultados/tempos/ e como são montadas. Nada é medido.
test_figuras
    os números de cada figura contra os resultados de origem e a largura dos PDF. Nada é desenhado.
test_tabelas_do_artigo
    as tabelas publicadas contra os arquivos de resultados/ e contra a conta refeita.
test_busca
    os pedidos da busca de literatura, montados pelo programa, contra os registrados em dados/literatura/.
test_brutos
    o SHA-256 de cada arquivo de dados/brutos/ (só os que existirem), os endereços e o aviso do rodar_tudo.py quando
    falta algum.

Os que usam dados precisam de dados/tratados/ e de resultados/. Nenhum programa do projeto é rodado e nada é gravado
na pasta do projeto.
"""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
for pasta in ("comum", "1_censo", "3_indices", "4_otimizacao", "5_comparacao", "6_estimacao"):
    sys.path.insert(0, str(RAIZ / "src" / pasta))

if (RAIZ / "testes" / "test_numeros_do_texto.py").exists() and not (RAIZ / "artigo" / "artigo.md").exists():
    print("AVISO: sem a pasta artigo/, os números do texto não são conferidos (testes pulados)", file=sys.stderr)
if not (RAIZ / "dados" / "brutos" / "MANIFESTO.csv").exists():
    print("AVISO: sem dados/brutos/MANIFESTO.csv, os brutos não são conferidos (testes pulados)", file=sys.stderr)
