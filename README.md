# Índice de pobreza multidimensional dos municípios de Minas Gerais

Código, dados tratados e resultados do artigo "Pesos por Otimização em um Índice de Pobreza Multidimensional dos
Municípios de Minas Gerais (Censos de 2000, 2010 e 2022)".

O índice junta seis privações nos 853 municípios, com seis formas de dar peso: pesos iguais, AHP, TOPSIS, BoD, MaxS e
MaxIR. À parte, os indicadores do Censo de 2022 são estimados a partir dos de 2010 e de dados de satélite, com Random
Forest, SVM polinomial e Gradient Boosting.

## Instalação

Python 3.11.9 e as bibliotecas de `requirements.txt`, nas versões usadas:

```
python -m pip install -r requirements.txt
```

## Como rodar

Na raiz do repositório:

```
python -X utf8 rodar_tudo.py
```

Roda tudo, em ordem, em cerca de 2 h 30 min a 3 h 15 min. Para rodar só os índices, que não precisam dos dados
originais (cerca de 35 min):

```
python -X utf8 rodar_tudo.py --so indices,otimizacao,comparacao
```

| Etapa | Pasta | O que faz |
|---|---|---|
| 1 | `src/1_censo` | Oito indicadores dos Censos |
| 2 | `src/2_satelite` | Luz noturna e uso do solo por município |
| 3 | `src/3_indices` | Pesos iguais, AHP e TOPSIS |
| 4 | `src/4_otimizacao` | BoD, MaxS e MaxIR |
| 5 | `src/5_comparacao` | Comparação dos seis índices |
| 6 | `src/6_estimacao` | Estimação entre Censos |
| 7 | `src/7_figuras` | Mapas e gráficos |

Os resultados de cada etapa ficam em `resultados/`, na pasta de mesmo número. Os tempos de cada programa estão em
`resultados/tempos/`.

## Dados originais

Não estão no repositório (cerca de 425 MB). Só as etapas 1 e 2 precisam deles; as outras usam `dados/tratados/`.

```
python -X utf8 src/comum/baixa_brutos.py
```

Baixa cada arquivo e confere o SHA-256. A lista, com a fonte e o endereço de cada um, está em
`dados/brutos/MANIFESTO.csv`. As fontes são o IBGE, o Ipeadata, o Harvard Dataverse (luz noturna de Chen et al.) e o
MapBiomas (Coleção 11).

Quatro arquivos vêm do Google Earth Engine e exigem conta. Para refazê-los, instale `earthengine-api==1.7.47`, grave o
nome do seu projeto do Earth Engine em `ee_project.txt`, na raiz, e rode `src/2_satelite/luz_noturna.py` e
`src/2_satelite/uso_do_solo.py`, que buscam esses arquivos. Sem eles, a etapa 2 não roda, mas as tabelas que ela gera
já estão em `dados/tratados/`.

## Testes

```
python -X utf8 -m unittest
```
