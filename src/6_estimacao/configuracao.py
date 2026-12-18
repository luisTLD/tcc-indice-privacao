"""Configuração do modelo: uma só, igual para os 8 indicadores e as 3 técnicas. A validação a usa e a grava em
validacao/configuracao.json; os programas seguintes a leem de lá, pela tabela escolhas_validacao.csv.

- estrutura "residuo": reta de convergência no nível próprio mais a técnica no que sobra da reta
  (definicoes.RetaMaisTecnica);
- transf "logit": percentuais em logit, renda em log e moradores no próprio valor (motor.escala);
- conjuntos: a lista de entradas, com o rótulo "E";
- media3: nenhum programa lê; registra que a média das três técnicas também é calculada. Fica porque faz parte da
  tabela registrada antes do teste, e tirar mudaria o SHA-256 dela;
- grade: quantas combinações de hiperparâmetros são sorteadas para cada técnica (definicoes.grade);
- rf_arvores: número de árvores do Random Forest.
"""
from definicoes import ENTRADAS

CONJUNTO = "E"                                         # rótulo da lista de entradas na coluna "conjunto" das tabelas
CICLO = "r00"                                          # rótulo da configuração na coluna "ciclo" das tabelas

CONFIGURACAO = {"estrutura": "residuo", "transf": "logit", "conjuntos": {CONJUNTO: ENTRADAS}, "media3": True,
                "grade": {"SVM poli": 12, "Random Forest": 8, "Gradient Boosting": 10},
                "rf_arvores": 300}
