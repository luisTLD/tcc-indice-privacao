"""Caminhos, sementes e limites do projeto, num lugar só. Os programas tiram daqui toda pasta que leem ou gravam.

As pastas são relativas à raiz do repositório: ela pode ficar em qualquer lugar. Só define nomes: não cria pastas nem lê
arquivos.
"""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------- dados
BRUTOS = RAIZ / "dados" / "brutos"                   # downloads originais (fora do git; MANIFESTO.csv)
APOIO = RAIZ / "dados" / "apoio"                     # duas listas pequenas, feitas por nós, que o código lê
TRATADOS = RAIZ / "dados" / "tratados"               # municípios, indicadores do Censo e painel com o satélite
POR_FONTE = TRATADOS / "por_fonte"                   # uma tabela por fonte (município x ano)
BASES = TRATADOS / "estimacao"                       # matrizes do modelo entre Censos
JULGAMENTOS = RAIZ / "dados" / "julgamentos"         # comparações do AHP, feitas à mão
LITERATURA = RAIZ / "dados" / "literatura"           # a busca de literatura: consultas e trabalhos registrados

# ---------------------------------------------------------------- resultados, uma pasta por etapa
RESULTADOS = RAIZ / "resultados"
RES_CENSO = RESULTADOS / "1_censo"
RES_SATELITE = RESULTADOS / "2_satelite"
RES_INDICES = RESULTADOS / "3_indices"
RES_OTIMIZACAO = RESULTADOS / "4_otimizacao"
RES_COMPARACAO = RESULTADOS / "5_comparacao"
RES_ESTIMACAO = RESULTADOS / "6_estimacao"
RES_FIGURAS = RESULTADOS / "7_figuras"
VALIDACAO = RES_ESTIMACAO / "validacao"              # validação cruzada no par 2000-2010
TESTE = RES_ESTIMACAO / "teste"                      # teste 2010-2022
ESTIMATIVAS = RES_ESTIMACAO / "estimativas"          # anos sem Censo
SEM_SATELITE = RES_ESTIMACAO / "sem_satelite"        # o modelo sem as entradas de satélite
AUDITORIA = RES_ESTIMACAO / "auditoria"              # conferência das bases do modelo
CONFERENCIAS = RES_ESTIMACAO / "conferencias"        # contas refeitas e números que o texto cita

# ---------------------------------------------------------------- sementes e sorteios
# Todo sorteio usa a semente 2026 ou uma somada a ela, para não repetir outro sorteio: 2027 nos 20.000 vetores de pesos
# (4_otimizacao), 2027 a 2031 nas partes internas da validação e 2033 no satélite embaralhado do teste (6_estimacao), e
# 2034 na repetição das buscas com outros limites (5_comparacao).
SEMENTE = 2026
N_BLOCOS = 2000                                      # sorteios de regiões inteiras nos intervalos de 95%

# ---------------------------------------------------------------- limites
LIM_DIM = (0.2, 0.5)                                 # menor e maior peso de cada dimensão nos índices otimizados
N_JOBS = 15                                          # processos em paralelo (muda a velocidade, não os resultados)
