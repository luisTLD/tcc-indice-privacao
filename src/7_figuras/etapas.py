"""Figura das etapas do estudo: as seis pastas de src/ que fazem as contas e o que uma passa para a outra.

Cada caixa é uma pasta; cada seta, um arquivo que a etapa de chegada lê da etapa de partida. A sétima pasta, 7_figuras, só
desenha. Grava, em resultados/7_figuras/, etapas.png, etapas.pdf e etapas.csv.
"""
import sys
from pathlib import Path

import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import RAIZ, RES_FIGURAS                   # noqa: E402
from estilo import LARGURA, TINTA, TINTA_2, grava, nova_figura    # noqa: E402

# pasta, título, o que a etapa faz, posição e tamanho da caixa em cm (esquerda, baixo, largura, altura)
ETAPAS = [("1_censo", "1. Censo", "2000, 2010 e 2022\n853 municípios\n8 indicadores", (0.2, 2.7, 3.1, 2.2)),
          ("2_satelite", "2. Satélite", "Luz noturna\ne uso do solo", (0.2, 0.15, 3.1, 1.8)),
          ("3_indices", "3. Índices", "6 privações\nPesos iguais, AHP\ne TOPSIS", (4.1, 2.7, 3.1, 2.2)),
          ("4_otimizacao", "4. Otimização", "Pesos calculados:\nBoD, MaxS\ne MaxIR", (7.9, 2.7, 3.1, 2.2)),
          ("5_comparacao", "5. Comparação", "5 medidas e listas\nde prioridade,\nnos seis índices", (11.7, 2.7, 3.1, 2.2)),
          ("6_estimacao", "6. Estimação entre Censos, à parte dos índices",
           "Reta de convergência, Random Forest, SVM polinomial\ne Gradient Boosting; teste de 2010 a 2022",
           (4.1, 0.15, 10.7, 1.8))]
SETAS = [("1_censo", "3_indices"), ("3_indices", "4_otimizacao"), ("4_otimizacao", "5_comparacao"),
         ("1_censo", "6_estimacao"), ("2_satelite", "6_estimacao")]
ALTURA = 5.05                                          # cm


def desenha():
    fig = nova_figura(ALTURA)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, LARGURA), ylim=(0, ALTURA))
    ax.set_axis_off()
    caixa = {}
    for pasta, titulo, texto, (x, y, largo, alto) in ETAPAS:
        caixa[pasta] = (x, y, largo, alto)
        a_parte = pasta in ("2_satelite", "6_estimacao")
        ax.add_patch(FancyBboxPatch((x, y), largo, alto, boxstyle="round,pad=0,rounding_size=0.12", linewidth=0.8,
                                    facecolor="white" if a_parte else "#e8f1fd", edgecolor=TINTA,
                                    linestyle=(0, (4, 2)) if a_parte else "-"))
        for i, linha in enumerate([titulo, *texto.split("\n")]):       # linha a linha: as caixas vizinhas ficam alinhadas
            ax.text(x + 0.18, y + alto - 0.4 - 0.36 * i - 0.06 * (i > 0), linha, fontweight="normal" if i else "bold")
        ax.text(x + 0.18, y + 0.18, f"src/{pasta}", color=TINTA_2)
    seta = {"arrowstyle": "-|>", "color": TINTA, "linewidth": 1.0, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 9}
    for de, para in SETAS:
        (x0, y0, l0, a0), (x1, y1, _, a1) = caixa[de], caixa[para]
        if y0 == y1:                                   # na mesma linha: reta
            ax.annotate("", (x1, y0 + a0 / 2), (x0 + l0, y0 + a0 / 2), arrowprops=seta)
        else:                                          # do Censo para a estimação: desce pelo vão entre as colunas
            meio, chega = x0 + l0 + 0.3, y1 + a1 * 0.8
            ax.plot([x0 + l0, meio, meio], [y0 + a0 * 0.2, y0 + a0 * 0.2, chega], color=TINTA, linewidth=1.0,
                    solid_joinstyle="miter")
            ax.annotate("", (x1, chega), (meio, chega), arrowprops=seta)
    grava(fig, "etapas")


if __name__ == "__main__":
    for pasta, *_ in ETAPAS:
        assert (RAIZ / "src" / pasta).is_dir(), pasta
    desenha()
    pd.DataFrame([{"pasta": p, "titulo": t, "conteudo": c.replace("\n", " "),
                   "recebe_de": "; ".join(de for de, para in SETAS if para == p)} for p, t, c, _ in ETAPAS]
                 ).to_csv(RES_FIGURAS / "etapas.csv", index=False)
