"""Duas figuras sobre os pesos.

- pesos_metodos: o peso de cada privação nos quatro métodos com pesos comuns a todos os municípios e, num quadro separado,
  a participação de cada dimensão no BoD em 2022, que é outra medida: no BoD cada município tem os próprios pesos.
- pesos_e_variacao: os mesmos pesos, ao lado da parte da variação do índice em 2022 que vem de cada privação
  (contribuicao.py): o peso não diz sozinho o quanto uma privação manda na ordem dos municípios.

Lê pesos.csv e bod_participacao.csv, em resultados/4_otimizacao/, e resultados/5_comparacao/contribuicao.csv. Grava os PNG
e os PDF em resultados/7_figuras/, com os dados em pesos_metodos.csv, pesos_bod.csv e pesos_e_variacao.csv.
"""
import sys
from pathlib import Path

import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import RES_COMPARACAO, RES_FIGURAS, RES_OTIMIZACAO    # noqa: E402
from estilo import AZUIS, LARGURA, TINTA, TINTA_2, grava, nova_figura    # noqa: E402
from indices import DIMENSAO, DIMENSOES, PRIVACOES                # noqa: E402

ANO = 2022
METODOS = {"iguais": ("Pesos iguais", "fixo"), "AHP": ("AHP", "fixo"), "MaxS": ("MaxS", "3 Censos"), "MaxIR": ("MaxIR", "3 Censos")}
NOMES = {"pobres": "Pobres", "sem_agua": "Sem água da rede", "sem_esgoto": "Sem esgoto na rede", "sem_lixo": "Sem lixo coletado",
         "analf": "Não alfabetizados","sem_fund": "Sem fundamental"}
# do alto para baixo, com um vão entre as dimensões
Y = {p: -(i + 0.6 * DIMENSOES.index(DIMENSAO[p])) for i, p in enumerate(PRIVACOES)}
ALTO_BARRA = 0.62


def dados():
    """Peso e parte da variação por método e privação, e a participação das dimensões no BoD."""
    p = pd.read_csv(RES_OTIMIZACAO / "pesos.csv").set_index(["metodo", "base", "privacao"]).peso
    c = pd.read_csv(RES_COMPARACAO / "contribuicao.csv").set_index(["ano", "indice", "privacao"])
    t = pd.DataFrame([{"metodo": m, "dimensao": DIMENSAO[j], "privacao": j, "peso": p[m, base, j],
                       "parte_da_variacao": c.parte_da_variacao[ANO, m, j]} for m, (_, base) in METODOS.items() for j in PRIVACOES])
    assert abs(t.groupby("metodo")[["peso", "parte_da_variacao"]].sum() - 1).max().max() < 1e-9
    b = pd.read_csv(RES_OTIMIZACAO / "bod_participacao.csv")
    b = b[(b.ano == ANO) & b.dimensao.isin(DIMENSOES)][["dimensao", "q1", "mediana", "q3"]]
    return t, b.set_index("dimensao").loc[DIMENSOES].reset_index()


def eixo(fig, esquerda, largura, baixo, alto, titulo, primeiro, maximo=0.4):
    """Um quadro com as seis privações; os nomes só no primeiro. Posições em cm."""
    h = fig.get_figheight() * 2.54
    ax = fig.add_axes([esquerda / LARGURA, baixo / h, largura / LARGURA, alto / h])
    ax.set(xlim=(0, maximo), ylim=(min(Y.values()) - 0.6, 0.6), yticks=list(Y.values()))
    ax.set_xticks([0, 0.2, 0.4], ["0", "0,2", "0,4"])
    ax.set_yticklabels([NOMES[p] for p in Y] if primeiro else [])
    ax.tick_params(length=0, pad=3)
    ax.grid(axis="x", color="#d9d9d9", linewidth=0.5)
    ax.set_axisbelow(True)
    for lado in ("top", "right", "bottom"):
        ax.spines[lado].set_visible(False)
    ax.spines["left"].set_color(TINTA_2)
    ax.set_title(titulo, fontweight="bold", pad=5, loc="left")
    return ax


def figura_dos_pesos(t, b):
    altura, baixo, alto = 7.6, 1.6, 4.3
    fig = nova_figura(altura)
    for i, (m, (nome, _)) in enumerate(METODOS.items()):
        ax = eixo(fig, 2.95 + i * 2.1, 1.55, baixo, alto, nome, i == 0)
        x = t[t.metodo == m]
        ax.barh([Y[p] for p in x.privacao], x.peso, ALTO_BARRA, color=AZUIS[3])
    fig.text(2.95 / LARGURA, 7.2 / altura, "Peso de cada privação", va="center", fontweight="bold")
    fig.text(2.95 / LARGURA, 6.82 / altura, "o mesmo para todos os municípios; os seis somam 1", va="center")

    fig.text(2.95 / LARGURA, 0.55 / altura, "Pesos iguais e AHP: fixos. MaxS e MaxIR: calculados\ncom os três Censos juntos.",
             va="center", linespacing=1.15)

    # o BoD num quadro com moldura, com outra forma de marca: não é peso
    fig.add_artist(Rectangle((11.2 / LARGURA, 0.08 / altura), 3.72 / LARGURA, (altura - 0.16) / altura, transform=fig.transFigure,
                             facecolor="#f4f4f4", edgecolor=TINTA_2, linewidth=0.6, zorder=-5))
    ax = eixo(fig, 11.55, 2.95, baixo, alto, "", False, 0.6)
    ax.set_facecolor("none")
    ax.set_xticks([0, 0.2, 0.4, 0.6], ["0", "0,2", "0,4", "0,6"])
    ax.spines["left"].set_visible(False)
    for d, q1, mediana, q3 in b.itertuples(index=False):
        y = sum(Y[p] for p in PRIVACOES if DIMENSAO[p] == d) / sum(DIMENSAO[p] == d for p in PRIVACOES)
        ax.plot([q1, q3], [y, y], color=TINTA, linewidth=1.6, solid_capstyle="butt")
        ax.plot(mediana, y, "o", color="white", markeredgecolor=TINTA, markeredgewidth=1.2, markersize=6)
        ax.text(0.01, y + 0.42, d.capitalize(), va="center")
    fig.text(11.4 / LARGURA, 7.2 / altura, "BoD: outra medida", va="center", fontweight="bold")
    fig.text(11.4 / LARGURA, 6.98 / altura, f"não é peso: é a parte do\nescore do município que\nvem da dimensão, em {ANO}", va="top",
             linespacing=1.15)
    fig.legend(handles=[Line2D([], [], linestyle="none", marker="o", markerfacecolor="white", markeredgecolor=TINTA, markeredgewidth=1.2, markersize=6,
                               label="mediana"),
                        Line2D([], [], color=TINTA, linewidth=1.6, label="metade central\ndos municípios")],
               loc="lower left", bbox_to_anchor=(11.35 / LARGURA, 0.12 / altura), frameon=False, borderaxespad=0, borderpad=0,
               handlelength=1.6, handletextpad=0.6, labelspacing=0.15)
    grava(fig, "pesos_metodos")


def figura_peso_e_variacao(t):
    altura, baixo, alto = 6.6, 0.75, 4.6
    fig = nova_figura(altura)
    for i, (m, (nome, _)) in enumerate(METODOS.items()):
        ax = eixo(fig, 2.95 + i * 3.05, 2.5, baixo, alto, nome, i == 0)
        x = t[t.metodo == m]
        y = pd.Series([Y[p] for p in x.privacao], index=x.index)
        ax.barh(y + 0.2, x.peso, 0.36, color=AZUIS[1])
        ax.barh(y - 0.2, x.parte_da_variacao, 0.36, color=AZUIS[3])
    fig.legend(handles=[Patch(color=AZUIS[1], label="Peso"),
                        Patch(color=AZUIS[3], label=f"Parte na variação do índice entre os municípios, em {ANO}")],
               loc="upper left", bbox_to_anchor=(2.95 / LARGURA, 0.98), ncols=2, frameon=False, borderaxespad=0,
               handlelength=1.4, columnspacing=1.6, borderpad=0)
    grava(fig, "pesos_e_variacao")


if __name__ == "__main__":
    t, b = dados()
    figura_dos_pesos(t, b)
    figura_peso_e_variacao(t)
    t.drop(columns="parte_da_variacao").to_csv(RES_FIGURAS / "pesos_metodos.csv", index=False)
    b.to_csv(RES_FIGURAS / "pesos_bod.csv", index=False)
    t.to_csv(RES_FIGURAS / "pesos_e_variacao.csv", index=False)
    print(t.pivot(index="privacao", columns="metodo", values=["peso", "parte_da_variacao"]).round(3).to_string())
    print(b.round(3).to_string(index=False))
