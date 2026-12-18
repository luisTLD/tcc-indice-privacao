"""O que as figuras têm em comum: tamanho, letra, cores, a malha dos municípios, a escala, o norte e como gravar.

Cada figura é desenhada no tamanho em que entra no artigo, com a largura do texto do modelo da SBC (15 cm), e nenhuma
letra é menor que 8 pt nesse tamanho. Os PDF saem sem data de criação: rodar de novo dá o mesmo arquivo.
"""
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                        # noqa: E402
import shapely                                         # noqa: E402
from matplotlib import patheffects                     # noqa: E402
from matplotlib.patches import Rectangle               # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import RES_FIGURAS, TRATADOS               # noqa: E402

CM = 1 / 2.54
LARGURA = 15.0                                         # cm: largura do texto no modelo da SBC
LETRA = 8                                              # pt: a menor letra de todas as figuras
TINTA, TINTA_2, LINHA = "#191919", "#555555", "#8c8c8c"
AZUIS = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]    # do claro ao escuro: também se ordenam em cinza
METRICA = "EPSG:31983"                                 # SIRGAS 2000 / UTM 23S, em metros: o fuso que cobre o centro de Minas
SIMPLIFICA = 300                                       # m: menos que a espessura das linhas no tamanho final

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": LETRA,
    "axes.titlesize": LETRA, "axes.labelsize": LETRA, "xtick.labelsize": LETRA, "ytick.labelsize": LETRA,
    "legend.fontsize": LETRA, "legend.title_fontsize": LETRA, "text.color": TINTA, "axes.labelcolor": TINTA,
    "xtick.color": TINTA, "ytick.color": TINTA, "pdf.fonttype": 42, "hatch.linewidth": 0.6, "axes.linewidth": 0.6})


def nova_figura(altura):
    """Figura com a largura do texto e a altura dada, em cm."""
    return plt.figure(figsize=(LARGURA * CM, altura * CM))


def grava(fig, nome):
    """PNG (300 dpi) e PDF em resultados/7_figuras/, no tamanho exato. Para se alguma letra for menor que a mínima."""
    for ax in fig.axes:
        if not ax.axison:                              # mapa: o geopandas escreve nomes de eixo que não são desenhados
            ax.set(xlabel="", ylabel="")
    fig.canvas.draw()
    letras = {t.get_text(): t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip() and t.get_visible()}
    assert min(letras.values()) >= LETRA, (nome, {t: p for t, p in letras.items() if p < LETRA})
    RES_FIGURAS.mkdir(parents=True, exist_ok=True)
    fig.savefig(RES_FIGURAS / f"{nome}.png", dpi=300)
    fig.savefig(RES_FIGURAS / f"{nome}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def malha():
    """Os 853 municípios (índice: código do IBGE) e as 13 regiões intermediárias, em metros. O contorno é simplificado sem
    abrir frestas entre vizinhos; serve só para desenhar."""
    geo = gpd.read_file(TRATADOS / "municipios_mg.gpkg")
    geo["cod_ibge"] = geo.cod_ibge.astype(int)
    geo = geo.set_index("cod_ibge").to_crs(METRICA)
    geo["geometry"] = shapely.coverage_simplify(geo.geometry.to_numpy(), SIMPLIFICA)
    regioes = geo.dissolve(by="cod_intermediaria")
    assert len(geo) == 853 and len(regioes) == 13
    return geo, regioes


def contorno_das_regioes(ax, regioes):
    """Linha escura com uma borda branca, para aparecer também sobre os municípios escuros."""
    regioes.boundary.plot(ax=ax, color="white", linewidth=1.5, zorder=3, aspect=None)
    regioes.boundary.plot(ax=ax, color=TINTA, linewidth=0.6, zorder=4, aspect=None)


def eixo_do_mapa(fig, regioes):
    """Um eixo que ocupa a figura inteira, em metros, com o mapa no tamanho que cabe e encostado à direita: o que sobra da
    largura fica à esquerda, para a legenda."""
    ax = fig.add_axes([0, 0, 1, 1])
    x0, y0, x1, y1 = regioes.total_bounds
    folga = 0.01 * (y1 - y0)
    alto = y1 - y0 + 2 * folga
    largo = alto * fig.get_figwidth() / fig.get_figheight()
    assert largo >= x1 - x0 + 2 * folga, "a figura é estreita demais para esta altura"
    ax.set_xlim(x1 + folga - largo, x1 + folga)
    ax.set_ylim(y0 - folga, y1 + folga)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def escala_e_norte(ax, x, y, km=200):
    """Barra de escala a partir de (x, y), em metros, dividida ao meio, e a seta do norte. Os dados do eixo já estão em
    metros: a barra de `km` quilômetros tem km vezes 1.000 unidades."""
    metade, alto = km * 500, 9000
    for i, cor in enumerate((TINTA, "white")):
        ax.add_patch(Rectangle((x + i * metade, y), metade, alto, facecolor=cor, edgecolor=TINTA, linewidth=0.6, zorder=5))
    for k in (0, km // 2, km):
        ax.text(x + k * 1000, y + alto * 1.6, f"{k} km" if k == km else str(k), ha="center", va="bottom")
    xn = x + 2 * metade + 85000
    ax.annotate("", (xn, y + 62000), (xn, y), arrowprops={"arrowstyle": "-|>", "color": TINTA, "linewidth": 0.9,
                                                        "shrinkA": 0, "shrinkB": 0})
    ax.text(xn, y + 66000, "N", ha="center", va="bottom", fontweight="bold")


def halo(largura=2.0):
    """Borda branca em volta da letra, para ela não se misturar com o mapa."""
    return [patheffects.withStroke(linewidth=largura, foreground="white")]
