"""Mapa do índice de privação por município em 2022.

Índice de pesos iguais, Censo 2022, em 5 classes de quantis (cerca de 171 municípios por classe), da menor privação
(claro) para a maior (escuro), numa só cor, com o contorno das 13 regiões intermediárias e o nome das duas que concentram a
classe de maior privação.
Lê resultados/4_otimizacao/indices.csv e a malha dados/tratados/municipios_mg.gpkg. Grava, em resultados/7_figuras/,
mapa_indice_2022.png, mapa_indice_2022.pdf e mapa_classes.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from shapely.geometry import Point

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import RES_FIGURAS, RES_OTIMIZACAO         # noqa: E402
from estilo import (AZUIS, LINHA, TINTA, contorno_das_regioes, eixo_do_mapa, escala_e_norte, grava, halo,    # noqa: E402
                    malha, nova_figura)
from indices import br                                 # noqa: E402

INDICE, ANO, CLASSES = "iguais", 2022, 5
ALTURA = 10.6                                          # cm

if __name__ == "__main__":
    d = pd.read_csv(RES_OTIMIZACAO / "indices.csv")
    d = d[d.ano == ANO].set_index("cod_ibge")
    geo, regioes = malha()
    assert set(geo.index) == set(d.index)
    geo["v"] = d[INDICE].reindex(geo.index)
    cortes = np.quantile(geo.v, np.linspace(0, 1, CLASSES + 1))
    geo["classe"] = np.clip(np.searchsorted(cortes, geo.v, side="right") - 1, 0, CLASSES - 1)
    n = geo.classe.value_counts().sort_index()
    assert len(n) == CLASSES and n.min() >= 165 and n.max() <= 177   # quintis: cerca de 171 em cada

    fig = nova_figura(ALTURA)
    ax = eixo_do_mapa(fig, regioes)
    geo.plot(ax=ax, color=[AZUIS[c] for c in geo.classe], edgecolor="white", linewidth=0.2, zorder=2, aspect=None)
    contorno_das_regioes(ax, regioes)

    # nomes fora do mapa, com uma linha até a região
    for nome, texto, ponta in (("Montes Claros", (0.535, 0.965), (0.585, 0.885)), ("Teófilo Otoni", (0.985, 0.90), (0.925, 0.80))):
        x, y = ax.transData.inverted().transform(ax.transAxes.transform(ponta))
        assert geo.intermediaria[geo.contains(Point(x, y))].tolist() == [nome]          # a linha termina na região certa
        ax.annotate(f"Região de\n{nome}", ponta, texto, "axes fraction", "axes fraction", ha="right", va="center", zorder=6,
                    arrowprops={"arrowstyle": "-", "color": TINTA, "linewidth": 0.8, "shrinkA": 2, "shrinkB": 0,
                                "path_effects": halo(2.4)})

    rotulos = [f"{br(cortes[i])} a {br(cortes[i + 1])}" for i in range(CLASSES)]
    legenda = ax.legend(handles=[Patch(facecolor=c, edgecolor=LINHA, linewidth=0.4, label=r) for c, r in zip(AZUIS, rotulos)],
                        title="Índice de privação\n(de 0 a 100; maior = pior)", loc="upper left", bbox_to_anchor=(0.005, 0.985),
                        frameon=False, borderaxespad=0, handlelength=2.2, handleheight=1.1, alignment="left")
    legenda.set_zorder(6)
    x0, x1, y0 = *ax.get_xlim(), ax.get_ylim()[0]
    escala_e_norte(ax, x0 + 0.02 * (x1 - x0), y0 + 12000)
    grava(fig, "mapa_indice_2022")
    pd.DataFrame({"classe": range(1, CLASSES + 1), "de": cortes[:-1], "ate": cortes[1:], "municipios": n.to_numpy()}
                 ).to_csv(RES_FIGURAS / "mapa_classes.csv", index=False)
    print(pd.read_csv(RES_FIGURAS / "mapa_classes.csv").round(2).to_string(index=False))
