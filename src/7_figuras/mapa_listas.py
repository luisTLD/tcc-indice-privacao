"""Mapa das listas de prioridade em 2022: os três municípios de maior privação de cada região intermediária, pelos seis
índices.

Cada índice dá uma lista de 39 municípios (3 em cada uma das 13 regiões). O mapa mostra os que estão nas seis listas, os
que estão na lista dos pesos iguais mas não em todas, e os que só entram na lista de outro método; o número ao lado diz em
quantas das seis listas o município está.
Lê resultados/4_otimizacao/indices.csv e resultados/5_comparacao/concordancia.csv (para conferir as contagens). Grava, em
resultados/7_figuras/, mapa_listas_2022.png, mapa_listas_2022.pdf e mapa_listas.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from config import RES_COMPARACAO, RES_FIGURAS, RES_OTIMIZACAO    # noqa: E402
from estilo import (AZUIS, LETRA, TINTA, contorno_das_regioes, eixo_do_mapa, escala_e_norte, grava, halo,    # noqa: E402
                    malha, nova_figura)
from indices import MUN, tres_piores                   # noqa: E402

ANO, INDICES = 2022, ["iguais", "AHP", "TOPSIS", "BoD", "MaxS", "MaxIR"]
ALTURA = 10.6                                          # cm
TODAS, FICA, ENTRA = "nas seis listas", "na lista dos pesos iguais, mas não nas seis", "só na lista de outros métodos"


def tabela_das_listas():
    """Um município por linha: em quantas listas está, em quais e o grupo do mapa."""
    d = pd.read_csv(RES_OTIMIZACAO / "indices.csv")
    d = d[d.ano == ANO].set_index("cod_ibge")
    listas = {i: tres_piores(d[i]) for i in INDICES}
    t = pd.DataFrame({i: {c: int(c in listas[i]) for c in set().union(*listas.values())} for i in INDICES})
    t.insert(0, "listas", t.sum(axis=1))
    t.insert(0, "grupo", np.select([t.listas == 6, t.iguais == 1], [TODAS, FICA], ENTRA))
    t.insert(0, "regiao", MUN.intermediaria.reindex(t.index))
    t.insert(0, "municipio", MUN.nome.reindex(t.index))
    t = t.rename_axis("cod_ibge").sort_values(["regiao", "listas", "municipio"], ascending=[True, False, True])
    assert (t[INDICES].sum() == 39).all()
    publicado = pd.read_csv(RES_COMPARACAO / "concordancia.csv").query("ano == @ANO and indice_a == 'iguais'").set_index("indice_b")
    for i in INDICES[1:]:                              # em comum com os pesos iguais: os mesmos de concordancia.csv
        assert (t[i] & t.iguais).sum() == publicado.tres_piores_em_comum_de_39[i], i
    return t


def poe_numeros(ax, t, geo, regioes):
    """O número de listas ao lado de cada município que não está nas seis. Nenhum número cobre outro, nem um município
    marcado. Entre as posições livres, fica a mais próxima em que o município marcado mais perto é o próprio, de preferência
    sem tocar a divisa das regiões; se não houver, o número vai mais longe e ganha uma linha até o município."""
    pt = (ax.get_xlim()[1] - ax.get_xlim()[0]) / (ax.figure.get_figwidth() * 72)          # metros em 1 pt da figura
    meio_l, meio_a = 0.30 * LETRA * pt, 0.40 * LETRA * pt                  # metade da largura e da altura de um algarismo
    marcados, divisas, ocupado = geo.geometry.reindex(t.index), regioes.boundary.union_all(), []
    for cod in t.index[t.listas < 6]:
        forma = marcados[cod]
        c, opcoes = forma.representative_point(), []
        vizinhos = marcados[marcados.distance(forma) < 8 * LETRA * pt].drop(cod)           # os que podem confundir
        for afasta in np.arange(0.7, 3.6, 0.2) * LETRA * pt:               # do contorno do município para fora
            anel = forma.convex_hull.buffer(afasta).exterior
            for parte in np.arange(0, 1, 1 / 36):
                p = anel.interpolate(parte, normalized=True)
                caixa = box(p.x - meio_l, p.y - meio_a, p.x + meio_l, p.y + meio_a)
                if caixa.intersects(forma) or vizinhos.intersects(caixa).any() or any(caixa.intersects(o) for o in ocupado):
                    continue
                duvida = vizinhos.distance(caixa).min() < 1.6 * forma.distance(caixa)      # de quem é o número?
                opcoes.append((duvida, caixa.intersects(divisas), afasta, p, caixa))
            if any(not duvida and not toca for duvida, toca, *_ in opcoes):
                break                                                      # mais longe não fica melhor
        assert opcoes, t.municipio[cod]
        com_linha, _, _, p, caixa = min(opcoes, key=lambda o: o[:3])
        ocupado.append(caixa.buffer(0.15 * LETRA * pt))
        if com_linha:
            ax.plot([c.x, p.x], [c.y, p.y], color=TINTA, linewidth=0.6, zorder=6)
        ax.text(p.x, p.y, str(t.listas[cod]), ha="center", va="center_baseline", zorder=7, path_effects=halo(2.0))


if __name__ == "__main__":
    t = tabela_das_listas()
    geo, regioes = malha()
    fig = nova_figura(ALTURA)
    ax = eixo_do_mapa(fig, regioes)
    geo.plot(ax=ax, color="#f4f4f4", edgecolor="#d0d0d0", linewidth=0.15, zorder=1, aspect=None)
    contorno_das_regioes(ax, regioes)
    aspecto = {TODAS: {"facecolor": AZUIS[3], "edgecolor": TINTA}, FICA: {"facecolor": AZUIS[1], "edgecolor": TINTA},
               ENTRA: {"facecolor": "white", "edgecolor": TINTA, "hatch": "//////"}}
    for grupo, a in aspecto.items():
        geo.loc[t.index[t.grupo == grupo]].plot(ax=ax, **a, linewidth=0.5, zorder=5, aspect=None)
    poe_numeros(ax, t, geo, regioes)

    n = t.grupo.value_counts()
    textos = {TODAS: f"{n[TODAS]} estão nas seis listas", FICA: f"{n[FICA]} estão na lista dos pesos\niguais, mas não em todas",
              ENTRA: f"{n[ENTRA]} estão só na lista\nde outros métodos"}
    ax.legend(handles=[Patch(**aspecto[g], linewidth=0.5, label=textos[g]) for g in aspecto],
              title="Os três municípios de maior\nprivação de cada região,\nem cada um dos seis índices", loc="upper left",
              frameon=False, bbox_to_anchor=(0.005, 0.985), borderaxespad=0, handlelength=2.2, handleheight=1.5,
              alignment="left", labelspacing=0.8)
    ax.text(0.0125, 0.615, "Número no mapa: em quantas\ndas seis listas o município está", transform=ax.transAxes, va="top")
    x0, x1, y0 = *ax.get_xlim(), ax.get_ylim()[0]
    escala_e_norte(ax, x0 + 0.02 * (x1 - x0), y0 + 12000)
    grava(fig, "mapa_listas_2022")
    t.to_csv(RES_FIGURAS / "mapa_listas.csv")
    print(pd.crosstab(t.grupo, t.listas).to_string())
