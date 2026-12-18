"""Busca de literatura (src/comum/busca_literatura.py): o programa monta os mesmos pedidos registrados. Nada é pedido à internet."""
import csv
import unittest
from urllib.parse import parse_qs, urlsplit

import busca_literatura as busca
from config import LITERATURA


def filtro(endereco):
    return parse_qs(urlsplit(endereco).query)["filter"][0]


class Pedidos(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(LITERATURA / "busca_consultas.csv", encoding="utf-8-sig", newline="") as f:
            cls.registro = list(csv.DictReader(f))

    def test_as_mesmas_40_consultas(self):
        self.assertEqual(len(busca.CONSULTAS), 40)
        self.assertEqual(set(busca.CONSULTAS), {r["codigo"] for r in self.registro})

    def test_cada_pedido_registrado_sai_igual(self):
        for r in self.registro:
            with self.subTest(consulta=r["codigo"], de=r["de"], ate=r["ate"]):
                self.assertEqual(filtro(busca.endereco(r["codigo"], r["de"], r["ate"], 1, "id")), filtro(r["endereco"]))


if __name__ == "__main__":
    unittest.main()
