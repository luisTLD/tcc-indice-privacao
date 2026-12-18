"""Os arquivos de dados/brutos/ são os do MANIFESTO.csv: mesmo tamanho e mesmo SHA-256. Os endereços são os do código, e
o rodar_tudo.py avisa, antes de começar, quais arquivos faltam.

Os brutos não vão todos para o repositório público. O teste confere os que existirem e avisa quantos faltam.
"""
import hashlib
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from config import APOIO, BRUTOS
from rodar_tudo import ETAPAS, aviso_dos_brutos, brutos_que_faltam, escolhe_passos

MANIFESTO = BRUTOS / "MANIFESTO.csv"


def sha256(arquivo):
    h = hashlib.sha256()
    with open(arquivo, "rb") as f:
        while pedaco := f.read(1 << 20):
            h.update(pedaco)
    return h.hexdigest()


@unittest.skipUnless(MANIFESTO.exists(), "sem dados/brutos/MANIFESTO.csv: os brutos não foram conferidos")
class Brutos(unittest.TestCase):
    def test_sha256(self):
        manifesto = pd.read_csv(MANIFESTO)
        self.assertFalse(manifesto.arquivo.duplicated().any())
        faltam = []
        for m in manifesto.itertuples():
            arquivo = BRUTOS / m.arquivo
            if not arquivo.exists():
                faltam.append(m.arquivo)
                continue
            with self.subTest(arquivo=m.arquivo):
                self.assertEqual(arquivo.stat().st_size, m.tamanho_bytes)
                self.assertEqual(sha256(arquivo), m.sha256)
        if faltam:
            aviso = (f"{len(manifesto) - len(faltam)} brutos conferidos; faltam {len(faltam)} dos {len(manifesto)} do "
                     f"MANIFESTO.csv, entre eles {faltam[0]}")
            print("AVISO:", aviso, file=sys.stderr)
            self.skipTest(aviso)

    def test_nenhum_arquivo_fora_do_manifesto(self):
        na_pasta = {p.relative_to(BRUTOS).as_posix() for p in BRUTOS.rglob("*") if p.is_file() and p != MANIFESTO}
        self.assertEqual(na_pasta - set(pd.read_csv(MANIFESTO).arquivo), set())

    def test_enderecos(self):
        """O endereço de cada tabela do SIDRA é o que o código pede (o nome do arquivo termina com o MD5 do endereço), e o
        da luz noturna é o do arquivo da versão 10.1."""
        url = pd.read_csv(MANIFESTO, keep_default_na=False).set_index("arquivo").url
        for arquivo, endereco in url[url.index.str.startswith("sidra_mg/")].items():
            with self.subTest(arquivo=arquivo):
                self.assertEqual(arquivo[-15:-5], hashlib.md5(endereco.encode()).hexdigest()[:10])
        luz = pd.read_csv(APOIO / "luz_noturna_arquivos.csv", dtype=str)
        self.assertEqual(set(luz.versao_dataset), {"10.1"})
        for z in luz.itertuples():
            endereco = url[f"luz_noturna_chen_v2/chen_v2_{z.ano}_mg.tif"]
            self.assertEqual(endereco.rsplit("/", 1)[1], z.id_arquivo)

    def test_rodar_tudo_avisa_o_que_falta(self):
        """Numa pasta só com o MANIFESTO.csv: o censo pede 44 arquivos (30 do SIDRA, 10 do Ipeadata e 4 do IBGE), o satélite
        os outros 32 (4 com conta no Earth Engine), e os índices, nenhum. Com um arquivo no lugar, falta um a menos."""
        with tempfile.TemporaryDirectory() as pasta:
            pasta = Path(pasta)
            shutil.copy(MANIFESTO, pasta)
            faltam = {etapa: brutos_que_faltam(escolhe_passos(so=etapa), pasta) for etapa in ETAPAS}
            self.assertEqual({e: len(f) for e, f in faltam.items() if f}, {"censo": 44, "satelite": 32})

            aviso = aviso_dos_brutos(faltam["censo"])
            self.assertIn("baixa_brutos.py --so ibge_cidades,ibge_localidades,ibge_malhas,ipeadata,sidra_mg\n", aviso)
            self.assertNotIn("Earth Engine", aviso)
            self.assertIn("4 deles vêm do Google Earth Engine", aviso_dos_brutos(faltam["satelite"]))

            um = pasta / faltam["censo"][0]["arquivo"]
            um.parent.mkdir()
            um.touch()
            self.assertEqual(len(brutos_que_faltam(escolhe_passos(so="censo"), pasta)), 43)
            self.assertEqual(len(brutos_que_faltam(escolhe_passos(de="indicadores.py"), pasta)), 41 + 32)
            self.assertEqual(brutos_que_faltam(escolhe_passos(de="painel.py"), pasta), [])


if __name__ == "__main__":
    unittest.main()
