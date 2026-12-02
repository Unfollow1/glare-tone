#!/usr/bin/env python3
"""
glare tone: fotografia → cenário de mangá em preto e branco, com linha, retícula e preto sólido.

Uso:
    python glare_tone.py foto.jpg [pasta_de_saida]

Grava, na pasta de saída (padrão: ao lado da foto), quatro PNGs em 2000 px no maior lado:
    <nome>_final.png      a imagem composta: retícula, coberta pelo preto sólido e pela linha
    <nome>_linha.png      só a linha
    <nome>_tom.png        a retícula com a linha, sem o preto sólido
    <nome>_preto.png      só o preto sólido
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import etapas  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Converte uma fotografia em cenário de mangá.")
    ap.add_argument("foto")
    ap.add_argument("saida", nargs="?")
    a = ap.parse_args()
    foto = Path(a.foto)
    saida = Path(a.saida) if a.saida else foto.parent
    saida.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rgb = etapas.normaliza(Image.open(foto))
    r = etapas.processa(rgb)
    branco_preto = lambda m: Image.fromarray(np.where(m, 0, 255).astype(np.uint8))
    Image.fromarray(r["final"]).save(saida / f"{foto.stem}_final.png")
    Image.fromarray(r["so_tom"]).save(saida / f"{foto.stem}_tom.png")
    branco_preto(r["linha"]).save(saida / f"{foto.stem}_linha.png")
    branco_preto(r["preto"]).save(saida / f"{foto.stem}_preto.png")
    print(f"{foto.name}: {rgb.shape[1]} × {rgb.shape[0]} px, {time.time() - t0:.0f} s → {saida}")


if __name__ == "__main__":
    main()
