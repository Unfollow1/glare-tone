"""Nota do traço e cobertura (de `scripts/histerese.py`) e o detector dos candidatos (de `scripts/expoe_estrutura.py`)."""

from __future__ import annotations

import cv2
import numpy as np

from tracos import entradas as E
from tracos.atributos import calcula, media_por_traco
from tracos.realce import realce_gaussiano
from tracos.saliencia import normaliza_percentil, pontua_v2
from xdog import xdog


def cobertura_por_traco(tracos, mascara):
    """`np.array([mascara[t.pontos[:, 0], t.pontos[:, 1]].mean() for t in tracos])`, sem o laço (2026-11-23, versão
    compilada, etapa 5). A média de bool do numpy é a contagem, exata em float64, dividida por n: a mesma conta."""
    if not tracos:
        return np.zeros(0)
    n = np.fromiter((len(t.pontos) for t in tracos), dtype=np.int64, count=len(tracos))
    if n.min() < 1:
        return np.array([mascara[t.pontos[:, 0], t.pontos[:, 1]].mean() for t in tracos])
    pontos = np.concatenate([t.pontos for t in tracos])
    inicio = np.concatenate(([0], np.cumsum(n)[:-1]))
    contagem = np.add.reduceat(mascara[pontos[:, 0], pontos[:, 1]].astype(np.int64), inicio)
    return contagem / n


def nota_dos_tracos(tracos, binaria, foto):
    atrib = calcula(tracos, binaria, foto)
    gx = cv2.Sobel(foto.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(foto.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.boxFilter(np.hypot(gx, gy), -1, (17, 17))
    g = media_por_traco(tracos, grad)    # = np.array([grad[pontos].mean() ...]); C++ desde a etapa 5 (2026-11-23)
    nota = (3 * pontua_v2(atrib) + normaliza_percentil(g)) / 4
    farelo = (atrib["comprimento"] < 6.0) & (atrib["coerencia"] < 0.4)
    return nota, farelo, atrib


PHI, EPS = 25, 0.01


def detecta(rgb):
    return xdog(E.para_cinza(realce_gaussiano(rgb, 2.0, 1.0)), E.SIGMA_XDOG, PHI, epsilon=EPS) < 0.5
