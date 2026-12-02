"""Forma de uma mancha escura (de `scripts/livre/preto.py`)."""

from __future__ import annotations

import cv2
import numpy as np


def forma(mask, r_fecha=4, esp_max=8.0):
    """
    (solidez, retangularidade, faixa_reta) da região.

    Solidez e retangularidade (área / retângulo girado mínimo) são medidas depois de um fechamento
    de r_fecha px, que preenche as reentrâncias finas que a linha interna faz numa vidraça (cortina,
    reflexo). Faixa reta: espessura 2·área/perímetro ≤ esp_max, alongada, e eixo principal reto
    (largura efetiva pela PCA ≤ 1,5·espessura + 1,5% do comprimento). É o caso do meio-fio e da
    sombra sob a cornija; a faixa curva (lado de sombra de um arco) não passa.
    """
    m = np.pad(mask.astype(np.uint8), r_fecha + 1)
    cont, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cont:
        return 0.0, 0.0, False
    a = float(m.sum())
    espessura = 2 * a / max(sum(cv2.arcLength(c, True) for c in cont), 1.0)
    y, x = np.nonzero(m)
    faixa = False
    if espessura <= esp_max and len(y) >= 10:
        ev = np.sort(np.linalg.eigvalsh(np.cov(np.vstack([y, x]).astype(np.float64))))
        largura, compr = np.sqrt(12 * max(ev[0], 0)), np.sqrt(12 * ev[1])
        faixa = compr >= 8 * espessura and largura <= 1.5 * espessura + 0.015 * compr
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_fecha + 1, 2 * r_fecha + 1))
    mf = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    cont, _ = cv2.findContours(mf, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cont, key=cv2.contourArea)
    af = float(mf.sum())
    a_casco = cv2.contourArea(cv2.convexHull(c))
    (_, _), (w, h), _ = cv2.minAreaRect(c)
    return af / max(a_casco, 1.0), af / max((w + 1) * (h + 1), 1.0), faixa
