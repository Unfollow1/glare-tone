"""Retícula, céu, classes por pixel e preto sólido (de `scripts/livre/tom_preto.py`)."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

from preto import forma


DEFAULTS = dict(
    expo_percentile=90,
    t_white=0.62, t_light=0.45, t_mid=0.28,   # luminância já dividida pela exposição
    densities=(0.12, 0.28, 0.50), period=7.0, angle=45.0,
    median=9,
    levels=(0.30, 0.25, 0.20, 0.15),          # árvore de componentes, do frouxo ao estrito
    black_lum=0.20, black_frac=0.70,          # objeto majoritariamente abaixo de black_lum
    area_min=60, area_max=0.03,               # px; fração da imagem
    sigma_surround=25.0, contrast=0.08,
    solidity_min=0.75, rect_min=0.60, exg_canopy=0.04,
    thin_halfwidth=4.5, thin_area_min=700,    # risco fino e curto não vira preto (fica no tom)
    r_grow=2,
)


WHITE, LIGHT, MID, DENSE = range(4)


def screen(shape, density, period, angle):
    """Pontos circulares em grade girada; `density` é a fração de área em tinta (≤ 0,78)."""
    h, w = shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    t = np.deg2rad(angle)
    u = (x * np.cos(t) + y * np.sin(t)) / period
    v = (-x * np.sin(t) + y * np.cos(t)) / period
    return np.hypot(u - np.floor(u) - 0.5, v - np.floor(v) - 0.5) < np.sqrt(density / np.pi)


def sky_mask(bgr, lum):
    """Componentes claras e azuladas que tocam a borda de cima e somam ao menos 1% da imagem."""
    f = bgr.astype(np.float32)
    blue = (f[..., 0] - f[..., 2]) / np.maximum(f.sum(2), 1.0) > 0.03
    lab, n = ndi.label((lum > 0.30) & blue)
    if n == 0:
        return np.zeros(lum.shape, bool)
    top = np.unique(lab[0])
    area = np.bincount(lab.ravel(), minlength=n + 1)
    keep = np.zeros(n + 1, bool)
    keep[top] = True
    keep[0] = False
    keep &= area >= 0.01 * lum.size
    return keep[lab]


def tone_levels(bgr, lum, p):
    """Classe de tom por pixel, sem preto."""
    exposure = max(np.percentile(lum, p["expo_percentile"]), 1e-3)
    norm = np.clip(lum / exposure, 0, 1)
    level = np.full(lum.shape, DENSE, np.uint8)
    level[norm >= p["t_mid"]] = MID
    level[norm >= p["t_light"]] = LIGHT
    level[norm >= p["t_white"]] = WHITE
    level[sky_mask(bgr, lum)] = WHITE
    return cv2.medianBlur(level, p["median"])


def black_objects(lum, exg, p):
    """Máscara de preto: cada objeto escolhido entra inteiro; devolve também a contagem."""
    surround = cv2.GaussianBlur(lum, (0, 0), p["sigma_surround"])
    open3 = np.ones((3, 3), np.uint8)
    max_area = p["area_max"] * lum.size
    chosen = np.zeros(lum.shape, bool)
    available = np.ones(lum.shape, bool)
    count = 0
    for t in p["levels"]:
        mask = cv2.morphologyEx(((lum < t) & available).astype(np.uint8), cv2.MORPH_OPEN, open3) > 0
        lab, n = ndi.label(mask)
        if n == 0:
            continue
        boxes = ndi.find_objects(lab)
        for i, sl in enumerate(boxes, start=1):
            comp = lab[sl] == i
            area = comp.sum()
            if not p["area_min"] <= area <= max_area:
                continue
            if area < p["thin_area_min"] and ndi.distance_transform_edt(np.pad(comp, 1)).max() < p["thin_halfwidth"]:
                continue
            values = lum[sl][comp]
            if (values < p["black_lum"]).mean() < p["black_frac"]:
                continue
            if surround[sl][comp].mean() - values.mean() < p["contrast"]:
                continue
            solidity, rect, strip = forma(comp)
            canopy = exg[sl][comp].mean() >= p["exg_canopy"]
            if not (solidity >= p["solidity_min"] or rect >= p["rect_min"] or strip or canopy):
                continue
            chosen[sl] |= comp
            available[sl] &= ~comp
            count += 1
    return chosen, count


def compose(line, ink):
    return np.where(line | ink, 0, 255).astype(np.uint8)
