"""Linha do FDoG (Seção 4.3; de `scripts/livre/linha_fdog.py`)."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from fluxo import amostra, direcoes, dog_transversal, integra_fluxo, tensor


PADRAO = dict(
    sigma_pre=0.5, sigma_int=2.0,       # tensor de estrutura (direção da borda)
    sigma_c=1.4, k_dog=1.6, tau=0.99,   # DoG transversal
    sigma_m=6.0,                        # integração ao longo da tangente
    sigma_w=10.0, k=0.75,               # limiar local = k × RMS(DoG transversal)
    t_min=0.003, t_max=0.02,
    frac_lo=0.25,                       # histerese: continuação
    lmin=10, lforte=20, s_min=1.5,      # farelo
    janela=31, d0=0.03, d1=0.08,        # densidade de linha para o peso
    a_esparso=0.4, a_denso=0.75,        # largura (fração do pico)
    rmax=2.5,
)


def lstar(bgr):
    rgb = bgr[:, :, ::-1].astype(np.float32) / 255
    return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2Lab)[..., 0] / 100.0


def histerese_px(forte, fraco):
    rot, n = ndi.label(fraco, structure=np.ones((3, 3)))
    tem = np.zeros(n + 1, bool)
    tem[np.unique(rot[forte & fraco])] = True
    tem[0] = False
    return tem[rot]


def tira_farelo(banda, h, t, lmin, lforte, s_min):
    rot, n = ndi.label(banda, structure=np.ones((3, 3)))
    if n == 0:
        return banda
    esq = skeletonize(banda)
    comp = np.bincount(rot[esq], minlength=n + 1)
    razao = np.clip(-h / np.maximum(t, 1e-6), 0, 10)
    area = np.maximum(np.bincount(rot.ravel(), minlength=n + 1), 1)
    forca = np.bincount(rot.ravel(), weights=razao.ravel(), minlength=n + 1) / area
    ok = (comp >= lforte) | ((comp >= lmin) & (forca >= s_min))
    ok[0] = False
    return ok[rot]


def crista(h, gxu, gyu):
    hh, ww = h.shape
    x, y = np.meshgrid(np.arange(ww, dtype=np.float32), np.arange(hh, dtype=np.float32))
    return (h <= amostra(h, x + gxu, y + gyu)) & (h <= amostra(h, x - gxu, y - gyu))


def extrai_linha(bgr, p=None, devolve_mapas=False):
    """Tinta (bool) a partir da foto BGR uint8."""
    p = dict(PADRAO, **(p or {}))
    cinza_luma = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    l = lstar(bgr)
    # direção: tensor da luminância (como nas variantes medidas); resposta: sobre L*
    gxu, gyu, tx, ty, aniso, _ = direcoes(*tensor(l, p["sigma_pre"], p["sigma_int"]))
    d = dog_transversal(l, gxu, gyu, p["sigma_c"], p["k_dog"], p["tau"])
    h = integra_fluxo(d, tx, ty, p["sigma_m"])
    rms = np.sqrt(cv2.GaussianBlur(d * d, (0, 0), p["sigma_w"]))
    t = np.clip(p["k"] * rms, p["t_min"], p["t_max"])
    banda_bruta = histerese_px(h < -t, h < -t * p["frac_lo"])
    banda = tira_farelo(banda_bruta, h, t, p["lmin"], p["lforte"], p["s_min"])
    # direções da crista pelo tensor da luminância comum, como em explora.campo
    g2x, g2y, *_ = direcoes(*tensor(cinza_luma, p["sigma_pre"], p["sigma_int"]))
    cr = crista(h, g2x, g2y) & banda
    dens = cv2.boxFilter(skeletonize(banda).astype(np.float32), -1, (p["janela"], p["janela"]))
    u = np.clip((dens - p["d0"]) / (p["d1"] - p["d0"]), 0, 1)
    alfa = p["a_esparso"] + (p["a_denso"] - p["a_esparso"]) * u
    dist, (iy, ix) = ndi.distance_transform_edt(~cr, return_indices=True)
    tinta = banda & (dist <= p["rmax"]) & (h <= alfa[iy, ix] * h[iy, ix])
    if devolve_mapas:
        return tinta, {"h": h, "t": t, "banda": banda, "banda_bruta": banda_bruta,
                       "tangente": (tx, ty), "aniso": aniso}
    return tinta
