"""Tom por região, mínimo de branco, textura densa e ilhas (Seção 5.2; de `scripts/livre/tom_regiao.py`)."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import graph
from skimage.feature import canny
from skimage.segmentation import slic

import tom_preto as T
from segmentacao import felzenszwalb


WHITE, LIGHT, MID, DENSE, BLACK = 0, 1, 2, 3, 4


GRAYS = np.array([255, 205, 150, 90, 0], np.uint8)


DEFAULTS = dict(T.DEFAULTS)


DEFAULTS.update(
    seg="felz_linha",                 # felz | felz_linha | hibrido | slic_rag | pixel (= decisão por pixel de
                                      # tom_preto); hibrido = felz_linha com as bordas fortes de luz também como
                                      # barreira (2026-11-15, rodada 2: sombra projetada fica, rampa suave não)
    felz_scale=3000.0, felz_sigma=0.5, felz_min=400,   # escala escolhida na varredura de 2026-11-15
    linha_peso=1.0,                   # peso do canal da linha (cor em [0, 1])
    borda_frac=0.5,                   # híbrido: limiar alto do Canny = borda_frac × mediana do gradiente sobre a
                                      # linha (a mesma referência da medida de fronteira orgânica)
    borda_baixa=0.5,                  # limiar baixo da histerese, em fração do alto
    borda_sigma=1.0, borda_peso=1.0,
    slic_n=4000, slic_comp=10.0, rag_limiar=0.06,
    piso_branco=0.0,                  # 0 = desligado
    ilha_min=1500,                    # px; 0 = desligado
    tex_limiar=0.015,                 # 0 = desligado; região com energia de alta frequência ≥ isso
                                      # (|lum − G_σ3(lum)| médio, longe da linha) mantém o tom por pixel
)


# Automático congelado (2026-11-15; rodada 3 e plano aprovado pelo autor): híbrido + piso de branco de 45%.
# Provisório até a parte a da rodada 4 (por pixel × híbrido nas cenas da região); ver diário.
CONGELADO = dict(seg="hibrido", ilha_min=400, piso_branco=0.45)


def norm_gradient(lum):
    """Luminância normalizada pela exposição (percentil 90) e módulo do gradiente dela suavizada (σ 1)."""
    exposure = max(np.percentile(lum, 90), 1e-3)
    norm = np.clip(lum / exposure, 0, 1)
    gy, gx = np.gradient(cv2.GaussianBlur(norm, (0, 0), 1.0))
    return norm, np.hypot(gx, gy)


def strong_edges(lum, line, p):
    """
    Borda forte de luz (Canny 1986) na foto abstraída. Limiar alto = borda_frac × mediana do gradiente sobre a
    linha, a referência da medida de fronteira orgânica: sombra projetada com degrau de luz passa, rampa suave
    de iluminação não. O Sobel do `canny` do scikit-image mede 8× a diferença central de `np.gradient`.
    """
    norm, grad = norm_gradient(lum)
    tau = p["borda_frac"] * (float(np.median(grad[line])) if line.any() else float(grad.mean()))
    return canny(norm, sigma=p["borda_sigma"], low_threshold=8 * tau * p["borda_baixa"], high_threshold=8 * tau)


def segment(abs_bgr, line, p):
    rgb = cv2.cvtColor(abs_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    barrier = line
    if p["seg"] in ("felz", "felz_linha", "hibrido"):
        img = rgb
        if p["seg"] in ("felz_linha", "hibrido") and p["linha_peso"] > 0:
            img = np.dstack([rgb, line.astype(np.float32) * p["linha_peso"]])
        if p["seg"] == "hibrido":
            edges = strong_edges(cv2.cvtColor(abs_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255, line, p)
            img = np.dstack([img, edges.astype(np.float32) * p["borda_peso"]])
            barrier = line | edges
        # o aviso do scikit-image para mais de 3 canais fica calado dentro de segmentacao.felzenszwalb
        lab = felzenszwalb(img, scale=p["felz_scale"], sigma=p["felz_sigma"], min_size=int(p["felz_min"]))
    elif p["seg"] == "slic_rag":
        sp = slic(rgb, n_segments=int(p["slic_n"]), compactness=p["slic_comp"], start_label=0, channel_axis=-1)
        g = graph.rag_mean_color(rgb, sp)
        lab = graph.merge_hierarchical(sp, g, thresh=p["rag_limiar"], rag_copy=False, in_place_merge=True,
                                       merge_func=_merge_mean_color, weight_func=_weight_mean_color)
    else:
        raise ValueError(p["seg"])
    # pixels de linha (e de borda, no híbrido) formam segmentos finos próprios: passam ao segmento vizinho mais
    # próximo, para que o clique na interface sobre um traço selecione a superfície ao lado
    if barrier.any():
        _, (iy, ix) = ndi.distance_transform_edt(barrier, return_indices=True)
        lab = lab[iy, ix]
    _, lab = np.unique(lab, return_inverse=True)
    return lab.reshape(line.shape).astype(np.int32)


def _weight_mean_color(g, src, dst, n):
    return {"weight": float(np.linalg.norm(g.nodes[dst]["mean color"] - g.nodes[n]["mean color"]))}


def _merge_mean_color(g, src, dst):
    g.nodes[dst]["total color"] += g.nodes[src]["total color"]
    g.nodes[dst]["pixel count"] += g.nodes[src]["pixel count"]
    g.nodes[dst]["mean color"] = g.nodes[dst]["total color"] / g.nodes[dst]["pixel count"]


def classify(norm, t_mid, t_light, t_white):
    c = np.full(norm.shape, DENSE, np.uint8)
    c[norm >= t_mid] = MID
    c[norm >= t_light] = LIGHT
    c[norm >= t_white] = WHITE
    return c


def region_classes(lab, lum, sky, black, p, k_fixed=None):
    """Classe de tom por pixel (0–3), decidida por região, e o fator de exposição usado."""
    n = lab.max() + 1
    exposure = max(np.percentile(lum, p["expo_percentile"]), 1e-3)
    area = np.bincount(lab.ravel(), minlength=n).astype(np.float64)
    mean_lum = np.bincount(lab.ravel(), weights=lum.ravel(), minlength=n) / np.maximum(area, 1)
    sky_frac = np.bincount(lab.ravel(), weights=sky.ravel(), minlength=n) / np.maximum(area, 1)
    free = np.bincount(lab.ravel(), weights=(~black).ravel(), minlength=n)       # área fora do preto

    def classes_for(k):
        c = classify(np.clip(mean_lum / (exposure * k), 0, 1), p["t_mid"], p["t_light"], p["t_white"])
        c[sky_frac > 0.5] = WHITE
        c[(mean_lum < p["black_lum"]) & (c != DENSE)] = DENSE                     # reserva, por região
        return c

    if k_fixed is not None:
        return classes_for(k_fixed)[lab], k_fixed
    k = 1.0
    c = classes_for(k)
    if p["piso_branco"] > 0:
        white = lambda cc: free[cc == WHITE].sum() / max(free.sum(), 1)
        if white(c) < p["piso_branco"]:
            lo, hi = 0.25, 1.0                                                     # k menor = exposição maior
            for _ in range(20):
                mid = (lo + hi) / 2
                if white(classes_for(mid)) >= p["piso_branco"]:
                    lo = mid
                else:
                    hi = mid
            k = lo
            c = classes_for(k)
    return c[lab], k


def pixel_classes(abs_bgr, lum, p, black, k_fixed=None):
    """A decisão por pixel de `tom_preto.py`, com a reserva e o mesmo piso de branco, para comparação."""
    def levels(k):
        q = dict(p, t_mid=p["t_mid"] * k, t_light=p["t_light"] * k, t_white=p["t_white"] * k)
        level = T.tone_levels(abs_bgr, lum, q)
        level[(lum < p["black_lum"]) & (level != T.DENSE)] = T.DENSE
        return level.astype(np.uint8)

    if k_fixed is not None:
        return levels(k_fixed), k_fixed
    white = lambda lv: (lv[~black] == WHITE).mean()
    level, k = levels(1.0), 1.0
    if p["piso_branco"] > 0 and white(level) < p["piso_branco"]:
        lo, hi = 0.25, 1.0
        for _ in range(14):
            mid = (lo + hi) / 2
            if white(levels(mid)) >= p["piso_branco"]:
                lo = mid
            else:
                hi = mid
        k = lo
        level = levels(k)
    return level, k


def textured_regions(lab, lum, line, p):
    """Região texturizada (água, folhagem, tijolo): energia de alta frequência média ≥ tex_limiar."""
    n = lab.max() + 1
    hf = np.abs(lum - cv2.GaussianBlur(lum, (0, 0), 3.0))
    far = ndi.distance_transform_edt(~line) > 3
    cnt = np.bincount(lab.ravel(), weights=far.ravel(), minlength=n)
    tot = np.bincount(lab.ravel(), weights=(hf * far).ravel(), minlength=n)
    return (tot / np.maximum(cnt, 1)) >= p["tex_limiar"]


def merge_islands(cls, min_area, black):
    """Componente de uma classe de tom menor que min_area herda a classe vizinha mais frequente."""
    out = cls.copy()
    k3 = np.ones((3, 3), np.uint8)
    for c in range(4):
        lab, n = ndi.label((out == c) & ~black)
        if n == 0:
            continue
        area = np.bincount(lab.ravel(), minlength=n + 1)
        small = np.flatnonzero(area < min_area)
        small = small[small > 0]
        boxes = ndi.find_objects(lab)
        for i in small:
            sl = boxes[i - 1]
            sl = tuple(slice(max(s.start - 2, 0), s.stop + 2) for s in sl)
            comp = lab[sl] == i
            ring = (cv2.dilate(comp.astype(np.uint8), k3) > 0) & ~comp & ~black[sl]
            if not ring.any():
                continue
            neigh = out[sl][ring]
            out[sl][comp] = np.bincount(neigh, minlength=4).argmax()
    return out


def tone_classes(p, abs_bgr, lum, line, sky, black, lab=None, lab0=None, textured=None):
    """
    Classes de tom (0–3) e exposição k no modo `p["seg"]`. Rótulos (`lab`; `lab0` = segmentação base, que no
    híbrido decide a textura pela superfície inteira) e a máscara de textura já calculados podem ser passados:
    a interface recalcula o piso de branco sem refazer a segmentação. Devolve (classes, k, lab, lab0, textura).
    """
    if p["seg"] == "pixel":
        cls, k = pixel_classes(abs_bgr, lum, p, black)
    else:
        if lab is None:
            lab = segment(abs_bgr, line, p)
        cls, k = region_classes(lab, lum, sky, black, p)
        if p["tex_limiar"] > 0:
            if textured is None:
                if p["seg"] == "hibrido":
                    # as bordas picotam a superfície texturizada em regiões pequenas, onde a energia de alta
                    # frequência longe da linha não se mede bem (muralha da 13): a textura é decidida na
                    # segmentação base, como no tom por região
                    if lab0 is None:
                        lab0 = segment(abs_bgr, line, dict(p, seg="felz_linha"))
                    textured = textured_regions(lab0, lum, line, p)[lab0]
                else:
                    textured = textured_regions(lab, lum, line, p)[lab]
            if textured.any():
                pix, _ = pixel_classes(abs_bgr, lum, p, black, k_fixed=k)
                cls = np.where(textured, pix, cls)
    if p["ilha_min"] > 0:
        cls = merge_islands(cls, int(p["ilha_min"]), black)
    return cls, k, lab, lab0, textured
