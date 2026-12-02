"""Pós-processamento da linha: prolongamento e céu (de `scripts/livre/linha_pos.py`)."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

import tom_preto as T
from tracos.grafo import extrai_tracos


PADRAO = dict(
    L_ext=60.0, trecho_ext=40, desvio_ext=1.5,  # traço prolongável; trecho final reto: desvio máx. à reta (px)
    ext_max=300,                       # px
    frac_grad=0.5, grad_min=0.01,      # evidência de borda: fração do gradiente do trecho final; mínimo absoluto
    busca_normal=2,                    # px para cada lado ao procurar o gradiente
    falha_max=6,                       # px seguidos sem borda encerram o prolongamento
    degrau_min=0.025, degrau_dist=4,   # degrau de luminância entre os dois lados (a ±4 px): borda, não listra
    feixe_faixa=(4, 12), feixe_max=0.5,  # linhas paralelas dos dois lados em mais de metade do caminho: feixe
    apoio_encontro=0.80, apoio_livre=0.90, ext_min_livre=40,   # livre = termina sem encontrar linha
    largura_ext=2,                     # px
    ceu=True, ceu_erosao=6, ceu_frac=0.90,
)


def line_fit(points):
    """(centro, direção unitária, t_min, t_max) da reta de mínimos quadrados de uma sequência (y, x)."""
    p = points.astype(np.float64)
    c = p.mean(0)
    _, _, vt = np.linalg.svd(p - c, full_matrices=False)
    d = vt[0]
    t = (p - c) @ d
    return c, d, t.min(), t.max()


def normal_gradient(gy, gx, pts, n, reach):
    """|gradiente · n| máximo e o sinal correspondente, procurando a ±reach px ao longo de n."""
    h, w = gy.shape
    best = np.zeros(len(pts))
    sign = np.zeros(len(pts))
    for o in range(-reach, reach + 1):
        q = np.rint(pts + o * n).astype(int)
        q[:, 0] = q[:, 0].clip(0, h - 1)
        q[:, 1] = q[:, 1].clip(0, w - 1)
        g = gy[q[:, 0], q[:, 1]] * n[0] + gx[q[:, 0], q[:, 1]] * n[1]
        better = np.abs(g) > best
        best[better] = np.abs(g[better])
        sign[better] = np.sign(g[better])
    return best, sign


def side_step(img, pts, n, dist):
    """Luminância a +dist px menos a −dist px ao longo da normal, em cada ponto."""
    h, w = img.shape
    def at(q):
        q = np.rint(q).astype(int)
        return img[q[:, 0].clip(0, h - 1), q[:, 1].clip(0, w - 1)]
    return at(pts + dist * n) - at(pts - dist * n)


def bundled(ink, pts, n, p):
    """True se há linha paralela dos dois lados (faixa de 4 a 12 px) em mais de metade do caminho."""
    h, w = ink.shape
    lo, hi = p["feixe_faixa"]
    sides = []
    for sgn in (1, -1):
        found = np.zeros(len(pts), bool)
        for o in range(lo, hi + 1):
            q = np.rint(pts + sgn * o * n).astype(int)
            found |= ink[q[:, 0].clip(0, h - 1), q[:, 1].clip(0, w - 1)]
        sides.append(found)
    return (sides[0] & sides[1]).mean() > p["feixe_max"]


def extensions(ink, gray, p):
    """Lista de (ponta, ponto_final, encontrou_linha) dos prolongamentos aceitos.

    Desde 2026-11-23 (versão compilada, etapa 7), o teste de cada ponta sai do C++ (`src/cpp/pos.cpp`) quando a
    biblioteca carrega; o ajuste da reta e o teste de retidão continuam aqui. Igual a `_extensions_python`, o gabarito."""
    return _extensions(ink, gray, p)


def _extensions(ink, gray, p):
    """C++ quando a biblioteca carrega (`nativo.usa_cpp()`) e a entrada cabe nele; senão o Python."""
    import nativo

    if nativo.usa_cpp():
        saida = _extensions_cpp(ink, gray, p)
        if saida is not None:
            return saida
    return _extensions_python(ink, gray, p)


_pos_c = {}


def _fpos():
    if not _pos_c:
        import ctypes

        import nativo

        lib = nativo.biblioteca()
        lib.tcc_pos_versao.restype = ctypes.c_int
        lib.tcc_pos_versao.argtypes = []
        if lib.tcc_pos_versao() != 1:
            raise nativo.ErroNativo("biblioteca com tcc_pos em outra versão; linha_pos.py espera 1")
        P, i64, i, d = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_double
        _pos_c["f"] = nativo.funcao("tcc_pos_prolonga", i,
                                    [P, P, i64, P, P, i64, i64, P, P, P, P, P, i, d, i, d, i, d, i, d, d, i, i, i, d, P, P])
    return _pos_c["f"]


def _extensions_cpp(ink, gray, p):
    """O laço de `_extensions_python` com o teste de cada ponta em C++; None se não der."""
    inteiros = ("busca_normal", "degrau_dist", "ext_max", "falha_max", "ext_min_livre")
    if any(float(p[k]) != int(p[k]) for k in inteiros) or any(float(v) != int(v) for v in p["feixe_faixa"]):
        return None
    tracos, _, _ = extrai_tracos(ink, comprimento_minimo=p["L_ext"], area_minima=0)
    if not tracos:
        return []
    blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
    gy, gx = np.gradient(blur)
    if blur.dtype != np.float32 or gy.dtype != np.float32 or gx.dtype != np.float32:
        return None
    hit_map = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    h, w = ink.shape
    caudas, dirs, normais = [], [], []
    for tr in tracos:
        q = tr.pontos.astype(np.float64)
        k = min(int(p["trecho_ext"]), len(q))
        for tail in (q[:k][::-1], q[-k:]):          # trecho final, da parte de dentro para a ponta
            c, d, _, _ = line_fit(tail)
            if np.abs((tail - c) @ np.array([-d[1], d[0]])).max() > p["desvio_ext"]:
                continue
            if (tail[-1] - tail[0]) @ d < 0:
                d = -d
            caudas.append(np.ascontiguousarray(tail))
            dirs.append(d)
            normais.append(np.array([-d[1], d[0]]))
    if not caudas:
        return []
    offsets = np.zeros(len(caudas) + 1, np.int64)
    np.cumsum([len(t) for t in caudas], out=offsets[1:])
    pts = np.ascontiguousarray(np.concatenate(caudas), dtype=np.float64)
    dirs = np.ascontiguousarray(dirs, dtype=np.float64)
    normais = np.ascontiguousarray(normais, dtype=np.float64)
    blur, gy, gx = (np.ascontiguousarray(a) for a in (blur, gy, gx))
    ink8 = np.ascontiguousarray(ink.astype(np.uint8))
    hit8 = np.ascontiguousarray(hit_map.astype(np.uint8))
    tipo = np.zeros(len(caudas), np.int8)
    fim = np.zeros((len(caudas), 2))
    lo, hi = p["feixe_faixa"]
    rc = _fpos()(pts.ctypes.data, offsets.ctypes.data, len(caudas), dirs.ctypes.data, normais.ctypes.data, h, w,
                 gy.ctypes.data, gx.ctypes.data, blur.ctypes.data, ink8.ctypes.data, hit8.ctypes.data,
                 int(p["busca_normal"]), float(p["grad_min"]), int(p["degrau_dist"]), float(p["degrau_min"]),
                 int(p["ext_max"]), float(p["frac_grad"]), int(p["falha_max"]), float(p["apoio_encontro"]),
                 float(p["apoio_livre"]), int(p["ext_min_livre"]), int(lo), int(hi), float(p["feixe_max"]),
                 tipo.ctypes.data, fim.ctypes.data)
    if rc == 3:
        return None
    if rc != 0:
        raise RuntimeError(f"tcc_pos_prolonga falhou (código {rc})")
    return [(caudas[i][-1], fim[i].copy(), bool(tipo[i] == 1)) for i in np.flatnonzero(tipo)]


def _extensions_python(ink, gray, p):
    """O laço original, em Python: o gabarito do C++."""
    tracos, _, _ = extrai_tracos(ink, comprimento_minimo=p["L_ext"], area_minima=0)
    if not tracos:
        return []
    blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
    gy, gx = np.gradient(blur)
    hit_map = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    h, w = ink.shape
    steps = np.arange(1, int(p["ext_max"]) + 1, dtype=np.float64)
    out = []
    for tr in tracos:
        q = tr.pontos.astype(np.float64)
        k = min(int(p["trecho_ext"]), len(q))
        for tail in (q[:k][::-1], q[-k:]):          # trecho final, da parte de dentro para a ponta
            c, d, _, _ = line_fit(tail)
            # retidão pelo desvio à reta ajustada: corda/arco castiga reta inclinada, que no pixel anda em degraus
            if np.abs((tail - c) @ np.array([-d[1], d[0]])).max() > p["desvio_ext"]:
                continue
            if (tail[-1] - tail[0]) @ d < 0:
                d = -d
            n = np.array([-d[1], d[0]])
            g_own, s_own = normal_gradient(gy, gx, tail, n, p["busca_normal"])
            strength = np.median(g_own)
            sign = np.sign(np.median(s_own * g_own))
            if strength < p["grad_min"] or sign == 0:
                continue
            step_own = np.median(side_step(blur, tail, n, p["degrau_dist"]))
            if abs(step_own) < p["degrau_min"] or np.sign(step_own) != sign:
                continue
            tip = tail[-1]
            pts = tip + np.outer(steps, d)
            inside = (pts[:, 0] >= 0) & (pts[:, 0] < h - 1) & (pts[:, 1] >= 0) & (pts[:, 1] < w - 1)
            if not inside[0]:
                continue
            last_in = np.argmin(inside) if not inside.all() else len(steps)
            pts = pts[:last_in]
            g, s = normal_gradient(gy, gx, pts, n, p["busca_normal"])
            step = side_step(blur, pts, n, p["degrau_dist"])
            good = (g >= p["frac_grad"] * strength) & (s == sign) & (np.sign(step) == sign) & \
                   (np.abs(step) >= p["degrau_min"])
            r = np.rint(pts).astype(int)
            hit = hit_map[r[:, 0], r[:, 1]]
            hit[:3] = False                          # os primeiros passos ainda tocam o próprio traço
            bad_run = np.convolve(~good, np.ones(int(p["falha_max"]) + 1, int), "valid")
            fail_at = np.flatnonzero(bad_run >= p["falha_max"] + 1)
            stop_fail = fail_at[0] if len(fail_at) else len(pts)
            hit_at = np.flatnonzero(hit)
            stop_hit = hit_at[0] if len(hit_at) else len(pts)
            if stop_hit < stop_fail:
                seg = good[:stop_hit + 1]
                if stop_hit >= 3 and seg.mean() >= p["apoio_encontro"] and \
                        not bundled(ink, pts[:stop_hit + 1], n, p):
                    out.append((tip, pts[stop_hit], True))
            else:
                good_idx = np.flatnonzero(good[:stop_fail])
                if len(good_idx) == 0:
                    continue
                end = good_idx[-1]
                if end + 1 >= p["ext_min_livre"] and good[:end + 1].mean() >= p["apoio_livre"] and \
                        not bundled(ink, pts[:end + 1], n, p):
                    out.append((tip, pts[end], False))
    return out


def sky_cleanup(ink, abs_bgr, lum, p):
    sky = T.sky_mask(abs_bgr, lum)
    if not sky.any():
        return np.zeros(ink.shape, bool)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * p["ceu_erosao"] + 1,) * 2)
    inner = cv2.erode(sky.astype(np.uint8), k) > 0
    lab, n = ndi.label(ink, structure=np.ones((3, 3)))
    if n == 0:
        return np.zeros(ink.shape, bool)
    area = np.bincount(lab.ravel(), minlength=n + 1)
    inside = np.bincount(lab.ravel(), weights=inner.ravel(), minlength=n + 1)
    drop = inside / np.maximum(area, 1) >= p["ceu_frac"]
    drop[0] = False
    return drop[lab]
