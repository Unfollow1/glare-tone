"""
Ferramentas de fluxo para o experimento livre da linha (2026-11-08).

DoG orientado pelo fluxo (FDoG; Kang, Lee e Chui 2007 — "Coherent Line
Drawing"; na forma com tensor de estrutura de Kyprianidis e Döllner 2008, que é
a do próprio artigo do XDoG, Winnemöller et al. 2012, seção "flow-based"):

  1. tensor de estrutura suavizado → direção da borda (tangente) em cada pixel
  2. DoG 1D ATRAVÉS da borda (ao longo do gradiente), em vez do DoG isotrópico
  3. integração gaussiana da resposta AO LONGO da tangente (convolução por
     linha integral): pontos alinhados se reforçam, grão sem direção se anula

Convenção: resposta negativa = tinta (como `xdog.dog`).
"""

from __future__ import annotations

import cv2
import numpy as np


def g(x, s):
    return cv2.GaussianBlur(x, (0, 0), s) if s > 0 else x


def tensor(img, sigma_pre=0.5, sigma_int=2.0):
    """Tensor de estrutura (jxx, jxy, jyy). `img` cinza (H,W) ou cor (H,W,3): em cor, soma
    por canal (Di Zenzo), para borda entre cores de mesma luminância contar."""
    img = img.astype(np.float32)
    canais = [img] if img.ndim == 2 else [img[..., c] for c in range(img.shape[2])]
    jxx = jxy = jyy = 0
    for c in canais:
        c = g(c, sigma_pre)
        gx = cv2.Sobel(c, cv2.CV_32F, 1, 0, ksize=3) / 8
        gy = cv2.Sobel(c, cv2.CV_32F, 0, 1, ksize=3) / 8
        jxx = jxx + gx * gx
        jxy = jxy + gx * gy
        jyy = jyy + gy * gy
    return g(jxx, sigma_int), g(jxy, sigma_int), g(jyy, sigma_int)


def direcoes(jxx, jxy, jyy):
    """(gx, gy) unitário do gradiente, (tx, ty) tangente, anisotropia em [0, 1], λ1."""
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    gxu, gyu = np.cos(theta).astype(np.float32), np.sin(theta).astype(np.float32)
    d = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
    tr = jxx + jyy
    aniso = (d / (tr + 1e-9)).astype(np.float32)
    lam1 = 0.5 * (tr + d)
    return gxu, gyu, -gyu, gxu, aniso, lam1


def _grade(shape):
    h, w = shape
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return x, y


def amostra(f, x, y):
    return cv2.remap(f, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _pesos_dog(sigma_c, k, tau, passo):
    s_max = 3 * k * sigma_c
    n = int(np.ceil(s_max / passo))
    ss = np.arange(-n, n + 1, dtype=np.float32) * passo
    w1 = np.exp(-ss ** 2 / (2 * sigma_c ** 2))
    w1 /= w1.sum()
    w2 = np.exp(-ss ** 2 / (2 * (k * sigma_c) ** 2))
    w2 /= w2.sum()
    return ss, w1 - tau * w2


def dog_transversal(cinza, gxu, gyu, sigma_c, k=1.6, tau=0.99, passo=0.5):
    """DoG 1D ao longo do gradiente local. Pesos de cada gaussiana somam 1.

    Continua em Python: na etapa 6 (2026-11-23) as contas elemento a elemento foram para o C++ e saíram iguais, mas
    mais lentas (0,81 × 0,64 s na cena 07), porque o tempo é quase todo do cv2.remap (diário)."""
    cinza = cinza.astype(np.float32)
    ss, w = _pesos_dog(sigma_c, k, tau, passo)
    x, y = _grade(cinza.shape)
    acc = np.zeros_like(cinza)
    for s, wi in zip(ss, w):
        if s == 0:
            acc += wi * cinza
        else:
            acc += wi * amostra(cinza, x + s * gxu, y + s * gyu)
    return acc


def integra_fluxo(f, tx, ty, sigma_m, passo=1.0, aniso=None, aniso_min=0.0):
    """Média gaussiana de `f` ao longo da linha de fluxo da tangente (±3σm), Euler com
    passo fixo; a tangente é lida no vizinho mais próximo e alinhada ao passo anterior
    (o autovetor não tem sinal). Se `aniso` for dado, a linha para onde aniso < aniso_min.

    Desde 2026-11-23 (versão compilada, etapa 6), os passos saem do C++ (`src/cpp/fluxo.cpp`) quando a biblioteca
    carrega e não há `aniso`; o `cv2.remap` continua no OpenCV. Igual a `_integra_fluxo_python`, o gabarito."""
    return _integra_fluxo(f, tx, ty, sigma_m, passo, aniso, aniso_min)


def _integra_fluxo(f, tx, ty, sigma_m, passo=1.0, aniso=None, aniso_min=0.0):
    """C++ quando a biblioteca carrega (`nativo.usa_cpp()`) e a entrada cabe nele; senão o Python."""
    try:
        import nativo
    except ImportError:
        nativo = None
    if nativo is not None and nativo.usa_cpp():
        saida = _integra_fluxo_cpp(f, tx, ty, sigma_m, passo, aniso, aniso_min)
        if saida is not None:
            return saida
    return _integra_fluxo_python(f, tx, ty, sigma_m, passo, aniso, aniso_min)


_fluxo_c = {}


def _fc(nome):
    if not _fluxo_c:
        import ctypes

        import nativo

        lib = nativo.biblioteca()
        lib.tcc_fluxo_versao.restype = ctypes.c_int
        lib.tcc_fluxo_versao.argtypes = []
        if lib.tcc_fluxo_versao() != 2:
            raise nativo.ErroNativo("biblioteca com tcc_fluxo em outra versão; fluxo.py espera 2")
        p, i64, fl = ctypes.c_void_p, ctypes.c_int64, ctypes.c_float
        _fluxo_c["avanca"] = nativo.funcao("tcc_fluxo_avanca", ctypes.c_int, [i64, p, p, p, p, fl])
        _fluxo_c["acumula"] = nativo.funcao("tcc_fluxo_acumula", ctypes.c_int,
                                            [i64, i64, p, p, p, fl, p, p, p, p, p, p, ctypes.c_int, fl])
    return _fluxo_c[nome]


def _integra_fluxo_cpp(f, tx, ty, sigma_m, passo=1.0, aniso=None, aniso_min=0.0):
    """Os passos de `_integra_fluxo_python` em C++ (sem `aniso`); None se a entrada sair do caminho portado."""
    if aniso is not None or f.ndim != 2 or f.dtype != np.float32 or tx.dtype != np.float32 or ty.dtype != np.float32 \
            or tx.shape != f.shape or ty.shape != f.shape:
        return None
    h, w = f.shape
    x0, y0 = _grade(f.shape)
    L = int(np.ceil(3 * sigma_m / passo))
    acc = f.astype(np.float32).copy()
    wsum = np.ones_like(acc)
    tx, ty = np.ascontiguousarray(tx), np.ascontiguousarray(ty)
    passo32 = np.float32(passo)
    for sentido in (1.0, -1.0):
        px, py = x0.copy(), y0.copy()
        vx, vy = np.ascontiguousarray(sentido * tx), np.ascontiguousarray(sentido * ty)
        rc = _fc("avanca")(px.size, px.ctypes.data, py.ctypes.data, vx.ctypes.data, vy.ctypes.data, passo32)
        if rc != 0:
            raise RuntimeError(f"tcc_fluxo_avanca falhou (código {rc})")
        for l in range(1, L + 1):
            wl = np.float32(np.exp(-(l * passo) ** 2 / (2 * sigma_m ** 2)))
            s = np.ascontiguousarray(amostra(f, px, py), dtype=np.float32)
            rc = _fc("acumula")(h, w, px.ctypes.data, py.ctypes.data, s.ctypes.data, wl, acc.ctypes.data,
                                wsum.ctypes.data, tx.ctypes.data, ty.ctypes.data, vx.ctypes.data, vy.ctypes.data,
                                int(l < L), passo32)
            if rc != 0:
                raise RuntimeError(f"tcc_fluxo_acumula falhou (código {rc})")
    return acc / wsum


def _integra_fluxo_python(f, tx, ty, sigma_m, passo=1.0, aniso=None, aniso_min=0.0):
    """O laço original, em Python: o gabarito do C++."""
    h, w = f.shape
    x0, y0 = _grade(f.shape)
    L = int(np.ceil(3 * sigma_m / passo))
    acc = f.astype(np.float32).copy()
    wsum = np.ones_like(acc)
    for sentido in (1.0, -1.0):
        px, py = x0.copy(), y0.copy()
        vx, vy = sentido * tx, sentido * ty
        vivo = np.ones(f.shape, bool)
        for l in range(1, L + 1):
            px = px + vx * passo
            py = py + vy * passo
            wl = np.float32(np.exp(-(l * passo) ** 2 / (2 * sigma_m ** 2)))
            ix = np.clip(np.rint(px), 0, w - 1).astype(np.int32)
            iy = np.clip(np.rint(py), 0, h - 1).astype(np.int32)
            if aniso is not None:
                vivo &= aniso[iy, ix] >= aniso_min
            wv = wl * vivo
            acc += wv * amostra(f, px, py)
            wsum += wv
            nx, ny = tx[iy, ix], ty[iy, ix]
            vira = nx * vx + ny * vy < 0
            nx = np.where(vira, -nx, nx)
            ny = np.where(vira, -ny, ny)
            vx, vy = nx, ny
    return acc / wsum


def fdog(cinza, sigma_c=1.0, sigma_m=3.0, k=1.6, tau=0.99, sigma_int=2.0, sigma_pre=0.5,
         cor=None, iteracoes_fluxo=1, aniso_min=0.0):
    """Resposta FDoG (negativa = tinta). `cor` opcional (H,W,3) para o tensor."""
    jxx, jxy, jyy = tensor(cor if cor is not None else cinza, sigma_pre, sigma_int)
    gxu, gyu, tx, ty, aniso, _ = direcoes(jxx, jxy, jyy)
    d = dog_transversal(cinza, gxu, gyu, sigma_c, k, tau)
    h = d
    for _ in range(iteracoes_fluxo):
        h = integra_fluxo(h, tx, ty, sigma_m, aniso=aniso if aniso_min > 0 else None, aniso_min=aniso_min)
    return h, (gxu, gyu, tx, ty, aniso, d)
