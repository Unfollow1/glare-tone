"""
NC em C++ (versão compilada, etapa 1, 2026-11-20), com a mesma interface de `dt.nc`.

A conta está em `src/cpp/nc.cpp`, tradução de `nc.py` na mesma ordem de operações, e sai igual bit a bit à do
Python, que continua sendo o gabarito: `scripts/valida_port.py` confere os dois contra `nc_s60_r04.mat` e um contra
o outro; `scripts/livre/cpp/confere_nc.py`, nas 16 cenas. Os mapas saem como no Python: seis por chamada (com 3
iterações), na orientação da imagem, com as contagens inteiras.

Quem escolhe entre os dois no pipeline é `nativo.usa_cpp()` (variável `TCC_IMPL`).
"""

from __future__ import annotations

import ctypes

import numpy as np

from .nc import NormalizationMap

__all__ = ["nc_cpp"]

VERSAO = 1
_tcc_nc = None


def _funcao():
    global _tcc_nc
    if _tcc_nc is None:
        import nativo

        versao = nativo.biblioteca().tcc_versao()
        if versao != VERSAO:
            raise nativo.ErroNativo(f"biblioteca na versão {versao}; nc_cpp.py espera {VERSAO}")
        p, i, d = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
        _tcc_nc = nativo.funcao("tcc_nc", ctypes.c_int, [p, i, i, i, p, i, d, d, i, p, p])
    return _tcc_nc


def nc_cpp(image, sigma_s, sigma_r, num_iterations=3, joint_image=None, return_maps=False):
    """Mesmos argumentos e mesma saída de `dt.nc`; ver a documentação de lá."""
    image_array = np.ascontiguousarray(image, dtype=np.float64)
    is_grayscale = image_array.ndim == 2
    if is_grayscale:
        image_array = image_array[:, :, None]
    if image_array.ndim != 3:
        raise ValueError(f"imagem com {image_array.ndim} dimensões; esperava (h, w) ou (h, w, c)")

    joint = None
    if joint_image is not None:
        joint = np.ascontiguousarray(joint_image, dtype=np.float64)
        if joint.ndim == 2:
            joint = joint[:, :, None]
        if joint.shape[:2] != image_array.shape[:2]:
            raise ValueError(
                "imagem de entrada e imagem conjunta precisam ter a mesma altura e largura"
            )

    h, w, c = image_array.shape
    N = int(num_iterations)
    out = np.empty_like(image_array)
    maps_array = np.empty((2 * N, h, w), dtype=np.int64) if return_maps else None

    rc = _funcao()(
        image_array.ctypes.data, h, w, c,
        None if joint is None else joint.ctypes.data, 0 if joint is None else joint.shape[2],
        float(sigma_s), float(sigma_r), N,
        out.ctypes.data, None if maps_array is None else maps_array.ctypes.data,
    )
    if rc == 1:
        raise MemoryError("tcc_nc: faltou memória")
    if rc != 0:
        raise ValueError(f"tcc_nc recusou os argumentos (código {rc})")

    maps: list[NormalizationMap] = []
    if return_maps:
        for i in range(N):
            # a mesma expressão do nc.py (Equação 14 do artigo), para os atributos saírem iguais
            sigma_H_i = sigma_s * np.sqrt(3.0) * (2.0 ** (N - (i + 1))) / np.sqrt(4.0**N - 1.0)
            box_radius = np.sqrt(3.0) * sigma_H_i
            maps.append(NormalizationMap(i, "horizontal", float(sigma_H_i), float(box_radius), maps_array[2 * i]))
            maps.append(NormalizationMap(i, "vertical", float(sigma_H_i), float(box_radius), maps_array[2 * i + 1]))

    if is_grayscale:
        out = out[:, :, 0]
    return (out, maps) if return_maps else out
