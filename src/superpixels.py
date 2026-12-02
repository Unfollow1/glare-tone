"""
Superpixels SLIC, com o C++ quando disponível (versão compilada, etapa 4, 2026-11-21).

`slic(image, n_segments, compactness, start_label)` é o `skimage.segmentation.slic` com os outros parâmetros no
padrão: a chamada do bloco da região (`scripts/limpa_regiao.py`). Quando a biblioteca de `nativo.py` carrega, os
núcleos saem do C++ (`superpixels_cpp.py`), iguais aos do skimage, que continua sendo o gabarito (`_slic_python`).
"""

from __future__ import annotations

__all__ = ["slic"]


def slic(image, n_segments=100, compactness=10.0, start_label=1):
    """Rótulos (h, w) int64 dos superpixels, como `skimage.segmentation.slic`."""
    return _slic(image, n_segments, compactness, start_label)


def _slic(image, n_segments, compactness, start_label):
    """C++ quando a biblioteca carrega (`nativo.usa_cpp()`) e a entrada cabe nele; senão o skimage."""
    import nativo

    if nativo.usa_cpp():
        from superpixels_cpp import slic_cpp

        rotulos = slic_cpp(image, n_segments, compactness, start_label)
        if rotulos is not None:
            return rotulos
    return _slic_python(image, n_segments, compactness, start_label)


def _slic_python(image, n_segments, compactness, start_label):
    """O skimage: o gabarito do C++."""
    from skimage.segmentation import slic as slic_skimage

    return slic_skimage(image, n_segments=n_segments, compactness=compactness, start_label=start_label)
