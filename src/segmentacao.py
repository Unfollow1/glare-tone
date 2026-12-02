"""
Segmentação de Felzenszwalb e Huttenlocher, com o C++ quando disponível (versão compilada, etapa 8, 2026-11-23).

`felzenszwalb(image, scale, sigma, min_size)` é o `skimage.segmentation.felzenszwalb` com `channel_axis=-1`: a chamada
do tom por região (`scripts/livre/tom_regiao.py`). Quando a biblioteca de `nativo.py` carrega, os dois laços de união e
a rotulagem final saem do C++ (`src/cpp/felzenszwalb.cpp`); o resto (float64, gaussiano, custos das arestas e o
`np.argsort` deles) é feito aqui, com o próprio scikit-image e o numpy, na ordem do `_felzenszwalb_cython` da versão
0.26.0. O scikit-image continua sendo o gabarito (`_felzenszwalb_python`).

O argsort fica no numpy: ele não é estável, há muitos empates (cores iguais dão custo 0), e a ordem dos empates muda a
segmentação. Por isso a igualdade depende também da versão do numpy (a desta máquina, 2.5.2), além da do scikit-image.
"""

from __future__ import annotations

import ctypes

import numpy as np

__all__ = ["felzenszwalb", "VERSAO_SKIMAGE"]

VERSAO = 2
VERSAO_SKIMAGE = "0.26.0"   # a versão de onde o núcleo foi portado
_funcoes = {}


def felzenszwalb(image, scale=1, sigma=0.8, min_size=20):
    """Rótulos (h, w) int64, como `skimage.segmentation.felzenszwalb(image, scale, sigma, min_size, channel_axis=-1)`."""
    return _felzenszwalb(image, scale, sigma, min_size)


def _felzenszwalb(image, scale, sigma, min_size):
    """C++ quando a biblioteca carrega (`nativo.usa_cpp()`) e a entrada cabe nele; senão o scikit-image."""
    import nativo

    if nativo.usa_cpp():
        rotulos = felzenszwalb_cpp(image, scale, sigma, min_size)
        if rotulos is not None:
            return rotulos
    return _felzenszwalb_python(image, scale, sigma, min_size)


def _felzenszwalb_python(image, scale, sigma, min_size):
    """O scikit-image: o gabarito do C++."""
    import warnings

    from skimage.segmentation import felzenszwalb as felz_skimage

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")     # o aviso de mais de 3 canais, que o tom já ignorava
        return felz_skimage(image, scale=scale, sigma=sigma, min_size=min_size, channel_axis=-1)


def _f():
    if not _funcoes:
        import nativo

        lib = nativo.biblioteca()
        lib.tcc_felz_versao.restype = ctypes.c_int
        lib.tcc_felz_versao.argtypes = []
        versao = lib.tcc_felz_versao()
        if versao != VERSAO:
            raise nativo.ErroNativo(f"biblioteca com tcc_felz na versão {versao}; segmentacao.py espera {VERSAO}")
        p, i64 = ctypes.c_void_p, ctypes.c_int64
        _funcoes["felz"] = nativo.funcao("tcc_felz", ctypes.c_int, [p, p, i64, i64, i64, ctypes.c_double, i64, p])
        _funcoes["custos"] = nativo.funcao("tcc_felz_custos", ctypes.c_int, [p, i64, i64, i64, p])
    return _funcoes


def felzenszwalb_cpp(image, scale=1, sigma=0.8, min_size=20):
    """O `_felzenszwalb_cython` do scikit-image 0.26.0 com os laços em C++; None se não der (outra versão do
    scikit-image, imagem que não é 2-D com canais, imagem com um lado só de 1 pixel, min_size não inteiro)."""
    import skimage
    from skimage._shared.filters import gaussian
    from skimage.util import img_as_float64

    if skimage.__version__ != VERSAO_SKIMAGE:
        return None
    image = np.asarray(image)
    if image.ndim not in (2, 3) or int(min_size) != min_size:
        return None
    image = np.atleast_3d(image)                     # o felzenszwalb() do scikit-image, com channel_axis=-1
    height, width = image.shape[:2]
    if height < 2 or width < 2:
        return None
    # daqui até o argsort, as linhas do _felzenszwalb_cython, na mesma ordem
    image = img_as_float64(image)
    scale = float(scale) / 255.
    image = gaussian(image, sigma=[sigma, sigma, 0], mode='reflect', channel_axis=-1)
    # os custos das arestas (right, down, dright, uright) em C++: a mesma conta, ver tcc_felz_custos
    if image.dtype != np.float64 or not 1 <= image.shape[2] < 8:
        return None
    image = np.ascontiguousarray(image)
    n_custos = height * (width - 1) + (height - 1) * width + 2 * (height - 1) * (width - 1)
    costs = np.empty(n_custos)
    rc = _f()["custos"](image.ctypes.data, height, width, image.shape[2], costs.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"tcc_felz_custos falhou (código {rc})")
    edge_queue = np.ascontiguousarray(np.argsort(costs), dtype=np.int64)
    costs = np.ascontiguousarray(costs)
    saida = np.empty(height * width, np.int64)
    rc = _f()["felz"](costs.ctypes.data, edge_queue.ctypes.data, costs.size, height, width, scale, int(min_size),
              saida.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"tcc_felz falhou (código {rc})")
    return saida.reshape((height, width))
