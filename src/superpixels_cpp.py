"""
SLIC em C++ (versão compilada, etapa 4, 2026-11-21): o `skimage.segmentation.slic` do bloco da região.

Só os dois núcleos Cython do scikit-image 0.26.0 (`_slic_cython` e `_enforce_label_connectivity_cython`) estão em
C++ (`src/cpp/slic.cpp`). O que o `slic()` faz antes deles -- foto em float, reescala para [0, 1], Lab, centros na
grade, multiplicação pela razão -- é feito aqui pelo próprio skimage, na ordem de `slic_superpixels.py`, mas sobre as
cores distintas da foto, e depois espalhado pelos pixels. A conta de cada pixel é a mesma (só operações elemento a
elemento e um produto de matriz por linha, com a mesma largura de linha da foto), e a foto abstraída tem dezenas de
milhares de cores em 3 milhões de pixels: medido em 2026-11-21, o Lab passa de 0,8 a 2,9 s para 0,014 s, igual pelos
bytes nas cenas 01, 07, 09 e 14.

`slic_cpp` devolve None quando a chamada sai do caminho portado (outra versão do skimage, imagem que não é RGB uint8,
`start_label` fora de {0, 1}, pixel sem centro); quem chama usa o skimage, que é o gabarito.
"""

from __future__ import annotations

import ctypes
import math

import numpy as np

__all__ = ["VERSAO_SKIMAGE", "slic_cpp", "lab_por_cores"]

VERSAO = 1
VERSAO_SKIMAGE = "0.26.0"   # a versão de onde os núcleos foram portados
_funcoes = {}


def _f(nome):
    if not _funcoes:
        import nativo

        lib = nativo.biblioteca()
        lib.tcc_slic_versao.restype = ctypes.c_int
        lib.tcc_slic_versao.argtypes = []
        versao = lib.tcc_slic_versao()
        if versao != VERSAO:
            raise nativo.ErroNativo(f"biblioteca com tcc_slic na versão {versao}; superpixels_cpp.py espera {VERSAO}")
        p, i64, i = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
        _funcoes["cores"] = nativo.funcao("tcc_cores_unicas", i, [p, i64, p, p, i64, p])
        _funcoes["espalha"] = nativo.funcao("tcc_espalha_cores", i, [p, i64, p, i64, p])
        _funcoes["slic"] = nativo.funcao("tcc_slic", i, [p, i64, i64, i64, i64, p, i64, ctypes.c_float, i64, p, i64,
                                                         i64, i64, i64, p])
        _funcoes["conectividade"] = nativo.funcao("tcc_slic_conectividade", i, [p, i64, i64, i64, i64, i64, i64, p])
    return _funcoes[nome]


def lab_por_cores(image, compactness):
    """A imagem que o `slic()` entrega ao núcleo -- Lab da foto reescalada, vezes 1/compactness -- em (1, h, w, 3)
    float64, calculada sobre as cores distintas. None se a imagem não for RGB uint8 ou tiver valor não finito."""
    from skimage.color import rgb2lab
    from skimage.util import img_as_float

    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        return None
    h, w, _ = image.shape
    n = h * w
    rgb = np.ascontiguousarray(image)
    indice = np.empty(n, np.int32)
    cap = min(n, 1 << 24)
    cores = np.empty((cap, 3), np.uint8)
    n_cores = ctypes.c_int64(0)
    rc = _f("cores")(rgb.ctypes.data, n, indice.ctypes.data, cores.ctypes.data, cap, ctypes.byref(n_cores))
    if rc != 0:
        raise RuntimeError(f"tcc_cores_unicas falhou (código {rc})")
    u = n_cores.value
    # Linhas da mesma largura que a foto: o produto de matriz do rgb2lab é feito linha a linha (uma chamada do BLAS
    # por linha), e assim cada chamada tem o mesmo tamanho que na foto. O enchimento repete uma cor que existe, para
    # não mudar o mínimo e o máximo da reescala.
    linhas = -(-u // w)
    tabela = np.empty((linhas * w, 3), np.uint8)
    tabela[:u] = cores[:u]
    tabela[u:] = cores[0]

    # slic_superpixels.slic, linhas 263-315 e 405-407 (skimage 0.26.0), na mesma ordem
    f = img_as_float(tabela.reshape(linhas, w, 3))
    f = f.astype(np.float64, copy=True)
    imin = f.min()
    imax = f.max()
    if np.isnan(imin) or np.isinf(imin) or np.isinf(imax):
        return None
    f -= imin
    if imax != imin:
        f /= imax - imin
    dtype = f.dtype
    f = rgb2lab(f[np.newaxis, ...])
    ratio = 1.0 / compactness
    f = np.ascontiguousarray(f * ratio, dtype=dtype).reshape(-1, 3)[:u]
    f = np.ascontiguousarray(f)

    lab = np.empty((1, h, w, 3), np.float64)
    rc = _f("espalha")(f.ctypes.data, 3, indice.ctypes.data, n, lab.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"tcc_espalha_cores falhou (código {rc})")
    return lab


def centros_na_grade(shape, n_segments):
    """`_get_grid_centroids` sem montar o `np.mgrid` da imagem inteira: os centros (n, 3) int64 e os passos."""
    from skimage.util import regular_grid

    slices = regular_grid(shape, n_segments)
    eixos = [np.arange(t)[s] for t, s in zip(shape, slices)]
    gz, gy, gx = np.meshgrid(*eixos, indexing="ij")
    centros = np.stack([gz.ravel(), gy.ravel(), gx.ravel()], axis=-1)
    passos = np.asarray([float(s.step) if s.step is not None else 1.0 for s in slices])
    return centros, passos


def nucleo_cpp(image_zyx, segments, step, max_num_iter, spacing, start_label):
    """`_slic_cython(image_zyx, None, segments, step, max_num_iter, spacing, False, start_label=start_label)`;
    `segments` é alterado no lugar, como no Cython. None se algum pixel ficar sem centro."""
    from skimage.util import regular_grid

    for nome, a in (("image_zyx", image_zyx), ("segments", segments), ("spacing", spacing)):
        if a.dtype != np.float64 or not a.flags.c_contiguous:   # o Cython também exige C-contígua
            raise ValueError(f"{nome} precisa ser float64 C-contígua")
    d, h, w, c = image_zyx.shape
    # Como no Cython: os passos da janela saem da grade para o número de centros que existem (segments.shape[0]),
    # não para o n_segments pedido -- na cena 07, 391 centros dão passo 88, e os 400 pedidos dariam 87 (o `step` da
    # distância espacial, que vem do Python, continua 87).
    slices = regular_grid((d, h, w), segments.shape[0])
    step_z, step_y, step_x = [int(s.step if s.step is not None else 1) for s in slices]
    nearest = np.empty((d, h, w), np.int64)
    rc = _f("slic")(image_zyx.ctypes.data, d, h, w, c, segments.ctypes.data, segments.shape[0], ctypes.c_float(step),
                    max_num_iter, spacing.ctypes.data, start_label, step_z, step_y, step_x, nearest.ctypes.data)
    if rc == 5:
        return None
    if rc != 0:
        raise RuntimeError(f"tcc_slic falhou (código {rc})")
    return nearest


def conectividade_cpp(labels, min_size, max_size, start_label):
    """`_enforce_label_connectivity_cython(labels, min_size, max_size, start_label=start_label)`."""
    labels = np.ascontiguousarray(labels, dtype=np.int64)   # a entrada não é alterada; cópia só se precisar
    d, h, w = labels.shape
    saida = np.empty_like(labels)
    rc = _f("conectividade")(labels.ctypes.data, d, h, w, min_size, max_size, start_label, saida.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"tcc_slic_conectividade falhou (código {rc})")
    return saida


def slic_cpp(image, n_segments=100, compactness=10.0, start_label=1):
    """`skimage.segmentation.slic(image, n_segments=..., compactness=..., start_label=...)`, com os outros parâmetros
    no padrão (max_num_iter 10, sigma 0, sem máscara, conectividade forçada com fatores 0,5 e 3); None se não der."""
    import skimage

    if skimage.__version__ != VERSAO_SKIMAGE or start_label not in (0, 1) or int(n_segments) < 1:
        return None
    image_zyx = lab_por_cores(image, compactness)
    if image_zyx is None:
        return None
    _, h, w, _ = image_zyx.shape
    centros, passos = centros_na_grade((1, h, w), n_segments)
    n_centroids = centros.shape[0]
    segments = np.ascontiguousarray(np.concatenate([centros, np.zeros((n_centroids, 3))], axis=-1), dtype=np.float64)
    spacing = np.ones(3, dtype=np.float64)
    step = max(passos)
    labels = nucleo_cpp(image_zyx, segments, step, 10, spacing, start_label)
    if labels is None:
        return None
    segment_size = math.prod((1, h, w)) / n_centroids
    min_size = int(0.5 * segment_size)
    max_size = int(3 * segment_size)
    if max_size < 1:
        return None
    return conectividade_cpp(labels, min_size, max_size, start_label)[0]
