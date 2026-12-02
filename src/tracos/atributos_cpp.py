"""
Laços por traço em C++ (versão compilada, etapa 3, 2026-11-20): `atributos.calcula` e `Traco.comprimento`. Etapa 4
(2026-11-21): `atributos.media_por_traco` e o laço que rotula os traços em `saliencia.mapa_de_dono`.

A conta está em `src/cpp/atributos.cpp`, com a soma em pares e a média do numpy, e sai igual à do Python, que
continua sendo o gabarito. Cada função devolve None quando a entrada sai do que o C++ reproduz (coordenada não
inteira, mapa que não é float32, derivada fora da tabela); quem chama então faz a conta em Python.
"""

from __future__ import annotations

import ctypes

import numpy as np

__all__ = ["concatena", "tabela_orientacao", "comprimentos_cpp", "mapas_orientacao_cpp", "atributos_cpp",
           "medias_cpp", "rotulos_cpp"]

VERSAO = 2
ATRIBUTOS = ("comprimento", "retidao", "contraste", "densidade", "coerencia", "persistencia")
_funcoes = {}
_tabela = None


def _f(nome):
    if not _funcoes:
        import nativo

        lib = nativo.biblioteca()
        lib.tcc_atributos_versao.restype = ctypes.c_int
        lib.tcc_atributos_versao.argtypes = []
        versao = lib.tcc_atributos_versao()
        if versao != VERSAO:
            raise nativo.ErroNativo(f"biblioteca com tcc_atributos na versão {versao}; atributos_cpp.py espera {VERSAO}")
        p, i64, i = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
        _funcoes["comprimentos"] = nativo.funcao("tcc_comprimentos", i, [p, p, i64, p])
        _funcoes["mapas"] = nativo.funcao("tcc_mapas_orientacao", i, [p, p, i64, i64, i64, p, p, p, p, p])
        _funcoes["atributos"] = nativo.funcao("tcc_atributos", i, [p, p, i64, i64, i64] + [p] * 11)
        _funcoes["medias"] = nativo.funcao("tcc_medias_f32", i, [p, p, i64, i64, i64, p, p])
        _funcoes["rotulos"] = nativo.funcao("tcc_rotula_tracos", i, [p, p, i64, i64, i64, p])
    return _funcoes[nome]


def concatena(tracos):
    """Pontos de todos os traços num array (N, 2) int64 e os offsets (n + 1); None se algum não for inteiro."""
    arrays = [t.pontos for t in tracos]
    if any(a.dtype.kind not in "iu" or a.ndim != 2 or a.shape[1] != 2 for a in arrays):
        return None
    offsets = np.zeros(len(arrays) + 1, dtype=np.int64)
    if arrays:
        np.cumsum(np.fromiter((len(a) for a in arrays), dtype=np.int64, count=len(arrays)), out=offsets[1:])
        pontos = np.ascontiguousarray(np.concatenate(arrays), dtype=np.int64)
    else:
        pontos = np.zeros((0, 2), dtype=np.int64)
    return pontos, offsets


def tabela_orientacao():
    """cos(2θ) e sin(2θ) em float32 para as 25 derivadas possíveis de um caminho 8-conexo, pela mesma conta de
    `mapas_de_contexto` (arctan2 das colunas da derivada, cos e sin do dobro, gravados em float32)."""
    global _tabela
    if _tabela is None:
        vals = [-1.0, -0.5, 0.0, 0.5, 1.0]
        derivada = np.array([(a, b) for a in vals for b in vals], dtype=np.float64)
        angulo = np.arctan2(derivada[:, 0], derivada[:, 1])
        cos2 = np.zeros(25, np.float32)
        sin2 = np.zeros(25, np.float32)
        cos2[np.arange(25)] = np.cos(2 * angulo)
        sin2[np.arange(25)] = np.sin(2 * angulo)
        _tabela = (cos2, sin2)
    return _tabela


def comprimentos_cpp(tracos):
    """`[t.comprimento for t in tracos]` como array float64; None se não der."""
    c = concatena(tracos)
    if c is None:
        return None
    pontos, offsets = c
    saida = np.zeros(len(tracos))
    rc = _f("comprimentos")(pontos.ctypes.data, offsets.ctypes.data, len(tracos), saida.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"tcc_comprimentos falhou (código {rc})")
    return saida


def mapas_orientacao_cpp(tracos, shape):
    """(cos2, sin2, mascara) do laço de `mapas_de_contexto`; None se não der."""
    c = concatena(tracos)
    if c is None or len(shape) != 2:
        return None
    pontos, offsets = c
    cos2 = np.zeros(shape, np.float32)
    sin2 = np.zeros(shape, np.float32)
    mascara = np.zeros(shape, np.float32)
    tc, ts = tabela_orientacao()
    rc = _f("mapas")(pontos.ctypes.data, offsets.ctypes.data, len(tracos), shape[0], shape[1], tc.ctypes.data,
                     ts.ctypes.data, cos2.ctypes.data, sin2.ctypes.data, mascara.ctypes.data)
    if rc == 4:
        return None
    if rc != 0:
        raise RuntimeError(f"tcc_mapas_orientacao falhou (código {rc})")
    return cos2, sin2, mascara


def atributos_cpp(tracos, shape, gradiente, densidade, coerencia, persistencia):
    """O dict de `calcula` (seis atributos e `centroide`); None se não der."""
    mapas = (gradiente, densidade, coerencia, persistencia)
    if len(shape) != 2 or any(m.dtype != np.float32 or m.shape != tuple(shape) for m in mapas):
        return None
    c = concatena(tracos)
    if c is None:
        return None
    pontos, offsets = c
    if np.any(np.diff(offsets) < 1):
        return None
    mapas = [np.ascontiguousarray(m) for m in mapas]
    n = len(tracos)
    saida = {nome: np.zeros(n) for nome in ATRIBUTOS}
    centroide = np.zeros((n, 2))
    rc = _f("atributos")(pontos.ctypes.data, offsets.ctypes.data, n, shape[0], shape[1],
                         *[m.ctypes.data for m in mapas], *[saida[k].ctypes.data for k in ATRIBUTOS],
                         centroide.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"tcc_atributos falhou (código {rc})")
    saida["centroide"] = centroide
    return saida


def medias_cpp(tracos, mapa):
    """`np.array([mapa[t.pontos[:, 0], t.pontos[:, 1]].mean() for t in tracos])` com o mapa 2-D em float32: array
    float32. None se não der (outro dtype, nenhum traço, traço vazio, ponto fora do mapa)."""
    if not len(tracos) or mapa.dtype != np.float32 or mapa.ndim != 2:
        return None
    c = concatena(tracos)
    if c is None:
        return None
    pontos, offsets = c
    mapa = np.ascontiguousarray(mapa)
    saida = np.zeros(len(tracos), np.float32)
    rc = _f("medias")(pontos.ctypes.data, offsets.ctypes.data, len(tracos), mapa.shape[0], mapa.shape[1],
                      mapa.ctypes.data, saida.ctypes.data)
    if rc == 2:
        return None
    if rc != 0:
        raise RuntimeError(f"tcc_medias_f32 falhou (código {rc})")
    return saida


def rotulos_cpp(tracos, shape):
    """O mapa (shape) int32 com i + 1 nos pixels do traço i, o último vencendo, como no laço de
    `saliencia.mapa_de_dono`. None se não der (coordenada não inteira, ponto fora da imagem)."""
    if len(shape) != 2:
        return None
    c = concatena(tracos)
    if c is None:
        return None
    pontos, offsets = c
    rotulo = np.zeros(shape, np.int32)
    rc = _f("rotulos")(pontos.ctypes.data, offsets.ctypes.data, len(tracos), shape[0], shape[1], rotulo.ctypes.data)
    if rc == 2:
        return None
    if rc != 0:
        raise RuntimeError(f"tcc_rotula_tracos falhou (código {rc})")
    return rotulo
