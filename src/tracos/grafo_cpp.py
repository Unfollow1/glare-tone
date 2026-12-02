"""
Núcleo dos traços em C++ (versão compilada, etapa 2, 2026-11-20).

A topologia de `extrai_tracos` depois do grafo -- junções contadas, `resolve_juncoes` e `cobre_com_caminhos` --
calculada por `src/cpp/grafo.cpp`, com a mesma saída do Python bit a bit: as mesmas arestas cortadas e os mesmos
caminhos, na mesma ordem e no mesmo sentido. O Python continua sendo o gabarito (`grafo._topologia_python`);
quem escolhe entre os dois é `nativo.usa_cpp()`.
"""

from __future__ import annotations

import ctypes

import numpy as np

__all__ = ["topologia_cpp"]

VERSAO = 1
_tcc_tracos = None


def _funcao():
    global _tcc_tracos
    if _tcc_tracos is None:
        import nativo

        lib = nativo.biblioteca()
        lib.tcc_grafo_versao.restype = ctypes.c_int
        lib.tcc_grafo_versao.argtypes = []
        versao = lib.tcc_grafo_versao()
        if versao != VERSAO:
            raise nativo.ErroNativo(f"biblioteca com tcc_tracos na versão {versao}; grafo_cpp.py espera {VERSAO}")
        p, i64, i = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
        _tcc_tracos = nativo.funcao("tcc_tracos", ctypes.c_int, [p, i64, p, i64, i, p, p, i64, p, i64, p])
    return _tcc_tracos


def topologia_cpp(coords, arestas, passos):
    """Mesma saída de `grafo._topologia_python`: (juncoes, arestas_limpas, caminhos)."""
    coords = np.ascontiguousarray(coords, dtype=np.int64)
    arestas = np.ascontiguousarray(arestas, dtype=np.int64).reshape(-1, 2)
    n, m = len(coords), len(arestas)
    remover = np.zeros(m, dtype=np.uint8)
    nos = np.empty(max(2 * m, 1), dtype=np.int64)
    offsets = np.empty(m + 1, dtype=np.int64)
    resumo = np.zeros(3, dtype=np.int64)
    rc = _funcao()(
        coords.ctypes.data, n, arestas.ctypes.data, m, int(passos), remover.ctypes.data,
        nos.ctypes.data, len(nos), offsets.ctypes.data, len(offsets), resumo.ctypes.data,
    )
    if rc == 1:
        raise MemoryError("tcc_tracos: faltou memória")
    if rc != 0:
        raise ValueError(f"tcc_tracos falhou (código {rc})")
    n_caminhos, _, juncoes = (int(x) for x in resumo)
    arestas_limpas = arestas[remover == 0]
    caminhos = [nos[offsets[k]:offsets[k + 1]] for k in range(n_caminhos)]
    return juncoes, arestas_limpas, caminhos
