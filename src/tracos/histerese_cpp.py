"""
Histerese por traço em C++ (versão compilada, etapa 5, 2026-11-23): o mesmo laço de `histerese._histerese_python`.

A conta pesada está em `src/cpp/histerese.cpp` (tangentes, direção média, carimbo e o teste de cada candidato numa
rodada). Ficam aqui, em Python, o laço das rodadas e o `cv2.boxFilter` dos campos de direção, que já é compilado e
seria arriscado reescrever (soma corrente em double do OpenCV). A distância do scipy não é mais calculada: o teste
"a até d px de tinta aceita" é feito na vizinhança, com a mesma conta (ver o topo do .cpp).

`histerese_cpp` devolve None quando a entrada sai do que o C++ reproduz (coordenada não inteira, derivada fora da
tabela, ponto fora da imagem, nenhuma tinta aceita); quem chama então faz a conta em Python.
"""

from __future__ import annotations

import ctypes

import cv2
import numpy as np

from .atributos_cpp import concatena

__all__ = ["tabela_tangentes", "histerese_cpp"]

VERSAO = 1
_funcoes = {}
_tabela = None


def _f(nome):
    if not _funcoes:
        import nativo

        lib = nativo.biblioteca()
        lib.tcc_histerese_versao.restype = ctypes.c_int
        lib.tcc_histerese_versao.argtypes = []
        versao = lib.tcc_histerese_versao()
        if versao != VERSAO:
            raise nativo.ErroNativo(f"biblioteca com tcc_histerese na versão {versao}; histerese_cpp.py espera {VERSAO}")
        p, i64, i, d = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_double
        _funcoes["tangentes"] = nativo.funcao("tcc_hist_tangentes", i, [p, p, i64, p, p, p, p])
        _funcoes["direcoes"] = nativo.funcao("tcc_hist_direcoes", i, [p, i64, p, p, p])
        _funcoes["carimba"] = nativo.funcao("tcc_hist_carimba", i, [p, p, p, i64, p, p, i64, i64, p, p, p, p])
        _funcoes["rodada"] = nativo.funcao("tcc_hist_rodada", i, [p, p, p, i64, p, i64, i64, p, p, p, p, d, d, d, d, i, p])
    return _funcoes[nome]


def tabela_tangentes():
    """cos(2θ) e sin(2θ) em float64 para as 25 derivadas possíveis de um caminho 8-conexo, pela conta de
    `histerese._tangentes` (arctan2 das colunas da derivada, cos e sin do dobro)."""
    global _tabela
    if _tabela is None:
        vals = [-1.0, -0.5, 0.0, 0.5, 1.0]
        derivada = np.array([(a, b) for a in vals for b in vals], dtype=np.float64)
        angulo = np.arctan2(derivada[:, 0], derivada[:, 1])
        _tabela = (np.ascontiguousarray(np.cos(2 * angulo)), np.ascontiguousarray(np.sin(2 * angulo)))
    return _tabela


def _tangentes(pontos, offsets):
    """cos e sin por ponto (float64), na ordem de `pontos`; None se alguma derivada sair da tabela."""
    tc, ts = tabela_tangentes()
    cos_p = np.zeros(len(pontos))
    sin_p = np.zeros(len(pontos))
    rc = _f("tangentes")(pontos.ctypes.data, offsets.ctypes.data, len(offsets) - 1, tc.ctypes.data, ts.ctypes.data,
                         cos_p.ctypes.data, sin_p.ctypes.data)
    if rc == 4:
        return None
    if rc != 0:
        raise RuntimeError(f"tcc_hist_tangentes falhou (código {rc})")
    return cos_p, sin_p


def histerese_cpp(sementes, tinta_semente, candidatos, elegivel, d_toque=2.0, d_continua=8.0, ang_toque=30.0,
                  ang_continua=20.0, usa_direcao=True, janela=7, max_iter=15):
    """(aceito, iteracao) como `histerese._histerese_python`; None se não der."""
    tinta_semente = np.asarray(tinta_semente)
    if tinta_semente.dtype != bool or tinta_semente.ndim != 2 or not tinta_semente.any():
        return None
    elegivel = np.asarray(elegivel)
    if elegivel.shape != (len(candidatos),):
        return None
    h, w = tinta_semente.shape
    cs, cc = concatena(sementes), concatena(candidatos)
    if cs is None or cc is None:
        return None
    ps, os_ = cs
    pc, oc = cc
    tg_s, tg_c = _tangentes(ps, os_), _tangentes(pc, oc)
    if tg_s is None or tg_c is None:
        return None

    campo_c = np.zeros((h, w), np.float32)
    campo_s = np.zeros((h, w), np.float32)
    massa = np.zeros((h, w), np.float32)
    todas = np.arange(len(sementes), dtype=np.int64)
    rc = _f("carimba")(ps.ctypes.data, os_.ctypes.data, todas.ctypes.data, len(todas), tg_s[0].ctypes.data,
                       tg_s[1].ctypes.data, h, w, campo_c.ctypes.data, campo_s.ctypes.data, massa.ctypes.data, None)
    if rc == 2:
        return None
    if rc != 0:
        raise RuntimeError(f"tcc_hist_carimba falhou (código {rc})")

    dir_cand = np.zeros((len(candidatos), 2))
    rc = _f("direcoes")(oc.ctypes.data, len(candidatos), tg_c[0].ctypes.data, tg_c[1].ctypes.data, dir_cand.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"tcc_hist_direcoes falhou (código {rc})")

    lim_toque = float(np.cos(np.deg2rad(2 * ang_toque)))
    lim_continua = float(np.cos(np.deg2rad(2 * ang_continua)))

    aceita = np.ascontiguousarray(tinta_semente.astype(np.uint8))
    aceito = np.zeros(len(candidatos), dtype=bool)
    iteracao = np.full(len(candidatos), -1)
    pendentes = np.ascontiguousarray(np.flatnonzero(elegivel), dtype=np.int64)

    for it in range(max_iter):
        k = (janela, janela)
        soma_c = np.ascontiguousarray(cv2.boxFilter(campo_c, -1, k, normalize=False))
        soma_s = np.ascontiguousarray(cv2.boxFilter(campo_s, -1, k, normalize=False))
        soma_m = np.ascontiguousarray(cv2.boxFilter(massa, -1, k, normalize=False))
        entra = np.zeros(len(pendentes), np.uint8)
        rc = _f("rodada")(pc.ctypes.data, oc.ctypes.data, pendentes.ctypes.data, len(pendentes), dir_cand.ctypes.data,
                          h, w, aceita.ctypes.data, soma_c.ctypes.data, soma_s.ctypes.data, soma_m.ctypes.data,
                          float(d_toque), float(d_continua), lim_toque, lim_continua, int(bool(usa_direcao)),
                          entra.ctypes.data)
        if rc == 2:
            return None
        if rc != 0:
            raise RuntimeError(f"tcc_hist_rodada falhou (código {rc})")
        sim = entra.astype(bool)
        novos = np.ascontiguousarray(pendentes[sim])
        if not len(novos):
            break
        aceito[novos] = True
        iteracao[novos] = it
        rc = _f("carimba")(pc.ctypes.data, oc.ctypes.data, novos.ctypes.data, len(novos), tg_c[0].ctypes.data,
                           tg_c[1].ctypes.data, h, w, campo_c.ctypes.data, campo_s.ctypes.data, massa.ctypes.data,
                           aceita.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"tcc_hist_carimba falhou (código {rc})")
        pendentes = np.ascontiguousarray(pendentes[~sim])

    return aceito, iteracao
