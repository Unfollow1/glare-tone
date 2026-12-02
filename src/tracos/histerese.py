"""
Histerese por traço — a ideia do detector de Canny levada para traços.

Duas camadas:

    sementes     traços em que já se confia (a linha limpa, 21_)
    candidatos   traços de uma detecção agressiva (φ alto) que as sementes não
                 cobrem, com nota acima de um limiar BAIXO

Um candidato entra se:

    toque        algum ponto do esqueleto dele está a ≤ `d_toque` px de tinta
                 aceita, E a direção dele concorda com a direção local da linha
                 aceita ali (diferença ≤ `ang_toque`)
    continuação  uma PONTA dele está a ≤ `d_continua` px de tinta aceita, com
                 concordância mais estrita (≤ `ang_continua`) — atravessa buraco
                 pequeno na linha

Quem entra vira semente e o processo se repete até estabilizar. Ruído isolado
nunca encosta em nada; ruído que encosta numa linha mas atravessa a direção
dela também não entra. Sem `usa_direcao`, basta encostar — variante de
controle para medir o papel da direção.

Direção sempre em ângulo dobrado (ver `atributos.mapas_de_contexto`): orientação
é definida módulo π.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

__all__ = ["histerese"]


def _tangentes(traco):
    """cos 2θ e sen 2θ da tangente em cada ponto do esqueleto."""
    p = traco.pontos.astype(np.float64)
    if len(p) < 2:
        return np.zeros(len(p)), np.zeros(len(p))
    d = np.gradient(p, axis=0)
    a = np.arctan2(d[:, 0], d[:, 1])
    return np.cos(2 * a), np.sin(2 * a)


def _carimba(campo_c, campo_s, massa, traco):
    c, s = _tangentes(traco)
    y, x = traco.pontos[:, 0], traco.pontos[:, 1]
    campo_c[y, x] = c
    campo_s[y, x] = s
    massa[y, x] = 1.0


def histerese(sementes, tinta_semente, candidatos, elegivel, d_toque=2.0, d_continua=8.0,
              ang_toque=30.0, ang_continua=20.0, usa_direcao=True, janela=7, max_iter=15):
    """
    Devolve (aceito, iteracao): bool por candidato, e em que rodada entrou (−1 se não entrou).

    `sementes`: traços da linha confiável (só para o campo de direção).
    `tinta_semente`: bool, tinta da linha confiável.
    `candidatos`: traços da detecção agressiva; `elegivel`: bool por candidato.

    Desde 2026-11-23 (versão compilada, etapa 5), sai do C++ quando disponível (`histerese_cpp.py`), igual ao Python
    (`_histerese_python`), que continua sendo o gabarito.
    """
    return _histerese(sementes, tinta_semente, candidatos, elegivel, d_toque, d_continua, ang_toque, ang_continua,
                      usa_direcao, janela, max_iter)


def _histerese(*args):
    """C++ quando a biblioteca carrega (`nativo.usa_cpp()`) e a entrada cabe nele; senão o Python."""
    import nativo

    if nativo.usa_cpp():
        from .histerese_cpp import histerese_cpp

        saida = histerese_cpp(*args)
        if saida is not None:
            return saida
    return _histerese_python(*args)


def _histerese_python(sementes, tinta_semente, candidatos, elegivel, d_toque=2.0, d_continua=8.0,
                      ang_toque=30.0, ang_continua=20.0, usa_direcao=True, janela=7, max_iter=15):
    """O laço original, em Python: o gabarito do C++."""
    forma = tinta_semente.shape
    campo_c = np.zeros(forma, np.float32)
    campo_s = np.zeros(forma, np.float32)
    massa = np.zeros(forma, np.float32)
    for t in sementes:
        _carimba(campo_c, campo_s, massa, t)

    # Direção média de cada candidato, em ângulo dobrado, normalizada.
    dir_cand = np.zeros((len(candidatos), 2))
    for i, t in enumerate(candidatos):
        c, s = _tangentes(t)
        v = np.array([c.mean(), s.mean()]) if len(c) else np.zeros(2)
        n = np.hypot(*v)
        dir_cand[i] = v / n if n > 1e-6 else 0.0

    lim_toque = np.cos(np.deg2rad(2 * ang_toque))
    lim_continua = np.cos(np.deg2rad(2 * ang_continua))

    aceita = tinta_semente.copy()
    aceito = np.zeros(len(candidatos), dtype=bool)
    iteracao = np.full(len(candidatos), -1)
    pendentes = np.flatnonzero(elegivel)

    for it in range(max_iter):
        dist = distance_transform_edt(~aceita)
        k = (janela, janela)
        soma_c = cv2.boxFilter(campo_c, -1, k, normalize=False)
        soma_s = cv2.boxFilter(campo_s, -1, k, normalize=False)
        soma_m = cv2.boxFilter(massa, -1, k, normalize=False)

        def concorda(pontos, i, limiar):
            if not usa_direcao:
                return True
            y, x = pontos[:, 0], pontos[:, 1]
            c, s, m = soma_c[y, x].sum(), soma_s[y, x].sum(), soma_m[y, x].sum()
            if m < 1:
                return False
            r = np.hypot(c, s)
            # Linha aceita ambígua ali (cruzamento, folhagem): não decide por ela.
            if r / m < 0.5:
                return False
            return (dir_cand[i] @ np.array([c, s]) / r) >= limiar

        novos = []
        for i in pendentes:
            p = candidatos[i].pontos
            d = dist[p[:, 0], p[:, 1]]
            toque = d <= d_toque
            if toque.any() and concorda(p[toque], i, lim_toque):
                novos.append(i)
                continue
            pontas = p[[0, -1]]
            dp = d[[0, -1]]
            perto = dp <= d_continua
            if perto.any() and concorda(pontas[perto], i, lim_continua):
                novos.append(i)

        if not novos:
            break
        for i in novos:
            t = candidatos[i]
            aceito[i] = True
            iteracao[i] = it
            aceita[t.pontos[:, 0], t.pontos[:, 1]] = True
            _carimba(campo_c, campo_s, massa, t)
        pendentes = np.setdiff1d(pendentes, novos)

    return aceito, iteracao
