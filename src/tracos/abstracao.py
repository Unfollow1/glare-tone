"""
Abstração edge-aware antes da detecção de linha — Etapa B do plano de 2026-10-12.

Diagnóstico que motiva: o "ruído" que sobra nas nossas versões é, em boa parte, o
XDoG respondendo a sombreamento e grão DENTRO das superfícies — o que o baseline
do autor transforma em tom, não em linha. Limpar depois de detectar bate num
teto. Aqui se inverte a ordem: simplificar a foto em regiões planas e só então
detectar.

    foto ─► NC repetido k vezes ─► (quantização da luminância, opcional) ─► XDoG

Repetir o NC aproxima a imagem de uma função constante por partes: cada passada
achata mais o interior das regiões, e as bordas com salto maior que σr
sobrevivem. É a abstração de Winnemöller, Olsen e Gooch (2006), com o domain
transform do orientador no lugar do filtro bilateral — e é a sugestão do
orientador ("XDoG sobre imagem filtrada edge-aware"), que em 2026-10-12, com uma
só passada e σr 0,2–0,4, quase não mudou nada (IoU 0,73–0,87 com o XDoG cru).

Quantização: arredonda a luminância em n níveis. Na abstração de Winnemöller ela
serve ao TOM; para LINHA tende a criar contornos de isoluminância em gradientes
suaves — exatamente bordas de sombreamento. Testada mesmo assim, para medir.
"""

from __future__ import annotations

import numpy as np

__all__ = ["abstrai", "quantiza", "linhas_da_abstracao"]


def abstrai(foto_rgb, sigma_s, sigma_r, iteracoes):
    """
    Gerador: devolve (k, imagem) depois de cada passada do NC, k = 1..iteracoes.

    Gerador para que uma varredura de "quantas passadas" não refaça as primeiras.
    Cada passada é uma chamada completa ao `nc` (que já faz 3 iterações internas
    de duas direções).

    Desde 2026-11-20 (versão compilada, etapa 1), o NC é o de C++ quando a
    biblioteca está disponível, igual bit a bit ao Python; `TCC_IMPL=python`
    volta ao Python (ver `src/nativo.py`).
    """
    import nativo
    from dt import nc, nc_cpp

    filtro = nc_cpp if nativo.usa_cpp() else nc
    imagem = np.asarray(foto_rgb, dtype=np.float64)
    for k in range(1, iteracoes + 1):
        imagem = filtro(imagem, sigma_s, sigma_r)
        yield k, imagem


def quantiza(cinza, niveis):
    """Arredonda a luminância em `niveis` patamares iguais em [0, 1]."""
    return np.round(np.clip(cinza, 0, 1) * (niveis - 1)) / (niveis - 1)


def linhas_da_abstracao(abstraida_rgb, niveis=None, sigma=None, phi=None):
    """XDoG sobre a imagem abstraída (opcionalmente quantizada). Devolve binária, True = tinta."""
    from tracos import entradas as E

    cinza = E.para_cinza(abstraida_rgb)
    if niveis:
        cinza = quantiza(cinza, niveis).astype(np.float32)
    sigma = E.SIGMA_XDOG if sigma is None else sigma
    phi = E.PHI_XDOG if phi is None else phi

    from xdog import xdog

    return xdog(cinza, sigma, phi) < 0.5
