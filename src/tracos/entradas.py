"""
As quatro imagens de linha sugeridas pelo orientador (reunião de 2026-10).

Cada uma responde a uma pergunta diferente sobre onde estão as linhas:

    xdog_original   XDoG sobre a foto. Dá a POSIÇÃO das linhas com precisão,
                    mas marca textura junto
    xdog_borrada    XDoG sobre a foto borrada por gaussiana. Menos linha,
                    porque o borramento apaga textura fina
    xdog_edgeaware  XDoG sobre a foto filtrada pelo domain transform NC. Borra
                    DENTRO das regiões sem atravessar as bordas, então deveria
                    apagar textura e preservar contorno
    pencil          `cv2.pencilSketch`. Derivado do domain transform no OpenCV,
                    produz outras linhas relevantes

Todas devolvem a saída CONTÍNUA em [0, 1], com tinta perto de 0 — a mesma
convenção do `src/xdog.py`. Binarizar é decisão de quem chama.

Ressalva sobre `xdog_borrada`: borrar com σ_b e depois aplicar XDoG com σ equivale
a um XDoG cujas duas gaussianas são sqrt(σ² + σ_b²) e sqrt((kσ)² + σ_b²). É
quase um XDoG de σ maior, com a razão entre as gaussianas encolhida em direção
a 1. Medido em 2026-09-23 que o XDoG de σ maior ainda dispara em folhagem. A
Etapa 1 mede se esta entrada traz algo além disso.
"""

from __future__ import annotations

import cv2
import numpy as np

__all__ = [
    "SIGMA_XDOG",
    "PHI_XDOG",
    "para_cinza",
    "xdog_original",
    "xdog_borrada",
    "filtra_edgeaware",
    "xdog_edgeaware",
    "pencil",
]

# Os parâmetros escolhidos por inspeção visual em 2026-09-28 sobre as 16 cenas.
SIGMA_XDOG = 0.5
PHI_XDOG = 10


def para_cinza(foto_rgb):
    """RGB float em [0, 1] → luminância float32 em [0, 1], como em `baseline_xdog.py`."""
    bgr = (np.clip(foto_rgb, 0, 1) * 255).astype(np.uint8)[:, :, ::-1]
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0


def _xdog(cinza, sigma, phi, bruta=False):
    """
    Saída do XDoG, ou a resposta DoG antes do limiar se `bruta`.

    A resposta bruta serve para ORDENAR pixels: a saída do XDoG satura em 1,0
    e cria empates que tornam o corte por quantil inútil (ver `xdog.dog`).
    """
    from xdog import dog, xdog  # módulo de topo em src/, como em atributos.py

    cinza = cinza.astype(np.float32)
    return dog(cinza, sigma) if bruta else xdog(cinza, sigma, phi)


def xdog_original(foto_rgb, sigma=SIGMA_XDOG, phi=PHI_XDOG, bruta=False):
    """XDoG sobre a foto. Equivale às saídas de `baseline_xdog_conjunto.py`."""
    return _xdog(para_cinza(foto_rgb), sigma, phi, bruta)


def xdog_borrada(foto_rgb, sigma_borrado, sigma=SIGMA_XDOG, phi=PHI_XDOG, bruta=False):
    """XDoG sobre a foto borrada por gaussiana de desvio `sigma_borrado` px."""
    cinza = para_cinza(foto_rgb)
    borrada = cv2.GaussianBlur(cinza, (0, 0), sigma_borrado)
    return _xdog(borrada, sigma, phi, bruta)


def filtra_edgeaware(foto_rgb, sigma_s, sigma_r):
    """
    Foto filtrada pelo domain transform, realização NC.

    Usa o port de `src/dt/nc.py`, validado bit a bit contra a implementação de
    referência. Filtra em cor, como o `NC.m`, e só depois converte para cinza.
    """
    from dt import nc

    filtrada = nc(np.asarray(foto_rgb, dtype=np.float64), sigma_s, sigma_r)
    return para_cinza(filtrada)


def xdog_edgeaware(
    foto_rgb, sigma_s, sigma_r, sigma=SIGMA_XDOG, phi=PHI_XDOG, filtrada=None, bruta=False
):
    """
    XDoG sobre a foto filtrada edge-aware.

    `filtrada` permite reusar uma filtragem já feita: o NC custa ~13 s em
    1500×2000 e o XDoG em cima custa centésimos.
    """
    if filtrada is None:
        filtrada = filtra_edgeaware(foto_rgb, sigma_s, sigma_r)
    return _xdog(filtrada, sigma, phi, bruta)


def pencil(foto_rgb, sigma_s=10, sigma_r=0.30, shade_factor=0.05):
    """
    `cv2.pencilSketch`, saída em tons de cinza.

    Padrão = `pencil_sketch_s10_r03.png`, o melhor resultado por inspeção visual
    registrado em 2026-09-06. Inferido pelo tempo de execução, não verificado no
    código-fonte, que o OpenCV usa a realização recursiva (RF) por dentro.
    """
    bgr = (np.clip(foto_rgb, 0, 1) * 255).astype(np.uint8)[:, :, ::-1]
    cinza, _ = cv2.pencilSketch(bgr, sigma_s=sigma_s, sigma_r=sigma_r, shade_factor=shade_factor)
    return cinza.astype(np.float32) / 255.0
