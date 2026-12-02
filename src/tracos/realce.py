"""
Realce de detalhe antes do XDoG — unsharp masking.

Proposta do usuário em 2026-10-12: intensificar as altas frequências da foto
antes de procurar linhas, para que linhas fracas apareçam, e deixar a emenda,
a persistência e as restrições limparem o excesso.

    realçada = foto + ganho · (foto − passa_baixa(foto))

O passa-baixa NÃO extrai o detalhe: ele guarda iluminação e formas grandes. O
detalhe é o resto, `foto − passa_baixa(foto)`. É a decomposição base/detalhe
de `CONTEXTO-TCC.md`, seção 4.

Dois passa-baixas:

    gaussiano   borra tudo por igual. Cria HALO: cada borda forte ganha uma
                faixa clara e uma escura ao lado, que o XDoG pode ler como
                linha dupla
    edge-aware  NC do domain transform. Borra dentro das regiões e não
                atravessa bordas, então o detalhe não carrega halo. É a
                aplicação de manipulação de detalhe do próprio artigo do
                Gastal e Oliveira

Ressalva: Fourier não distingue linha de textura. Junta de tijolo e folha
também são alta frequência, e também são realçadas.

Entrada e saída: RGB float em [0, 1].
"""

from __future__ import annotations

import cv2
import numpy as np

__all__ = ["realce_gaussiano", "realce_edgeaware"]


def realce_gaussiano(foto_rgb, sigma, ganho):
    """Unsharp mask clássico, com gaussiana de desvio `sigma` px."""
    foto = np.asarray(foto_rgb, dtype=np.float32)
    base = cv2.GaussianBlur(foto, (0, 0), sigma)
    return np.clip(foto + ganho * (foto - base), 0.0, 1.0)


def realce_edgeaware(foto_rgb, sigma_s, sigma_r, ganho):
    """Unsharp mask com o NC como passa-baixa — sem halo nas bordas fortes."""
    from dt import nc

    foto = np.asarray(foto_rgb, dtype=np.float64)
    base = nc(foto, sigma_s, sigma_r)
    return np.clip(foto + ganho * (foto - base), 0.0, 1.0)
