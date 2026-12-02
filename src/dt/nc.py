"""
Port em Python da realização NC do domain transform.

Tradução de `matlab/NC.m` (Gastal e Oliveira, SIGGRAPH 2011), com uma diferença
deliberada: além da imagem filtrada, esta versão devolve os **mapas de fator de
normalização** de cada passagem do filtro. Esses mapas são o objeto de estudo do
trabalho e a implementação de referência os descarta internamente.

O fator de normalização
-----------------------
Em `NC.m`, dentro de `TransformedDomainBoxFilter_Horizontal`:

    F(:,:,c) = (SAT(b) - SAT(a)) ./ (u_idx - l_idx);

O denominador `u_idx - l_idx` é a contagem inteira de quantos pixels caíram
dentro da janela do filtro no domínio transformado. Não é uma soma contínua de
pesos. Onde o domínio foi esticado por muitas bordas, poucos índices cabem entre
os limites e a contagem é baixa; em região lisa a contagem é alta.

Não existe UM fator de normalização
-----------------------------------
Com `num_iterations = 3` (o padrão), o filtro faz três iterações de duas
passagens cada — uma horizontal e uma vertical. São **seis mapas por chamada**, e
o raio da janela encolhe a cada iteração, de modo que cada mapa está numa escala
e numa faixa numérica diferentes. Ver `NormalizationMap`.

Orientação dos mapas
--------------------
A passagem vertical do `NC.m` é feita sobre a imagem transposta. Os mapas
verticais são transpostos de volta antes de serem devolvidos, de modo que
**todos os seis mapas saem na orientação da imagem de entrada**, com shape
`(h, w)` e indexáveis pelas mesmas coordenadas.

Diferenças em relação ao `NC.m`
-------------------------------
1. `NC.m` termina com `cast(F, class(img))`, devolvendo o tipo da entrada. Este
   port devolve sempre `float64`. Para entrada em ponto flutuante — que é o caso
   do gabarito, gerado com `im2double` — não há diferença numérica. Para entrada
   inteira, o `NC.m` quantizaria a saída e este port não.
2. A busca dos índices dos limites da janela usa `np.searchsorted` em vez do
   `find` incremental do MATLAB. O domínio transformado é estritamente crescente
   ao longo de cada linha (a derivada `dHdx` tem termo constante 1, sempre ≥ 1),
   então a busca binária é válida e dá o mesmo resultado.

Validação em `scripts/valida_port.py`, contra `data/reference/nc_s60_r04.mat`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["nc", "NormalizationMap"]


@dataclass(frozen=True)
class NormalizationMap:
    """
    Um dos mapas de fator de normalização produzidos por uma passagem do filtro.

    Atributos:
        iteration   Índice da iteração, de 0 a num_iterations - 1. A iteração 0
                    usa o maior raio; o raio encolhe nas seguintes.
        direction   "horizontal" ou "vertical". Indica em que direção a janela
                    do filtro se estendeu, não a orientação do array.
        sigma_H     Desvio padrão desta iteração no domínio transformado
                    (Equação 14 do artigo).
        box_radius  Raio da janela no domínio transformado, `sqrt(3) * sigma_H`.
        values      Array `(h, w)` de inteiros, na orientação da imagem de
                    entrada. É a contagem `u_idx - l_idx`. Mínimo teórico 1.
    """

    iteration: int
    direction: str
    sigma_H: float
    box_radius: float
    values: np.ndarray

    def __repr__(self) -> str:
        return (
            f"NormalizationMap(iteration={self.iteration}, "
            f"direction={self.direction!r}, box_radius={self.box_radius:.2f}, "
            f"range=[{self.values.min()}, {self.values.max()}])"
        )


def _box_filter_horizontal(image, xform_domain_position, box_radius):
    """
    Filtro de média com janela no domínio transformado, ao longo das linhas.

    Equivale a `TransformedDomainBoxFilter_Horizontal` do `NC.m`, e devolve
    também o fator de normalização, que lá fica implícito no denominador.

    Devolve `(filtered, counts)`, ambos na orientação de `image`.
    """
    h, w, num_channels = image.shape

    lower_pos = xform_domain_position - box_radius
    upper_pos = xform_domain_position + box_radius

    # Índices dos pixels associados aos limites inferior e superior da janela.
    #
    # O MATLAB varre com `find` incremental porque não tem busca binária
    # vetorizada; aqui `searchsorted` faz o mesmo em O(log w) por coluna. O
    # `side="right"` reproduz o `>` estrito do `find` original: devolve o índice
    # do primeiro elemento estritamente maior que a posição procurada.
    #
    # Se nenhum elemento for maior, `searchsorted` devolve w — que é o papel do
    # `inf` que o `NC.m` concatena ao fim de cada linha.
    lower_idx = np.empty((h, w), dtype=np.intp)
    upper_idx = np.empty((h, w), dtype=np.intp)

    for row in range(h):
        position_row = xform_domain_position[row]
        lower_idx[row] = np.searchsorted(position_row, lower_pos[row], side="right")
        upper_idx[row] = np.searchsorted(position_row, upper_pos[row], side="right")

    # Tabela de somas acumuladas, com uma coluna de zeros à esquerda.
    #
    # Atenção ao deslocamento de índice: a SAT do MATLAB é indexada em base 1 e
    # esta em base 0, de modo que `SAT_matlab(:, j)` corresponde a
    # `sat[:, j - 1]`. Como os índices vindos do `searchsorted` também estão em
    # base 0, os dois deslocamentos se cancelam e a expressão fica idêntica à do
    # original — inclusive o denominador, já que a diferença entre dois índices
    # não depende da base.
    sat = np.zeros((h, w + 1, num_channels), dtype=np.float64)
    sat[:, 1:, :] = np.cumsum(image, axis=1)

    # O fator de normalização. Mínimo teórico 1: o limite inferior nunca passa do
    # próprio pixel e o superior sempre fica pelo menos um índice à frente, já
    # que `box_radius > 0`.
    counts = upper_idx - lower_idx

    rows = np.arange(h)[:, None]
    filtered = (sat[rows, upper_idx, :] - sat[rows, lower_idx, :]) / counts[:, :, None]

    return filtered, counts


def nc(image, sigma_s, sigma_r, num_iterations=3, joint_image=None, return_maps=False):
    """
    Filtro edge-aware domain transform, realização normalized convolution.

    Argumentos:
        image           Imagem de entrada, `(h, w)` ou `(h, w, c)`. Convertida
                        para float64; passe em [0, 1] para casar com o gabarito.
        sigma_s         Desvio padrão espacial, em pixels.
        sigma_r         Desvio padrão de range (tolerância de intensidade).
        num_iterations  Número de iterações. Padrão 3, como no `NC.m`.
        joint_image     Imagem opcional para filtragem conjunta. Se dada, é ela
                        que define onde estão as bordas.
        return_maps     Se True, devolve também os mapas de normalização.

    Devolve:
        `filtered`, ou `(filtered, maps)` se `return_maps`. `maps` é uma lista de
        `2 * num_iterations` objetos `NormalizationMap`, em ordem de execução:
        iteração 0 horizontal, iteração 0 vertical, iteração 1 horizontal, e
        assim por diante.

    Nota sobre σs: é medido em **pixels**, então o mesmo valor produz efeitos
    diferentes conforme a resolução da entrada.
    """
    image_array = np.asarray(image, dtype=np.float64)
    is_grayscale = image_array.ndim == 2
    if is_grayscale:
        image_array = image_array[:, :, None]

    if joint_image is None:
        joint = image_array
    else:
        joint = np.asarray(joint_image, dtype=np.float64)
        if joint.ndim == 2:
            joint = joint[:, :, None]
        if joint.shape[:2] != image_array.shape[:2]:
            raise ValueError(
                "imagem de entrada e imagem conjunta precisam ter a mesma altura e largura"
            )

    height, width = joint.shape[:2]

    # Domain transform (Equação 11 do artigo).
    #
    # Derivadas parciais por diferenças finitas, somadas em norma l1 sobre os
    # canais. A primeira coluna de dIdx e a primeira linha de dIdy ficam em zero,
    # como no original — não há vizinho anterior.
    d_joint_dx = np.diff(joint, axis=1)
    d_joint_dy = np.diff(joint, axis=0)

    dIdx = np.zeros((height, width), dtype=np.float64)
    dIdy = np.zeros((height, width), dtype=np.float64)
    dIdx[:, 1:] = np.abs(d_joint_dx).sum(axis=2)
    dIdy[1:, :] = np.abs(d_joint_dy).sum(axis=2)

    # Derivadas do domínio transformado. O termo constante 1 garante que a
    # integral seja estritamente crescente, que é o que autoriza a busca binária.
    dHdx = 1.0 + (sigma_s / sigma_r) * dIdx
    dVdy = 1.0 + (sigma_s / sigma_r) * dIdy

    ct_H = np.cumsum(dHdx, axis=1)
    # A passagem vertical é feita sobre a imagem transposta, então o domínio
    # vertical também vai transposto.
    ct_V = np.ascontiguousarray(np.cumsum(dVdy, axis=0).T)

    filtered = image_array.copy()
    maps: list[NormalizationMap] = []

    N = num_iterations
    for i in range(N):
        # Sigma desta iteração (Equação 14 do artigo). O raio encolhe a cada
        # iteração, e é por isso que os seis mapas não são comparáveis entre si
        # sem normalização.
        sigma_H_i = sigma_s * np.sqrt(3.0) * (2.0 ** (N - (i + 1))) / np.sqrt(4.0**N - 1.0)
        box_radius = np.sqrt(3.0) * sigma_H_i

        filtered, counts_h = _box_filter_horizontal(filtered, ct_H, box_radius)
        filtered = np.ascontiguousarray(filtered.transpose(1, 0, 2))

        filtered, counts_v = _box_filter_horizontal(filtered, ct_V, box_radius)
        filtered = np.ascontiguousarray(filtered.transpose(1, 0, 2))

        if return_maps:
            maps.append(
                NormalizationMap(i, "horizontal", float(sigma_H_i), float(box_radius), counts_h)
            )
            # counts_v sai na grade transposta; volta para a orientação da imagem.
            maps.append(
                NormalizationMap(i, "vertical", float(sigma_H_i), float(box_radius), counts_v.T)
            )

    if is_grayscale:
        filtered = filtered[:, :, 0]

    return (filtered, maps) if return_maps else filtered
