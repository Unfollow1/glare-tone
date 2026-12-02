"""
Pontuacao de saliencia por traco, e filtro por cobertura de tinta alvo.

O score
-------
Combinacao linear de atributos normalizados por percentil. Peso padrao: so
`persistencia`, porque foi o unico que separou de fato -- medido em 2026-09-28,
AUC 0,188 (62% de separacao), contra 18% a 19% de comprimento, contraste e
coerencia, e 3% de densidade.

A combinacao e deliberadamente uma REGRA LEGIVEL e nao um classificador. O
argumento do trabalho e previsibilidade: mexer pouco num peso tem de mudar pouco
o resultado, numa direcao antecipavel.

O corte por cobertura alvo
--------------------------
Em vez de limiar no score, os tracos sao ordenados por saliencia e aceitos ate a
pagina atingir uma fracao de tinta pedida.

Isso ataca um problema medido em 2026-09-23: com parametro fixo, o XDoG produz
cobertura que varia 2,1x no melhor caso e 6,8x no pior entre as 16 cenas. Com
corte por cobertura, a densidade da pagina passa a ser PARAMETRO e nao
resultado -- que e o que a consistencia entre paineis de um capitulo exige.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt

from .atributos import direcao

__all__ = [
    "PESOS_PADRAO",
    "normaliza_percentil",
    "pontua",
    "mapa_de_dono",
    "filtra_por_cobertura",
    "filtra_com_restricoes",
    "ORIENTACAO_V2",
    "PESOS_V2",
    "pontua_v2",
]

# Só persistência: é o único atributo que separou na medição de 2026-09-28.
PESOS_PADRAO = {"persistencia": 1.0}


def normaliza_percentil(valores, baixo=2.0, alto=98.0):
    """Leva para [0, 1] recortando as caudas, que costumam ser artefato."""
    if len(valores) == 0:
        return valores
    lo, hi = np.percentile(valores, [baixo, alto])
    return np.clip((valores - lo) / max(hi - lo, 1e-9), 0.0, 1.0)


def pontua(atributos, pesos=None):
    """
    Score em [0, 1] por traço. Alto = deve ficar.

    `ATRIBUTOS` guarda, para cada atributo, a direção esperada da TEXTURA. Um
    atributo em que a textura tem valor maior entra invertido, para que o score
    aponte sempre no sentido de "isto é estrutura".
    """
    pesos = pesos or PESOS_PADRAO
    n = len(atributos["centroide"])
    score = np.zeros(n)

    for nome, peso in pesos.items():
        v = normaliza_percentil(atributos[nome])
        if direcao(nome) > 0:  # textura tem valor MAIOR neste atributo
            v = 1.0 - v
        score += peso * v

    total = sum(pesos.values())
    return score / total if total else score


def mapa_de_dono(tracos, binaria, distancia_max=None):
    """
    Atribui cada pixel de tinta ao traço mais próximo.

    Reconstruir a partir do esqueleto desenhando discos perde tinta: medido na
    cena 04, 17,9% da binária viram 9,9% no redesenho, porque o esqueleto de uma
    mancha irregular não a reproduz. Aqui cada pixel da binária é atribuído ao
    traço cujo pixel de esqueleto está mais perto, então **a união de todos os
    traços é exatamente a binária** e nada se perde.

    Devolve `(dono, area)`: `dono` é um mapa de índice de traço + 1, com 0 onde
    não há tinta; `area` é o número de pixels de cada traço.

    `distancia_max` (px): pixels de tinta mais longe que isto de qualquer traço
    ficam SEM dono e saem. Sem o limite — o padrão, mantido para os resultados
    anteriores a 2026-10-12 serem reproduzíveis — um pontinho isolado de ruído a
    40 px de distância ganha um traço como dono e volta quando esse traço é
    aceito. Medido: na cena 05, 21% da tinta do XDoG cru está a mais de 3 px de
    qualquer traço.
    """
    rotulo = _rotulo_tracos(tracos, binaria.shape)

    # Índice do pixel rotulado mais próximo, para cada posição da imagem.
    distancia, (linha, coluna) = distance_transform_edt(rotulo == 0, return_indices=True)
    dono = rotulo[linha, coluna]
    dono[~binaria] = 0
    if distancia_max is not None:
        dono[distancia > distancia_max] = 0

    area = np.bincount(dono.ravel(), minlength=len(tracos) + 1)[1:]
    return dono, area


def _rotulo_tracos(tracos, shape):
    """
    Mapa int32 com i + 1 nos pixels do traço i (o último vence onde dois se cruzam).

    Desde 2026-11-21 (versão compilada, etapa 4), sai do C++ quando a biblioteca carrega
    (`nativo.usa_cpp()`), igual ao do Python (`_rotulo_tracos_python`).
    """
    import nativo

    if nativo.usa_cpp():
        from .atributos_cpp import rotulos_cpp

        rotulo = rotulos_cpp(tracos, shape)
        if rotulo is not None:
            return rotulo
    return _rotulo_tracos_python(tracos, shape)


def _rotulo_tracos_python(tracos, shape):
    """O laço de `mapa_de_dono` em Python: o gabarito do C++."""
    rotulo = np.zeros(shape, np.int32)
    for i, traco in enumerate(tracos):
        pontos = traco.pontos
        rotulo[pontos[:, 0], pontos[:, 1]] = i + 1
    return rotulo


def filtra_por_cobertura(dono, area, score, alvo):
    """
    Aceita traços em ordem decrescente de saliência até `alvo` de tinta.

    Exato e em tempo linear: a área de cada traço já é conhecida, então basta
    acumular na ordem do score e cortar. Devolve `(indices_mantidos, imagem)`.

    O alvo é um TETO. Cena cuja tinta total já é menor que o alvo devolve tudo.
    """
    ordem = np.argsort(-score)
    acumulado = np.cumsum(area[ordem])
    alvo_pixels = alvo * dono.size

    quantos = int(np.searchsorted(acumulado, alvo_pixels)) + 1
    mantidos = ordem[:quantos]

    manter = np.zeros(len(score) + 1, dtype=bool)
    manter[mantidos + 1] = True
    return mantidos, manter[dono]


def filtra_com_restricoes(
    dono, area, score, alvo, comprimentos, comprimento_minimo=0.0, densidade_maxima=None, celula=48
):
    """
    Corte por cobertura alvo, com as duas restrições sugeridas pelo orientador.

    Etapa 3 do plano de 2026-10 — o teste barato das restrições, em nível de
    traço, antes de colocá-las numa otimização.

    comprimento_minimo  traços mais curtos que isto (em px de esqueleto) nunca
                        entram, qualquer que seja o score
    densidade_maxima    fração máxima de tinta em qualquer quadrado de `celula`
                        px. Os traços são aceitos em ordem de score; um traço
                        que faria algum quadrado passar do limite é recusado e
                        o próximo é tentado. É supressão gulosa, e é uma regra
                        que um artista entende: "não mais que D de preto em
                        nenhum pedaço da página"

    Risco medido antes de escrever isto: a densidade local de traços não separa
    textura de estrutura (AUC 0,483, 2026-09-28), e a janela da cena 04 é o traço
    mais denso de todos. Uma densidade máxima pode cortar ornamento.

    Devolve `(indices_mantidos, imagem, recusados_por_densidade)`.
    """
    altura, largura = dono.shape
    alvo_pixels = alvo * dono.size
    candidatos = np.argsort(-score)
    candidatos = candidatos[comprimentos[candidatos] >= comprimento_minimo]

    if densidade_maxima is None:
        acumulado = np.cumsum(area[candidatos])
        quantos = int(np.searchsorted(acumulado, alvo_pixels)) + 1
        mantidos = candidatos[:quantos]
        manter = np.zeros(len(score) + 1, dtype=bool)
        manter[mantidos + 1] = True
        return mantidos, manter[dono], 0

    # Célula de cada pixel de tinta, agrupada por traço.
    colunas_cel = (largura + celula - 1) // celula
    linhas, colunas = np.nonzero(dono)
    dono_px = dono[linhas, colunas] - 1
    cel_px = (linhas // celula) * colunas_cel + (colunas // celula)
    ordem = np.argsort(dono_px, kind="stable")
    dono_px, cel_px = dono_px[ordem], cel_px[ordem]
    inicio = np.searchsorted(dono_px, np.arange(len(score) + 1))

    n_celulas = ((altura + celula - 1) // celula) * colunas_cel
    tinta_por_celula = np.zeros(n_celulas)
    capacidade = densidade_maxima * celula * celula

    mantidos, total, recusados = [], 0, 0
    for i in candidatos:
        celulas = cel_px[inicio[i]:inicio[i + 1]]
        if len(celulas) == 0:
            continue
        unicas, contagem = np.unique(celulas, return_counts=True)
        if np.any(tinta_por_celula[unicas] + contagem > capacidade):
            recusados += 1
            continue
        tinta_por_celula[unicas] += contagem
        mantidos.append(i)
        total += len(celulas)
        if total >= alvo_pixels:
            break

    mantidos = np.array(mantidos, dtype=int)
    manter = np.zeros(len(score) + 1, dtype=bool)
    manter[mantidos + 1] = True
    return mantidos, manter[dono], recusados


# Orientação para a fronteira v2 (traço × ruído), decidida em 2026-10-12: +1 se o
# TRAÇO tem valor maior. Medido em `mede_ruido.py`: persistência separa ruído de
# estrutura, coerência separa ruído de padrão regular, e os três juntos ficam
# equilibrados (58% ruído × traço; 59% contra padrão, 55% contra estrutura).
ORIENTACAO_V2 = {"persistencia": +1, "coerencia": +1, "contraste": +1, "densidade": -1, "comprimento": +1}
PESOS_V2 = {"persistencia": 1.0, "coerencia": 1.0, "contraste": 1.0}


def pontua_v2(atributos, pesos=None):
    """
    Score em [0, 1] por traço para a fronteira traço × ruído. Alto = fica.

    Diferente de `pontua`, que orienta cada atributo pela direção da TEXTURA da
    fronteira antiga — em que tijolo era para sair. Aqui a coerência entra
    direta: padrão regular tem vizinhos alinhados, ruído não.
    """
    pesos = pesos or PESOS_V2
    score = np.zeros(len(atributos["centroide"]))
    for nome, peso in pesos.items():
        v = normaliza_percentil(atributos[nome])
        score += peso * (v if ORIENTACAO_V2[nome] > 0 else 1.0 - v)
    total = sum(pesos.values())
    return score / total if total else score
