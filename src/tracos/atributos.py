"""
Atributos por traco, para decidir o que fica e o que sai.

A limpeza nao pode ser decidida no pixel: junta de argamassa e batente de
janela tem contraste parecido e sao indistinguiveis localmente. No traco da
para calcular atributos de contexto e ranquear.

Os seis atributos, e o que se espera de cada um
-----------------------------------------------
Os quatro primeiros sao convencionais. Os dois do meio -- densidade e
coerencia -- sao a aposta do trabalho, porque medem CONTEXTO e nao a borda em
si:

    comprimento    tamanho do traco. E o unico criterio que o artigo de
                   vetorizacao usa, e medido em 2026-09-28 que nao e criterio
                   semantico
    retidao        distancia entre as pontas dividida pelo comprimento de arco.
                   1 = reta perfeita
    contraste      magnitude media do gradiente da FOTOGRAFIA ao longo do traco
    densidade      fracao de tinta na vizinhanca do traco. Junta de tijolo vive
                   cercada de tinta; batente de janela, nao. E o fator de
                   normalizacao do domain transform aplicado a traco
    coerencia      alinhamento das orientacoes dos tracos vizinhos, em [0, 1].
                   Tijolo tem vizinhos paralelos; folhagem tem vizinhos em
                   todas as direcoes. E o que separa os DOIS tipos de textura
    persistencia   gradiente medio da fotografia BORRADA ao longo do traco.
                   Aresta de objeto continua sendo salto depois de borrar;
                   textura fina tira media e some

Densidade e coerencia juntas dao um plano em que os tres casos se separam:

    densidade baixa                  -> linha isolada   (estrutura)
    densidade alta + coerencia alta  -> textura regular (tijolo, paralelepipedo)
    densidade alta + coerencia baixa -> textura caotica (folhagem)
"""

from __future__ import annotations

import cv2
import numpy as np

__all__ = ["ATRIBUTOS", "mapas_de_contexto", "calcula", "calcula_suporte", "direcao", "media_por_traco"]

# Nome do atributo -> direcao esperada para TEXTURA.
# +1 significa "textura deve ter valor maior"; -1, menor.
ATRIBUTOS = {
    "comprimento": -1,
    "retidao": 0,
    "contraste": 0,
    "densidade": +1,
    "coerencia": +1,
    "persistencia": -1,
}


def mapas_de_contexto(tracos, shape, raio=24):
    """
    Densidade de tinta e coerencia de orientacao, por pixel.

    Ambos saem de filtros de caixa sobre os proprios tracos, entao medem o
    contexto de TRACOS, nao o da imagem bruta.

    A coerencia usa angulo dobrado: orientacao e definida modulo pi, entao uma
    linha a 10 graus e outra a 170 graus sao quase paralelas e precisam somar,
    nao cancelar. Dobrar o angulo faz as duas caírem perto de 20 e 340 graus,
    que somam corretamente.

    Devolve `(densidade, coerencia)`, ambos float32 no shape da imagem.

    Desde 2026-11-20 (versao compilada, etapa 3), os mapas de orientacao saem do
    C++ quando disponivel, iguais aos do Python (`_mapas_orientacao`).
    """
    cos2, sin2, mascara = _mapas_orientacao(tracos, shape)

    k = 2 * raio + 1
    soma_cos = cv2.boxFilter(cos2, -1, (k, k), normalize=False)
    soma_sin = cv2.boxFilter(sin2, -1, (k, k), normalize=False)
    soma_mascara = cv2.boxFilter(mascara, -1, (k, k), normalize=False)

    densidade = soma_mascara / (k * k)
    # Resultante media das orientacoes: 1 se todas paralelas, 0 se isotropicas.
    coerencia = np.hypot(soma_cos, soma_sin) / np.maximum(soma_mascara, 1e-6)

    return densidade, coerencia


def _mapas_orientacao(tracos, shape):
    """C++ quando a biblioteca carrega (`nativo.usa_cpp()`) e a entrada cabe nele; senao o Python."""
    import nativo

    if nativo.usa_cpp():
        from .atributos_cpp import mapas_orientacao_cpp

        mapas = mapas_orientacao_cpp(tracos, shape)
        if mapas is not None:
            return mapas
    return _mapas_orientacao_python(tracos, shape)


def _mapas_orientacao_python(tracos, shape):
    """cos(2θ), sin(2θ) e mascara sobre os pixels dos tracos: o gabarito do C++."""
    cos2 = np.zeros(shape, np.float32)
    sin2 = np.zeros(shape, np.float32)
    mascara = np.zeros(shape, np.float32)

    for traco in tracos:
        pontos = traco.pontos.astype(np.float64)
        if len(pontos) < 2:
            continue

        # Tangente local por diferenca central.
        derivada = np.gradient(pontos, axis=0)
        angulo = np.arctan2(derivada[:, 0], derivada[:, 1])

        linhas = np.clip(pontos[:, 0].astype(int), 0, shape[0] - 1)
        colunas = np.clip(pontos[:, 1].astype(int), 0, shape[1] - 1)

        cos2[linhas, colunas] = np.cos(2 * angulo)
        sin2[linhas, colunas] = np.sin(2 * angulo)
        mascara[linhas, colunas] = 1.0

    return cos2, sin2, mascara


def _mapa_persistencia(cinza, sigma_grosso=6.0):
    """
    Quanto da borda sobrevive a um borramento forte da FOTOGRAFIA.

    Aresta de objeto -- quina de predio, batente de janela -- continua sendo um
    salto de luminancia depois de borrar. Textura fina tira media e some: junta
    de argamassa e tijolo viram uma parede cinza uniforme.

    **Primeira versao media isto pelo XDoG numa escala maior, e saturou em 1,0
    para quase todos os tracos.** Motivo: o XDoG em sigma grande ainda dispara
    em textura -- medido em 2026-09-23, a folhagem vira malha caotica em
    sigma=2.4. Borrar a fotografia antes de derivar nao tem esse problema.
    """
    borrada = cv2.GaussianBlur(cinza.astype(np.float32), (0, 0), sigma_grosso)
    gx = cv2.Sobel(borrada, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(borrada, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def calcula(tracos, binaria, cinza, raio=24, sigma_grosso=6.0):
    """
    Calcula os seis atributos de cada traco.

    `binaria` e a saida binarizada do XDoG; `cinza` e a FOTOGRAFIA original em
    [0, 1], necessaria para o contraste.

    Devolve um dict de arrays, um por atributo, mais `centroide` (n, 2).

    Desde 2026-11-20 (versao compilada, etapa 3), o laco por traco sai do C++
    quando disponivel, igual ao do Python (`_laco_python`).
    """
    shape = binaria.shape
    densidade_mapa, coerencia_mapa = mapas_de_contexto(tracos, shape, raio=raio)

    # Contraste medido na FOTOGRAFIA, nao na saida do filtro: o que interessa e
    # o salto de luminancia que existe na cena.
    gx = cv2.Sobel(cinza.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(cinza.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    gradiente = np.hypot(gx, gy)

    persistencia_mapa = _mapa_persistencia(cinza, sigma_grosso=sigma_grosso)

    return _laco(tracos, shape, gradiente, densidade_mapa, coerencia_mapa, persistencia_mapa)


def _laco(tracos, shape, gradiente, densidade_mapa, coerencia_mapa, persistencia_mapa):
    """C++ quando a biblioteca carrega (`nativo.usa_cpp()`) e a entrada cabe nele; senao o Python."""
    import nativo

    if nativo.usa_cpp():
        from .atributos_cpp import atributos_cpp

        saida = atributos_cpp(tracos, shape, gradiente, densidade_mapa, coerencia_mapa, persistencia_mapa)
        if saida is not None:
            return saida
    return _laco_python(tracos, shape, gradiente, densidade_mapa, coerencia_mapa, persistencia_mapa)


def _laco_python(tracos, shape, gradiente, densidade_mapa, coerencia_mapa, persistencia_mapa):
    """O laco por traco de `calcula`: o gabarito do C++."""
    n = len(tracos)
    saida = {nome: np.zeros(n) for nome in ATRIBUTOS}
    centroide = np.zeros((n, 2))

    for i, traco in enumerate(tracos):
        pontos = traco.pontos
        linhas = np.clip(pontos[:, 0], 0, shape[0] - 1).astype(int)
        colunas = np.clip(pontos[:, 1], 0, shape[1] - 1).astype(int)

        comprimento = traco.comprimento
        ponta_a_ponta = float(
            np.hypot(*(pontos[-1].astype(float) - pontos[0].astype(float)))
        )

        saida["comprimento"][i] = comprimento
        saida["retidao"][i] = ponta_a_ponta / comprimento if comprimento > 0 else 0.0
        saida["contraste"][i] = float(gradiente[linhas, colunas].mean())
        saida["densidade"][i] = float(densidade_mapa[linhas, colunas].mean())
        saida["coerencia"][i] = float(coerencia_mapa[linhas, colunas].mean())
        saida["persistencia"][i] = float(persistencia_mapa[linhas, colunas].mean())

        centroide[i] = pontos.mean(axis=0)

    saida["centroide"] = centroide
    return saida


def media_por_traco(tracos, mapa):
    """
    Média de `mapa` nos pixels de cada traço, como `np.array([mapa[t.pontos[:, 0], t.pontos[:, 1]].mean() for t in
    tracos])` -- a forma em que os scripts da região e da histerese calculam o gradiente integrado de cada traço.

    Desde 2026-11-21 (versão compilada, etapa 4), sai do C++ quando disponível e o mapa é float32, igual à do Python
    (`_media_por_traco_python`).
    """
    return _media_por_traco(tracos, mapa)


def _media_por_traco(tracos, mapa):
    """C++ quando a biblioteca carrega (`nativo.usa_cpp()`) e a entrada cabe nele; senão o Python."""
    import nativo

    if nativo.usa_cpp():
        from .atributos_cpp import medias_cpp

        saida = medias_cpp(tracos, mapa)
        if saida is not None:
            return saida
    return _media_por_traco_python(tracos, mapa)


def _media_por_traco_python(tracos, mapa):
    """A média por traço em Python: o gabarito do C++."""
    return np.array([mapa[t.pontos[:, 0], t.pontos[:, 1]].mean() for t in tracos])


def calcula_suporte(tracos, apoios, raio=2):
    """
    Quanto cada traço é confirmado pelas outras entradas.

    Etapa 2 do plano de 2026-10. Para cada entrada auxiliar (XDoG sobre foto
    borrada, sobre foto filtrada edge-aware, pencilSketch), mede a fração dos
    pixels do traço que têm tinta daquela entrada a até `raio` px. A tolerância
    existe porque cada entrada desloca a linha um pouco: o borramento engrossa e
    desloca, o pencil marca a região escura ao lado da aresta.

    Um traço confirmado por várias entradas tende a ser estrutura; um que só
    existe no XDoG original é candidato a textura — que é o que o borramento e o
    filtro edge-aware removem. É hipótese até ser medido nas ROIs.

    `apoios` é um dict nome -> binária (True = tinta), todas no shape da imagem.
    Devolve dict com `suporte_<nome>` por entrada e `suporte`, a média delas.
    Valor alto = traço confirmado.
    """
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * raio + 1, 2 * raio + 1))
    saida = {}

    for nome, binaria in apoios.items():
        alcance = cv2.dilate(binaria.astype(np.uint8), nucleo) > 0
        valores = np.zeros(len(tracos))
        for i, traco in enumerate(tracos):
            p = traco.pontos
            linhas = np.clip(p[:, 0], 0, alcance.shape[0] - 1).astype(int)
            colunas = np.clip(p[:, 1], 0, alcance.shape[1] - 1).astype(int)
            valores[i] = float(alcance[linhas, colunas].mean())
        saida[f"suporte_{nome}"] = valores

    if apoios:
        saida["suporte"] = np.mean([saida[f"suporte_{n}"] for n in apoios], axis=0)
    return saida


def direcao(nome):
    """
    Direção esperada da TEXTURA num atributo: +1 maior, -1 menor, 0 indefinida.

    Atributos de suporte: textura é MENOS confirmada pelas outras entradas.
    """
    if nome.startswith("suporte"):
        return -1
    return ATRIBUTOS[nome]
