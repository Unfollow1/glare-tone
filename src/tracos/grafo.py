"""
Esqueleto do traco, grafo 8-conexo e decomposicao em tracos.

Implementa a parte de extracao de topologia da Secao 3.1 de Chen et al.
(SIGGRAPH 2026), "2D Gaussian Splatting for Bezier Spline Line Art
Vectorization":

    "we extract its line art skeleton [Zhang and Suen 1984] and construct an
     8-connected graph G over the skeleton pixels"

DESVIOS EM RELACAO AO ARTIGO, deliberados e registrados
-------------------------------------------------------
1. **Sem as afinidades de aprendizado.** O artigo calcula A(i,j) a partir de
   profundidade (Depth Anything) e features semanticas (DINOv2), e usa isso
   para cortar arestas em juncoes. Aqui esse termo nao existe. Resta a regra
   puramente geometrica que o proprio artigo descreve para juncoes de grau 3:

    "estimating local stroke directions from nearby skeleton pixels and
     removing the edge whose opposite angle is closest to pi, favoring
     straight-through continuations"

2. **Juncoes de grau >= 4.** O artigo so descreve a regra geometrica para grau
   3. Aqui as direcoes dos ramos sao pareadas gulosamente por colinearidade, e
   os ramos que sobram sem par sao desligados.

3. **Particao.** O artigo cita Louvain [Blondel et al. 2008] para particionar o
   grafo limpo em subgrafos. Com afinidades uniformes -- que e o que resta sem
   o termo de aprendizado -- Louvain nao tem o que otimizar num grafo quase
   unidimensional. Aqui a particao e por componentes conexas apos o corte das
   juncoes, que e o que a etapa faz de fato quando as afinidades somem. A
   comparacao com Louvain fica em `particiona_louvain`, para medir a diferenca.

4. **Travessia euleriana.** O artigo converte cada subgrafo em grafo euleriano
   [Edmonds e Johnson 1973] e extrai um conjunto minimo de caminhos cobrindo
   todas as arestas. Aqui a cobertura e gulosa, preferindo continuacao reta em
   cada passo. Nao garante minimalidade.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skimage.morphology import remove_small_objects, skeletonize

__all__ = [
    "Traco",
    "esqueletiza",
    "constroi_grafo",
    "resolve_juncoes",
    "cobre_com_caminhos",
    "extrai_tracos",
]

# Metade dos oito vizinhos: evita contar cada aresta duas vezes.
DESLOCAMENTOS = [(0, 1), (1, -1), (1, 0), (1, 1)]


@dataclass
class Traco:
    """
    Um traco: sequencia de pixels do esqueleto, em ordem ao longo da curva.

    Atributos:
        pontos     array (n, 2) de coordenadas (linha, coluna), em ordem
        comprimento  comprimento de arco em pixels, somando passos diagonais
                     como sqrt(2)
    """

    pontos: np.ndarray

    @property
    def comprimento(self) -> float:
        if len(self.pontos) < 2:
            return 0.0
        d = np.diff(self.pontos.astype(np.float64), axis=0)
        return float(np.hypot(d[:, 0], d[:, 1]).sum())

    def __len__(self) -> int:
        return len(self.pontos)


def esqueletiza(binaria, area_minima=0):
    """
    Esqueleto de espessura 1 px, por Zhang e Suen (1984).

    `area_minima` remove componentes pequenas ANTES de afinar -- barato, e
    evita gastar trabalho em respingo. O artigo tambem remove componentes
    conexas pequenas na inicializacao.
    """
    if area_minima > 0:
        # `max_size` remove componentes de tamanho MENOR OU IGUAL ao valor,
        # enquanto o antigo `min_size` removia so as estritamente menores.
        binaria = remove_small_objects(binaria, max_size=area_minima - 1)
    return skeletonize(binaria, method="zhang")


def constroi_grafo(esq):
    """
    Grafo 8-conexo sobre os pixels do esqueleto.

    Devolve:
        coords   (n, 2) coordenadas (linha, coluna) de cada no
        arestas  (m, 2) pares de indices de no, sem repeticao
    """
    altura, largura = esq.shape
    linhas, colunas = np.nonzero(esq)
    n = len(linhas)

    indice = np.full(esq.shape, -1, dtype=np.int64)
    indice[linhas, colunas] = np.arange(n)

    blocos = []
    for dl, dc in DESLOCAMENTOS:
        vl, vc = linhas + dl, colunas + dc
        dentro = (vl >= 0) & (vl < altura) & (vc >= 0) & (vc < largura)

        origem = np.nonzero(dentro)[0]
        destino = indice[vl[dentro], vc[dentro]]

        existe = destino >= 0
        if existe.any():
            blocos.append(np.stack([origem[existe], destino[existe]], axis=1))

    arestas = (
        np.concatenate(blocos) if blocos else np.zeros((0, 2), dtype=np.int64)
    )
    coords = np.stack([linhas, colunas], axis=1)
    return coords, arestas


def _adjacencia(n, arestas):
    """
    Adjacencia em formato CSR, com o id da aresta junto.

    Devolve `(vizinhos, ids, inicio)`, onde os vizinhos do no i ficam em
    `vizinhos[inicio[i]:inicio[i+1]]`.
    """
    if len(arestas) == 0:
        return (
            np.zeros(0, np.int64),
            np.zeros(0, np.int64),
            np.zeros(n + 1, np.int64),
        )

    ambos = np.concatenate([arestas, arestas[:, ::-1]])
    ids = np.concatenate([np.arange(len(arestas)), np.arange(len(arestas))])

    ordem = np.argsort(ambos[:, 0], kind="stable")
    ambos, ids = ambos[ordem], ids[ordem]

    inicio = np.searchsorted(ambos[:, 0], np.arange(n + 1))
    return ambos[:, 1], ids, inicio


def _direcao_do_ramo(no, vizinho, coords, vizinhos, inicio, passos):
    """
    Direcao local de um ramo que sai de `no` por `vizinho`.

    Caminha ate `passos` pixels ramo adentro, sem voltar pelo no de origem, e
    devolve o versor do deslocamento acumulado. E a "local stroke direction"
    que o artigo estima a partir dos pixels vizinhos do esqueleto.
    """
    anterior, atual = no, vizinho
    for _ in range(passos - 1):
        candidatos = vizinhos[inicio[atual] : inicio[atual + 1]]
        candidatos = candidatos[candidatos != anterior]
        if len(candidatos) != 1:
            break  # ponta ou outra juncao: para aqui
        anterior, atual = atual, candidatos[0]

    delta = coords[atual].astype(np.float64) - coords[no].astype(np.float64)
    norma = np.hypot(*delta)
    return delta / norma if norma > 0 else np.zeros(2)


def resolve_juncoes(coords, arestas, passos=6):
    """
    Corta arestas em juncoes, favorecendo continuacao reta.

    Regra do artigo para grau 3: entre os tres ramos, remove aquele cujo
    "angulo oposto" -- o angulo entre os outros dois -- esta mais proximo de
    pi. Dois ramos quase colineares seguem em frente; o terceiro e desligado.

    Para grau >= 4 o artigo nao descreve regra geometrica. Aqui os ramos sao
    pareados gulosamente pelo par mais colinear, e o que sobrar e desligado.

    Devolve o novo array de arestas.
    """
    n = len(coords)
    vizinhos, ids, inicio = _adjacencia(n, arestas)
    grau = np.diff(inicio)

    remover = np.zeros(len(arestas), dtype=bool)

    for no in np.nonzero(grau >= 3)[0]:
        faixa = slice(inicio[no], inicio[no + 1])
        ramos = vizinhos[faixa]
        ramos_id = ids[faixa]

        direcoes = np.array(
            [
                _direcao_do_ramo(no, v, coords, vizinhos, inicio, passos)
                for v in ramos
            ]
        )

        # Colinearidade entre pares: dois ramos continuam um ao outro quando
        # suas direcoes apontam para lados opostos, ou seja produto escalar
        # proximo de -1.
        produto = direcoes @ direcoes.T
        np.fill_diagonal(produto, np.inf)

        livres = set(range(len(ramos)))
        pareados = set()

        while len(livres) >= 2:
            candidatos = sorted(livres)
            sub = produto[np.ix_(candidatos, candidatos)]
            plano = np.argmin(sub)
            i, j = np.unravel_index(plano, sub.shape)
            a, b = candidatos[i], candidatos[j]

            # Só vale como continuacao se os ramos forem de fato quase opostos.
            if produto[a, b] > -0.5:
                break

            pareados.update({a, b})
            livres -= {a, b}

        for k in livres:
            remover[ramos_id[k]] = True

        if not pareados:
            # Nenhum par colinear: a juncao inteira se desfaz, e cada ramo
            # segue como traco proprio.
            for k in range(len(ramos)):
                remover[ramos_id[k]] = True

    return arestas[~remover]


def cobre_com_caminhos(coords, arestas, n):
    """
    Cobre todas as arestas com um conjunto de caminhos.

    Equivale a travessia euleriana do artigo, de forma gulosa: comeca pelas
    pontas (grau 1), depois pelas juncoes, e em cada passo escolhe o vizinho
    que melhor continua a direcao atual. Nao garante conjunto minimo.
    """
    vizinhos, ids, inicio = _adjacencia(n, arestas)
    grau = np.diff(inicio)
    usada = np.zeros(len(arestas), dtype=bool)
    pontos = coords.astype(np.float64)

    def anda(partida):
        caminho = [partida]
        atual = partida
        direcao = None

        while True:
            faixa = slice(inicio[atual], inicio[atual + 1])
            cand = vizinhos[faixa]
            cand_id = ids[faixa]

            livre = ~usada[cand_id]
            if not livre.any():
                break
            cand, cand_id = cand[livre], cand_id[livre]

            if direcao is None or len(cand) == 1:
                escolha = 0
            else:
                passo = pontos[cand] - pontos[atual]
                norma = np.hypot(passo[:, 0], passo[:, 1])[:, None]
                passo = np.divide(
                    passo, norma, out=np.zeros_like(passo), where=norma > 0
                )
                escolha = int(np.argmax(passo @ direcao))

            proximo = cand[escolha]
            usada[cand_id[escolha]] = True

            delta = pontos[proximo] - pontos[atual]
            norma = np.hypot(*delta)
            if norma > 0:
                direcao = delta / norma

            atual = proximo
            caminho.append(atual)

        return caminho

    caminhos = []
    # Pontas primeiro: um caminho que comeca numa ponta tende a cobrir o traco
    # inteiro. Depois juncoes, e por fim ciclos, que nao tem ponta nem juncao.
    ordem = np.concatenate(
        [
            np.nonzero(grau == 1)[0],
            np.nonzero(grau >= 3)[0],
            np.nonzero(grau == 2)[0],
        ]
    )

    for partida in ordem:
        faixa = slice(inicio[partida], inicio[partida + 1])
        while (~usada[ids[faixa]]).any():
            caminho = anda(partida)
            if len(caminho) > 1:
                caminhos.append(np.array(caminho))
            else:
                break

    return caminhos


def _topologia_python(coords, arestas, passos):
    """
    Juncoes contadas, arestas limpas e caminhos: a parte de `extrai_tracos`
    depois do grafo, em Python. E o gabarito da versao em C++
    (`grafo_cpp.topologia_cpp`, versao compilada, etapa 2, 2026-11-20).
    """
    _, _, inicio = _adjacencia(len(coords), arestas)
    grau = np.diff(inicio)
    juncoes = int((grau >= 3).sum())

    arestas_limpas = resolve_juncoes(coords, arestas, passos=passos)
    caminhos = cobre_com_caminhos(coords, arestas_limpas, len(coords))
    return juncoes, arestas_limpas, caminhos


def _comprimentos(tracos):
    """`Traco.comprimento` de cada traco, calculado uma vez; C++ quando disponivel
    (versao compilada, etapa 3, 2026-11-20), com o mesmo valor."""
    import nativo

    if nativo.usa_cpp():
        from .atributos_cpp import comprimentos_cpp

        valores = comprimentos_cpp(tracos)
        if valores is not None:
            return valores.tolist()
    return [t.comprimento for t in tracos]


def _topologia(coords, arestas, passos):
    """C++ quando a biblioteca carrega (`nativo.usa_cpp()`), senao o Python; a saida e a mesma."""
    import nativo

    if nativo.usa_cpp():
        from .grafo_cpp import topologia_cpp

        return topologia_cpp(coords, arestas, passos)
    return _topologia_python(coords, arestas, passos)


def extrai_tracos(binaria, comprimento_minimo=10.0, area_minima=12, passos=6):
    """
    Pipeline de topologia: binaria -> esqueleto -> grafo -> tracos.

    `comprimento_minimo` e o "Short paths are discarded" do artigo. E o UNICO
    criterio de descarte que o artigo aplica, e por isso e o que este teste
    mede: se comprimento basta para separar o que importa do que nao importa.

    Desde 2026-11-20 (versao compilada, etapa 2), juncoes e caminhos saem do
    C++ quando disponivel, iguais aos do Python (`_topologia`).

    Devolve `(tracos, esqueleto, diagnostico)`.
    """
    esq = esqueletiza(binaria, area_minima=area_minima)
    coords, arestas = constroi_grafo(esq)

    if len(coords) == 0:
        return [], esq, {"nos": 0, "arestas": 0, "juncoes": 0, "cortadas": 0}

    juncoes, arestas_limpas, caminhos = _topologia(coords, arestas, passos)
    cortadas = len(arestas) - len(arestas_limpas)

    tracos = [Traco(coords[c]) for c in caminhos]
    comprimentos = _comprimentos(tracos)
    curtos = sum(1 for c in comprimentos if c < comprimento_minimo)
    tracos = [t for t, c in zip(tracos, comprimentos) if c >= comprimento_minimo]

    diagnostico = {
        "nos": len(coords),
        "arestas": len(arestas),
        "juncoes": juncoes,
        "cortadas": cortadas,
        "caminhos": len(caminhos),
        "descartados_curtos": curtos,
        "tracos": len(tracos),
    }
    return tracos, esq, diagnostico
