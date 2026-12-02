"""
XDoG — extended difference of Gaussians (Winnemoller, Kyprianidis e Olsen, 2012).

E a familia de metodos contra a qual a hipotese do trabalho se opoe: decide por
**magnitude de gradiente**. Serve de baseline.

Codigo extraido de `scripts/baseline_xdog.py` sem alteracao numerica, para ser
reusado pelo script que roda o conjunto inteiro. Verificado que os dois caminhos
produzem os mesmos numeros.

Parametros
----------
sigma    desvio padrao da gaussiana estreita, em PIXELS. Define a escala das
         bordas detectadas. Como e medido em pixels, o mesmo valor produz efeito
         diferente conforme a resolucao da entrada -- por isso o conjunto de
         teste e normalizado antes.
phi      dureza do limiar suave. Baixo da traco cinza e macio; alto da traco
         duro, quase binario.
k        razao entre as duas gaussianas. 1.6 aproxima o laplaciano.
gamma    peso da gaussiana larga. Perto de 1 realca mais as bordas.
epsilon  nivel do limiar.
"""

from __future__ import annotations

import cv2
import numpy as np

__all__ = ["xdog", "dog", "cobertura_de_tinta", "K", "GAMMA", "EPSILON"]

K = 1.6
GAMMA = 0.98
EPSILON = 0.01


def dog(cinza, sigma, k=K, gamma=GAMMA):
    """
    Resposta DoG normalizada pelo pico, antes do limiar suave.

    O XDoG aplica `1 + tanh(...)` e corta em [0, 1]. O corte cria empates: na
    foto borrada, mais de 94% dos pixels saem exatamente em 1,0 (medido na cena
    14 em 2026-10-12). Para ORDENAR pixels por "quão tinta é", use esta resposta,
    que é monotônica com a saída do XDoG onde ela não satura e não tem empates.
    Valor baixo = tinta.
    """
    g1 = cv2.GaussianBlur(cinza, (0, 0), sigma)
    g2 = cv2.GaussianBlur(cinza, (0, 0), sigma * k)

    resposta = g1 - gamma * g2
    pico = resposta.max()
    if pico > 0:
        resposta = resposta / pico
    return resposta


def xdog(cinza, sigma, phi, k=K, gamma=GAMMA, epsilon=EPSILON):
    """XDoG conforme Winnemoller et al. (2012). Entrada e saida em [0, 1]."""
    saida = 1.0 + np.tanh(phi * (dog(cinza, sigma, k, gamma) - epsilon))
    return np.clip(saida, 0.0, 1.0)


def cobertura_de_tinta(img, limiar=0.5):
    """
    Fracao de pixels escuros, em [0, 1].

    Metrica objetiva mais simples para comparar densidade de traco entre metodos
    e contra paineis reais de manga.
    """
    return float(np.mean(img < limiar))
