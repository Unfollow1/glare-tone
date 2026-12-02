"""
O pipeline do glare tone, da foto às camadas de linha, tom e preto sólido (Algoritmo 3.1 da monografia).

Cada etapa chama as funções que produziram os resultados da monografia, com os parâmetros finais. As etapas foram
escritas em pastas durante o trabalho; aqui passam em memória, com as mesmas conversões: a foto abstraída é
gravada em 8 bits e relida (as etapas seguintes usam essa versão), e a foto em cinza é a do PIL onde o código
original lia a foto com `convert("L")` e a do OpenCV onde lia com `cv2.imread`.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageOps

import hibrida as HB
import linha_pos as LP
import tom_preto as T
import tom_regiao as TR
from linha_xdog_aux import cobertura_por_traco, detecta, nota_dos_tracos
from superpixels import slic
from tracos import entradas as E
from tracos import extrai_tracos
from tracos.abstracao import abstrai, linhas_da_abstracao
from tracos.atributos import calcula, media_por_traco
from tracos.histerese import histerese
from tracos.realce import realce_gaussiano
from tracos.saliencia import mapa_de_dono, normaliza_percentil, pontua_v2
from xdog import xdog

MAIOR_LADO = 2000          # os σ do pipeline são em pixels e foram ajustados nesta resolução


def normaliza(imagem):
    """Foto do usuário → RGB uint8 com o maior lado de 2000 px (Lanczos; a foto menor é ampliada)."""
    imagem = ImageOps.exif_transpose(imagem).convert("RGB")
    w0, h0 = imagem.size
    fator = MAIOR_LADO / max(w0, h0)
    if fator != 1.0:
        imagem = imagem.resize((round(w0 * fator), round(h0 * fator)), Image.LANCZOS)
    return np.asarray(imagem)


def _oito_bits(img):
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def abstracao(foto_f, sigma_r):
    """NC do domain transform aplicado três vezes, com σs = 20 (cada aplicação faz as N = 3 iterações do filtro)."""
    for _, A in abstrai(foto_f, 20, sigma_r, 3):
        pass
    return A


def _manter(tracos, sel):
    m = np.zeros(len(tracos) + 1, dtype=bool)
    m[1:] = sel
    return m


def linha_do_xdog(foto_rgb, A, A8, Ab8):
    """Camada de padrão, detecção, limpeza por traço e região, e histerese por traço (Seção 4.2)."""
    foto_f = foto_rgb.astype(np.float64) / 255.0
    foto_L = np.asarray(Image.fromarray(foto_rgb).convert("L")).astype(np.float64) / 255.0
    passos = {}

    # camada de padrão: traços do XDoG cru com coerência ≥ 0,5
    cru = E.xdog_original(foto_f) < 0.5
    abstrata = linhas_da_abstracao(A)
    tracos, _, _ = extrai_tracos(cru, comprimento_minimo=0.0, area_minima=0)
    coer = calcula(tracos, cru, foto_L)["coerencia"]
    dono, _ = mapa_de_dono(tracos, cru, distancia_max=3)
    base = abstrata | _manter(tracos, coer >= 0.5)[dono]
    padrao = base & ~abstrata
    passos.update(xdog_cru=cru, linhas_abstracao=abstrata, padrao=base)

    # detecção: XDoG (φ 25, ε 0,01) sobre a foto abstraída realçada, unida à camada de padrão
    A_f = A8.astype(np.float64) / 255.0
    X = (xdog(E.para_cinza(realce_gaussiano(A_f, 2.0, 1)), E.SIGMA_XDOG, 25, epsilon=0.01) < 0.5) | padrao
    passos["deteccao"] = X

    # limpeza por traço e por região: nota do traço, SLIC de 400, metade traço e metade superpixel, corte 0,30
    tracos, _, _ = extrai_tracos(X, comprimento_minimo=0.0, area_minima=0)
    atrib = calcula(tracos, X, foto_L)
    gx = cv2.Sobel(foto_L.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(foto_L.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    g = media_por_traco(tracos, cv2.boxFilter(np.hypot(gx, gy), -1, (17, 17)))
    nota = (3 * pontua_v2(atrib) + normaliza_percentil(g)) / 4
    fragmento = (atrib["comprimento"] < 6.0) & (atrib["coerencia"] < 0.4)
    rotulo = slic(A8, n_segments=400, compactness=10, start_label=0)
    c = np.round(atrib["centroide"]).astype(int)
    regiao = rotulo[np.clip(c[:, 0], 0, rotulo.shape[0] - 1), np.clip(c[:, 1], 0, rotulo.shape[1] - 1)]
    peso = atrib["comprimento"]
    nota_reg = np.zeros(rotulo.max() + 1)
    for r in range(len(nota_reg)):
        sel = regiao == r
        if sel.any():
            ordem = np.argsort(nota[sel])
            acum = np.cumsum(peso[sel][ordem])
            nota_reg[r] = nota[sel][ordem][np.searchsorted(acum, acum[-1] / 2)]
    dono, _ = mapa_de_dono(tracos, X, distancia_max=3)
    alfa = 0.5
    final = (1 - alfa) * nota + alfa * nota_reg[regiao]
    semente = _manter(tracos, (final >= 0.30) & ~fragmento)[dono]
    passos["limpeza"] = semente

    # histerese por traço: candidatos do XDoG sobre a abstração branda (σr 0,1)
    binaria = detecta(Ab8.astype(np.float64) / 255.0)
    passos["candidatos"] = binaria
    tracos_s, _, _ = extrai_tracos(semente, comprimento_minimo=0.0, area_minima=0)
    perto_semente = cv2.dilate(semente.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    tracos, _, _ = extrai_tracos(binaria, comprimento_minimo=0.0, area_minima=0)
    nota, fragmento, atrib = nota_dos_tracos(tracos, binaria, foto_L)
    cobertura = cobertura_por_traco(tracos, perto_semente)
    dono, _ = mapa_de_dono(tracos, binaria, distancia_max=3)
    elegivel = (cobertura < 0.5) & ~fragmento & (nota >= 0.30)
    # semente geométrica: longo (≥ 30) e reto (retidão ≥ 0,9), com nota ≥ 0,15, entra sem encostar
    altas = ((cobertura < 0.5) & ~fragmento & (nota >= 0.15) & (atrib["comprimento"] >= 30)
             & (atrib["retidao"] >= 0.90))
    sementes = tracos_s + [tracos[i] for i in np.flatnonzero(altas)]
    tinta_semente = semente | _manter(tracos, altas)[dono]
    aceito, _ = histerese(sementes, tinta_semente, tracos, elegivel & ~altas, usa_direcao=True)
    aceito |= altas
    linha = semente | _manter(tracos, aceito)[dono]
    passos["histerese"] = linha
    return linha, passos


def pos_processamento(linha, foto_bgr, abs_bgr):
    """Prolonga a ponta reta dos traços longos enquanto a foto mostra a borda; apaga a linha que está no céu."""
    p = dict(LP.PADRAO)
    gray = cv2.cvtColor(foto_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    lum = cv2.cvtColor(abs_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    ponte = np.zeros(linha.shape, np.uint8)
    for a, b, _ in LP.extensions(linha, gray, p):
        cv2.line(ponte, (int(round(a[1])), int(round(a[0]))), (int(round(b[1])), int(round(b[0]))), 1,
                 p["largura_ext"])
    nova = linha | ((ponte > 0) & ~linha)
    nova &= ~LP.sky_cleanup(nova, abs_bgr, lum, p)
    return nova


def tom_e_preto(abs_bgr, linha):
    """Preto sólido, classes de tom por região (híbrido, mínimo de branco de 45%), retícula e composição (Cap. 5)."""
    p = dict(TR.DEFAULTS, **TR.CONGELADO)
    lum = cv2.cvtColor(abs_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    f = abs_bgr.astype(np.float32)
    exg = (2 * f[..., 1] - f[..., 2] - f[..., 0]) / np.maximum(f.sum(2), 1.0)     # excesso de verde
    sky = T.sky_mask(abs_bgr, lum)
    preto, _ = T.black_objects(lum, exg, p)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * p["r_grow"] + 1, 2 * p["r_grow"] + 1))
    perto_linha = cv2.dilate(linha.astype(np.uint8), k) > 0
    preto = (cv2.dilate(preto.astype(np.uint8), k) > 0) & (preto | perto_linha)
    classes, expo_k, *_ = TR.tone_classes(p, abs_bgr, lum, linha, sky, preto)
    tinta = np.zeros(lum.shape, bool)
    for c, d in zip((TR.LIGHT, TR.MID, TR.DENSE), p["densities"]):
        tinta |= (classes == c) & T.screen(lum.shape, d, p["period"], p["angle"])
    tinta &= ~preto
    return dict(classes=classes, preto=preto, reticula=tinta, k=expo_k,
                so_tom=T.compose(linha, tinta), final=T.compose(linha, tinta | preto))


def processa(foto_rgb):
    """Foto RGB uint8 já normalizada (`normaliza`) → camadas e etapas intermediárias."""
    foto_f = foto_rgb.astype(np.float64) / 255.0
    foto_bgr = np.ascontiguousarray(foto_rgb[..., ::-1])
    A = abstracao(foto_f, 0.2)
    A8 = _oito_bits(A)
    Ab8 = _oito_bits(abstracao(foto_f, 0.1))
    abs_bgr = np.ascontiguousarray(A8[..., ::-1])
    linha_x, passos = linha_do_xdog(foto_rgb, A, A8, Ab8)
    lum_media = cv2.blur(cv2.cvtColor(abs_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255, (11, 11))
    hib = HB.hibrida(foto_bgr, linha_x, p={}, lum=lum_media)
    linha = pos_processamento(hib, foto_bgr, abs_bgr)
    saida = tom_e_preto(abs_bgr, linha)
    passos.update(abstracao=A8, abstracao_branda=Ab8, hibrida=hib, linha=linha)
    return dict(linha=linha, **saida, passos=passos)
