"""Linha híbrida (Seção 4.4; de `scripts/livre/hibrida.py`)."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from linha_fdog import extrai_linha
from tracos.grafo import _comprimentos, extrai_tracos


PADRAO = dict(
    quina_k=6, quina_ang=30.0,       # parte o traço onde a direção vira mais que isso (janela ±k px)
    L_est=30.0, ret_est=0.9,         # pedaço estrutural da FDoG (critério da semente da 27_)
    raio=3.0,                        # tolerância de posição entre as duas linhas
    apoio_est=0.3,                   # fração do pedaço da FDoG com tinta da 27_ por perto
    apoio_borracha=0.2,              # traço da 27_ com menos apoio da FDoG que isso sai
    borracha_em="bruta",             # apoio medido na detecção da FDoG antes do farelo ("tinta": saída final)
    ang_troca=25.0,                  # trecho da 27_ a ≤ raio da estrutura e paralelo a ela sai
    alfa_fino=0.85, r_fino=1.0,      # largura da estrutura: crista + vizinho com |h| ≥ α·|h_crista|
    sobra_min=8,                     # sobra da troca menor que isso (px) sai
    # ajustes de 2026-11-09, depois do veredito do autor (diário):
    escuro_lum=0.20,                 # no escuro (luminância da foto abstraída < isso) a estrutura da FDoG
    escuro_hrel=1.2,                 # entra sem apoio da 27_ se a força relativa média −h/t for ≥ isso
    protege_geo=True,                # traço da 27_ longo e reto (critério da estrutura) não é apagado
    # variante da sessão de consenso (2026-11-10); 0 = desligado, a linha base não muda:
    L_min_27=0.0,                    # traço da 27_ mais curto que isso (px) sai: grão e marca pequena
)


def comprimento(p):
    d = np.diff(p.astype(np.float64), axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def retidao(p, arco=None):
    """Corda / arco. `arco`, se dado, é o comprimento já calculado (o mesmo valor de `comprimento(p)`)."""
    if arco is None:
        arco = comprimento(p)
    if arco == 0:
        return 0.0
    corda = np.hypot(*(p[-1] - p[0]).astype(np.float64))
    return float(corda / arco)


def tangentes(p, k):
    """Direção unitária em cada ponto de uma sequência ordenada (diferença centrada de ±k)."""
    n = len(p)
    i = np.arange(n)
    v = (p[np.minimum(i + k, n - 1)] - p[np.maximum(i - k, 0)]).astype(np.float64)
    nrm = np.hypot(v[:, 0], v[:, 1])
    nrm[nrm == 0] = 1.0
    return v / nrm[:, None]


def parte_nas_quinas(p, k, ang):
    """Divide a sequência onde a direção vira mais que `ang` graus; corta no ponto de maior giro."""
    n = len(p)
    if n < 2 * k + 1:
        return [p]
    pf = p.astype(np.float64)
    idx = np.arange(k, n - k)
    v1 = pf[idx] - pf[idx - k]
    v2 = pf[idx + k] - pf[idx]
    cos = (v1 * v2).sum(1) / np.maximum(np.hypot(v1[:, 0], v1[:, 1]) * np.hypot(v2[:, 0], v2[:, 1]), 1e-9)
    giro = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    rot, m = ndi.label(giro > ang)
    if m == 0:
        return [p]
    cortes = [int(idx[np.flatnonzero(rot == j)[np.argmax(giro[rot == j])]]) for j in range(1, m + 1)]
    pedacos, ini = [], 0
    for c in cortes:
        pedacos.append(p[ini:c + 1])
        ini = c
    pedacos.append(p[ini:])
    return [q for q in pedacos if len(q) >= 2]


def apoio(p, perto):
    """Fração dos pontos de `p` em `perto` (= `dist <= raio`, de `perto_de`)."""
    return float(perto[p[:, 0], p[:, 1]].mean())


def perto_de(mascara, raio):
    """`distance_transform_edt(~mascara) <= raio`, sem a transformada (versão compilada, etapa 6, 2026-11-23): o pixel
    está a até `raio` de um pixel da máscara se algum deles cai no disco de raio `raio` em volta dele, medido com a mesma
    conta do scipy (raiz de dy² + dx² em float64). A dilatação do OpenCV com esse disco dá o mesmo bool, e o que fica
    fora da imagem não conta, nos dois. Máscara vazia: a transformada, como antes."""
    if not mascara.any():
        return ndi.distance_transform_edt(~mascara) <= raio
    r = int(np.floor(raio))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disco = (np.sqrt((yy * yy + xx * xx).astype(np.float64)) <= raio).astype(np.uint8)
    return cv2.dilate(mascara.astype(np.uint8), disco) > 0


def hibrida(bgr, a27, p=None, devolve_diag=False, lum=None):
    """
    Tinta (bool) da linha híbrida. `a27`: tinta (bool) da 27_ na mesma resolução da foto.
    `lum`: luminância da foto abstraída (`lum_abstraida`); sem ela, a regra do escuro fica desligada.
    """
    p = dict(PADRAO, **(p or {}))
    fdog, mapas = extrai_linha(bgr, devolve_mapas=True)
    h, t_loc = mapas["h"], mapas["t"]
    forma = fdog.shape
    no_escuro = lum is not None and p["escuro_lum"] is not None
    perto_a27 = perto_de(a27, p["raio"])
    # o que a FDoG "vê" para a borracha: a detecção antes da remoção de farelo (com a saída final só,
    # a borracha apagava letra de letreiro, que a FDoG perde por ser componente pequena)
    vista = fdog | mapas["banda_bruta"] if p["borracha_em"] == "bruta" else fdog
    perto_fdog = perto_de(vista, p["raio"])

    # 1. estrutura da FDoG: pedaços longos e quase retos com apoio da 27_
    tr_f, _, _ = extrai_tracos(fdog, comprimento_minimo=p["L_est"], area_minima=0)
    est_esq = np.zeros(forma, bool)
    escuro_esq = np.zeros(forma, bool)       # só para o diagnóstico
    tan_est = np.zeros(forma + (2,), np.float32)
    n_est = n_escuro = 0
    for t in tr_f:
        for q in parte_nas_quinas(t.pontos, p["quina_k"], p["quina_ang"]):
            if comprimento(q) < p["L_est"] or retidao(q) < p["ret_est"]:
                continue
            if apoio(q, perto_a27) < p["apoio_est"]:
                # sem apoio da 27_: só entra no escuro, onde o branco da 27_ é falha de detecção
                # (escadas da 05 e da 08), e se for forte para o limiar local
                if not no_escuro:
                    continue
                y, x = q[:, 0], q[:, 1]
                if lum[y, x].mean() >= p["escuro_lum"]:
                    continue
                if (-h[y, x] / np.maximum(t_loc[y, x], 1e-6)).mean() < p["escuro_hrel"]:
                    continue
                escuro_esq[y, x] = True
                n_escuro += 1
            est_esq[q[:, 0], q[:, 1]] = True
            tan_est[q[:, 0], q[:, 1]] = tangentes(q, p["quina_k"])
            n_est += 1
    if est_esq.any():
        d_est, (ey, ex) = ndi.distance_transform_edt(~est_esq, return_indices=True)
    else:
        d_est = np.full(forma, np.inf)
        ey, ex = np.zeros(forma, np.intp), np.zeros(forma, np.intp)
    fino = est_esq | (fdog & (d_est <= p["r_fino"]) & (h <= p["alfa_fino"] * h[ey, ex]))

    # 2. traços da 27_ (o mesmo código de traço que a gerou)
    tr_a, _, _ = extrai_tracos(a27, comprimento_minimo=0, area_minima=0)
    dono = np.full(forma, -1, np.int32)        # traço dono de cada pixel do esqueleto
    apagado = np.zeros(len(tr_a), bool)
    trocado_esq = np.zeros(forma, bool)
    cos_troca = np.cos(np.deg2rad(p["ang_troca"]))
    # comprimento de cada traço calculado uma vez, pelo C++ da etapa 3 quando há (o mesmo valor de t.comprimento e de
    # comprimento(q); versão compilada, etapa 6, 2026-11-23)
    comps = _comprimentos(tr_a)
    for i, t in enumerate(tr_a):
        q = t.pontos
        dono[q[:, 0], q[:, 1]] = i
        if comps[i] < p["L_min_27"]:
            apagado[i] = True                   # variante "menos textura": traço curto sai
            continue
        geo = p["protege_geo"] and comps[i] >= p["L_est"] and retidao(q, comps[i]) >= p["ret_est"]
        if not geo and apoio(q, perto_fdog) < p["apoio_borracha"]:
            apagado[i] = True                   # borracha: onde a FDoG é branca
            continue
        perto = d_est[q[:, 0], q[:, 1]] <= p["raio"]
        if perto.any():
            tq = tangentes(q, p["quina_k"])
            te = tan_est[ey[q[:, 0], q[:, 1]], ex[q[:, 0], q[:, 1]]]
            paralelo = np.abs((tq * te).sum(1)) >= cos_troca
            sel = perto & paralelo
            trocado_esq[q[sel, 0], q[sel, 1]] = True

    # pixel de tinta da 27_ -> ponto de esqueleto mais próximo (a ≤ 2,5 px) -> decisão do traço
    d_esq, (sy, sx) = ndi.distance_transform_edt(dono < 0, return_indices=True)
    tem_dono = a27 & (d_esq <= 2.5)
    dono_px = np.where(tem_dono, dono[sy, sx], -1)
    sai_borracha = tem_dono & apagado[np.maximum(dono_px, 0)] & (dono_px >= 0)
    sai_troca = tem_dono & trocado_esq[sy, sx] & ~sai_borracha

    # órfãos (pontos soltos, borrões): decisão pela componente inteira
    rot, n = ndi.label(a27, structure=np.ones((3, 3)))
    if n:
        area = np.bincount(rot.ravel(), minlength=n + 1)
        com_apoio = np.bincount(rot.ravel(), weights=perto_fdog.ravel(), minlength=n + 1)
        fraca = (com_apoio / np.maximum(area, 1)) < p["apoio_borracha"]
        fraca[0] = False
        sai_borracha |= a27 & ~tem_dono & fraca[rot]

    resto = a27 & ~sai_borracha & ~sai_troca
    # sobra pequena que a troca deixou ao lado da estrutura
    rot2, n2 = ndi.label(resto, structure=np.ones((3, 3)))
    if n2:
        area2 = np.bincount(rot2.ravel(), minlength=n2 + 1)
        perto_est = np.bincount(rot2.ravel(), weights=(d_est <= p["raio"] + 2).ravel(), minlength=n2 + 1) > 0
        sobra = (area2 < p["sobra_min"]) & perto_est
        sobra[0] = False
        sai_sobra = sobra[rot2]
        resto &= ~sai_sobra
        sai_troca |= sai_sobra & a27

    tinta = resto | fino
    if not devolve_diag:
        return tinta
    info = {
        "n_estrutura": n_est, "n_escuro": n_escuro,
        "tinta_27": float(a27.mean()), "tinta_fdog": float(fdog.mean()), "tinta_hibrida": float(tinta.mean()),
        "frac_borracha": float(sai_borracha.sum() / max(a27.sum(), 1)),
        "frac_troca": float(sai_troca.sum() / max(a27.sum(), 1)),
        "frac_estrutura": float(fino.sum() / max(tinta.sum(), 1)),
        "largura_estrutura": float(fino.sum() / max(est_esq.sum(), 1)),
        "largura_hibrida": float(tinta.sum() / max(skeletonize(tinta).sum(), 1)),
    }
    diag = np.full(forma + (3,), 255, np.uint8)
    diag[resto] = (0, 0, 0)
    diag[sai_borracha] = (40, 40, 230)          # vermelho (BGR)
    diag[sai_troca] = (230, 150, 40)            # azul
    diag[fino] = (40, 170, 40)                  # verde
    diag[fino & perto_de(escuro_esq, p["r_fino"])] = (200, 40, 200)  # magenta: no escuro
    return tinta, diag, info
