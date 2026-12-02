// Versão compilada do pipeline, etapa 6 (2026-11-23): os passos de integra_fluxo (scripts/livre/fluxo.py), a integração
// gaussiana da resposta do FDoG ao longo da tangente, usada pela linha da FDoG e, por ela, pela linha híbrida.
//
// Igual ao Python, que continua sendo o gabarito. Cada passo do Python é uma sequência de operações elemento a elemento
// em float32 sobre a imagem inteira; aqui é a mesma sequência, pixel a pixel, na mesma ordem e sem FMA:
//   avança     px = px + vx * passo   (float32; passo convertido para float32, como o numpy faz com o float do Python)
//   [o Python amostra f em (px, py) com cv2.remap, que continua no OpenCV]
//   acumula    acc = acc + wl * s ; wsum = wsum + wl   (wv = wl * vivo, com vivo todo verdadeiro: sem `aniso`)
//              ix = int(clip(rint(px), 0, w - 1)), iy idem   (rint do numpy = arredondamento ao par; ver indice_rint)
//              n = t[iy, ix]; vira = n_x*v_x + n_y*v_y < 0 (dois produtos e uma soma em float32); v = ±n
// Só o caminho sem `aniso` (o do pipeline); com `aniso`, o Python faz a conta.

#include <cmath>
#include <cstdint>

namespace {
// clip(rint(x), 0, lim): rint ao par, como o numpy. Para 0 <= x < 2^23, (x + 2^23) - 2^23 arredonda ao par no modo
// padrão (o ulp de x + 2^23 é 1); x < 0 dá 0 ou -1 no rint e 0 depois do clip; x >= 2^23 já é inteiro e passa do
// limite. Sem -ffast-math, o compilador não simplifica a soma e a subtração.
inline float indice_rint(float x, float lim) {
    float r;
    if (x < 0.0f) r = 0.0f;
    else if (x >= 8388608.0f) r = x;
    else {
        const float t = x + 8388608.0f;
        r = t - 8388608.0f;
    }
    return r > lim ? lim : r;
}

}  // namespace

extern "C" {

int tcc_fluxo_versao() { return 2; }

int tcc_fluxo_avanca(int64_t n, float* px, float* py, const float* vx, const float* vy, float passo) {
    if (n < 0 || !px || !py || !vx || !vy) return 2;
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        const float ax = vx[i] * passo;
        const float ay = vy[i] * passo;
        px[i] = px[i] + ax;
        py[i] = py[i] + ay;
    }
    return 0;
}

// Fim do passo l (acc, wsum, nova direção) e, com `avanca` != 0, o começo do passo l + 1 (px += v * passo), que só
// depende da direção nova: assim a imagem é percorrida uma vez por passo.
int tcc_fluxo_acumula(int64_t h, int64_t w, float* px, float* py, const float* s, float wl, float* acc,
                      float* wsum, const float* tx, const float* ty, float* vx, float* vy, int avanca, float passo) {
    if (h <= 0 || w <= 0 || !px || !py || !s || !acc || !wsum || !tx || !ty || !vx || !vy) return 2;
    const int64_t n = h * w;
    const float wmax = (float)(w - 1), hmax = (float)(h - 1);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        const float prod = wl * s[i];
        acc[i] = acc[i] + prod;
        wsum[i] = wsum[i] + wl;
        const float rx = indice_rint(px[i], wmax);
        const float ry = indice_rint(py[i], hmax);
        const int64_t q = (int64_t)ry * w + (int64_t)rx;
        float nx = tx[q], ny = ty[q];
        const float a = nx * vx[i];
        const float b = ny * vy[i];
        if (a + b < 0.0f) {
            nx = -nx;
            ny = -ny;
        }
        vx[i] = nx;
        vy[i] = ny;
        if (avanca) {
            const float ax = nx * passo;
            const float ay = ny * passo;
            px[i] = px[i] + ax;
            py[i] = py[i] + ay;
        }
    }
    return 0;
}

}  // extern "C"
