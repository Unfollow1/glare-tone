// Versão compilada do pipeline, etapa 7 (2026-11-23): o teste de cada ponta de traço em `extensions`
// (scripts/livre/linha_pos.py), o prolongamento de borda reta da linha pós-processada.
//
// O Python continua fazendo o ajuste da reta (SVD do LAPACK) e o teste de retidão (produto de matriz do BLAS), e passa
// para cá, por ponta, o trecho final, a direção d já orientada e a normal n. Daqui em diante, a mesma conta do Python,
// que continua sendo o gabarito (conferido contra o numpy 2.5.2 desta máquina; diário, 2026-11-23):
//   - np.rint(pts + o*n).astype(int): o*n e a soma em float64, arredondamento ao par (nearbyint), depois o clip nos
//     inteiros;
//   - g = gy[q]*n0 + gx[q]*n1: gy e gx em float32 promovidos a float64, dois produtos e uma soma, sem FMA;
//   - np.median: a ordenação e, com n par, a média do numpy dos dois do meio, (0 + ((-0 + a) + b)) / 2, em float64 ou
//     em float32, conforme o array;
//   - comparação de um float32 com um float do Python (degrau_min): no numpy 2 o float do Python vira float32;
//   - np.convolve(~good, ones(m), 'valid'): com o array menor que m, o numpy troca os dois, e nenhuma janela tem m
//     falhas;
//   - média de bool: contagem / n em float64.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

template <typename T>
T soma_dois(T a, T b) {
    return (T)0.0 + (((T)-0.0 + a) + b);
}

template <typename T>
T mediana(std::vector<T>& v) {
    const size_t n = v.size();
    std::sort(v.begin(), v.end());
    if (n % 2 == 1) return v[n / 2];
    return soma_dois(v[n / 2 - 1], v[n / 2]) / (T)2;
}

inline double sinal(double x) { return x > 0 ? 1.0 : (x < 0 ? -1.0 : 0.0); }
inline float sinalf(float x) { return x > 0 ? 1.0f : (x < 0 ? -1.0f : 0.0f); }

inline int64_t prende(int64_t v, int64_t lo, int64_t hi) { return v < lo ? lo : (v > hi ? hi : v); }

struct Ctx {
    int64_t h, w;
    const float *gy, *gx, *blur;
    const uint8_t *ink, *hit_map;
};

// normal_gradient: melhor |g| e o sinal dele, procurando a ±reach ao longo de n
void gradiente_normal(const Ctx& c, const double* pts, int64_t m, const double* n, int reach, std::vector<double>& best,
                      std::vector<double>& sign) {
    best.assign(m, 0.0);
    sign.assign(m, 0.0);
    for (int o = -reach; o <= reach; ++o) {
        const double on0 = (double)o * n[0], on1 = (double)o * n[1];
        for (int64_t i = 0; i < m; ++i) {
            const int64_t y = prende((int64_t)std::nearbyint(pts[2 * i] + on0), 0, c.h - 1);
            const int64_t x = prende((int64_t)std::nearbyint(pts[2 * i + 1] + on1), 0, c.w - 1);
            const double a = (double)c.gy[y * c.w + x] * n[0];
            const double b = (double)c.gx[y * c.w + x] * n[1];
            const double g = a + b;
            if (std::fabs(g) > best[i]) {
                best[i] = std::fabs(g);
                sign[i] = sinal(g);
            }
        }
    }
}

// side_step: luminância a +dist menos a −dist ao longo de n (float32)
void degrau_lateral(const Ctx& c, const double* pts, int64_t m, const double* n, int dist, std::vector<float>& out) {
    out.resize(m);
    const double dn0 = (double)dist * n[0], dn1 = (double)dist * n[1];
    for (int64_t i = 0; i < m; ++i) {
        const int64_t y1 = prende((int64_t)std::nearbyint(pts[2 * i] + dn0), 0, c.h - 1);
        const int64_t x1 = prende((int64_t)std::nearbyint(pts[2 * i + 1] + dn1), 0, c.w - 1);
        const int64_t y2 = prende((int64_t)std::nearbyint(pts[2 * i] - dn0), 0, c.h - 1);
        const int64_t x2 = prende((int64_t)std::nearbyint(pts[2 * i + 1] - dn1), 0, c.w - 1);
        out[i] = c.blur[y1 * c.w + x1] - c.blur[y2 * c.w + x2];
    }
}

// bundled: linha paralela dos dois lados (faixa lo..hi) em mais de `frac` do caminho
bool em_feixe(const Ctx& c, const double* pts, int64_t m, const double* n, int lo, int hi, double frac) {
    if (m <= 0) return false;
    int64_t ambos = 0;
    for (int64_t i = 0; i < m; ++i) {
        bool lados[2] = {false, false};
        for (int s = 0; s < 2; ++s) {
            const int sgn = s == 0 ? 1 : -1;
            for (int o = lo; o <= hi && !lados[s]; ++o) {
                const double k = (double)(sgn * o);
                const int64_t y = prende((int64_t)std::nearbyint(pts[2 * i] + k * n[0]), 0, c.h - 1);
                const int64_t x = prende((int64_t)std::nearbyint(pts[2 * i + 1] + k * n[1]), 0, c.w - 1);
                if (c.ink[y * c.w + x]) lados[s] = true;
            }
        }
        ambos += lados[0] && lados[1];
    }
    return (double)ambos / (double)m > frac;
}

}  // namespace

extern "C" {

int tcc_pos_versao() { return 1; }

// Uma ponta por índice: tail (k pontos y, x em float64, do lado de dentro para a ponta), d e n (2 float64 cada).
// Saída: tipo[t] = 0 (não entra), 1 (encontrou linha) ou 2 (livre); fim[2t], fim[2t+1] = o ponto final.
// 3 se alguma ponta vier vazia (o Python faz a conta).
int tcc_pos_prolonga(const double* tails, const int64_t* offsets, int64_t n_pontas, const double* dirs,
                     const double* normais, int64_t h, int64_t w, const float* gy, const float* gx, const float* blur,
                     const uint8_t* ink, const uint8_t* hit_map, int busca_normal, double grad_min, int degrau_dist,
                     double degrau_min, int ext_max, double frac_grad, int falha_max, double apoio_encontro,
                     double apoio_livre, int ext_min_livre, int feixe_lo, int feixe_hi, double feixe_max,
                     int8_t* tipo, double* fim) {
    if (n_pontas < 0 || h <= 0 || w <= 0 || !gy || !gx || !blur || !ink || !hit_map || !tipo || !fim) return 2;
    for (int64_t t = 0; t < n_pontas; ++t)
        if (offsets[t + 1] - offsets[t] < 1) return 3;
    const Ctx c{h, w, gy, gx, blur, ink, hit_map};
    const float degrau_min_f = (float)degrau_min;
#pragma omp parallel
    {
        std::vector<double> best, sign, prod, pts;
        std::vector<float> step;
        std::vector<uint8_t> good, hit;
#pragma omp for schedule(dynamic, 8)
        for (int64_t t = 0; t < n_pontas; ++t) {
            tipo[t] = 0;
            fim[2 * t] = fim[2 * t + 1] = 0.0;
            const double* tail = tails + 2 * offsets[t];
            const int64_t k = offsets[t + 1] - offsets[t];
            const double* d = dirs + 2 * t;
            const double* n = normais + 2 * t;
            gradiente_normal(c, tail, k, n, busca_normal, best, sign);
            prod.resize(k);
            for (int64_t i = 0; i < k; ++i) prod[i] = sign[i] * best[i];
            std::vector<double> g_own(best);
            const double strength = mediana(g_own);
            const double sgn = sinal(mediana(prod));
            if (strength < grad_min || sgn == 0.0) continue;
            degrau_lateral(c, tail, k, n, degrau_dist, step);
            const float step_own = mediana(step);
            if (std::fabs(step_own) < degrau_min_f || (double)sinalf(step_own) != sgn) continue;
            const double tip0 = tail[2 * (k - 1)], tip1 = tail[2 * (k - 1) + 1];
            // caminho: tip + passo * d, até sair da imagem
            pts.clear();
            for (int s = 1; s <= ext_max; ++s) {
                const double a = (double)s * d[0], b = (double)s * d[1];
                const double py = tip0 + a, px = tip1 + b;
                if (!(py >= 0 && py < (double)(h - 1) && px >= 0 && px < (double)(w - 1))) break;
                pts.push_back(py);
                pts.push_back(px);
            }
            const int64_t m = (int64_t)pts.size() / 2;
            if (m == 0) continue;                      // not inside[0]
            gradiente_normal(c, pts.data(), m, n, busca_normal, best, sign);
            degrau_lateral(c, pts.data(), m, n, degrau_dist, step);
            const double lim = frac_grad * strength;
            good.resize(m);
            hit.resize(m);
            for (int64_t i = 0; i < m; ++i) {
                const float st = step[i];
                good[i] = best[i] >= lim && sign[i] == sgn && (double)sinalf(st) == sgn && std::fabs(st) >= degrau_min_f;
                const int64_t y = (int64_t)std::nearbyint(pts[2 * i]), x = (int64_t)std::nearbyint(pts[2 * i + 1]);
                hit[i] = i < 3 ? 0 : hit_map[y * w + x];
            }
            // primeira janela de falha_max + 1 falhas seguidas
            const int64_t jan = (int64_t)falha_max + 1;
            int64_t stop_fail = m;
            if (m >= jan) {
                int64_t ruins = 0;
                for (int64_t i = 0; i < m; ++i) {
                    ruins += !good[i];
                    if (i >= jan) ruins -= !good[i - jan];
                    if (i >= jan - 1 && ruins >= jan) {
                        stop_fail = i - jan + 1;
                        break;
                    }
                }
            }
            int64_t stop_hit = m;
            for (int64_t i = 0; i < m; ++i)
                if (hit[i]) {
                    stop_hit = i;
                    break;
                }
            if (stop_hit < stop_fail) {
                int64_t bons = 0;
                for (int64_t i = 0; i <= stop_hit; ++i) bons += good[i];
                if (stop_hit >= 3 && (double)bons / (double)(stop_hit + 1) >= apoio_encontro &&
                    !em_feixe(c, pts.data(), stop_hit + 1, n, feixe_lo, feixe_hi, feixe_max)) {
                    tipo[t] = 1;
                    fim[2 * t] = pts[2 * stop_hit];
                    fim[2 * t + 1] = pts[2 * stop_hit + 1];
                }
            } else {
                int64_t end = -1;
                for (int64_t i = 0; i < stop_fail; ++i)
                    if (good[i]) end = i;
                if (end < 0) continue;
                int64_t bons = 0;
                for (int64_t i = 0; i <= end; ++i) bons += good[i];
                if (end + 1 >= ext_min_livre && (double)bons / (double)(end + 1) >= apoio_livre &&
                    !em_feixe(c, pts.data(), end + 1, n, feixe_lo, feixe_hi, feixe_max)) {
                    tipo[t] = 2;
                    fim[2 * t] = pts[2 * end];
                    fim[2 * t + 1] = pts[2 * end + 1];
                }
            }
        }
    }
    return 0;
}

}  // extern "C"
