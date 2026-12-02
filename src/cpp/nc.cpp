// Versão compilada do pipeline, etapa 1 (2026-11-20): a realização NC do domain transform.
//
// Tradução de src/dt/nc.py (que traduz matlab/NC.m), na mesma ordem de operações, para sair igual bit a bit ao
// Python, que continua sendo o gabarito. Vem da sonda de 2026-11-19 (scripts/livre/sonda_nc/nc.cpp), agora como
// função de biblioteca chamada por ctypes (src/dt/nc_cpp.py), com imagem conjunta e os seis mapas de
// normalização na orientação da imagem.
//
// Compilar SEM -ffast-math e com -ffp-contract=off (sem FMA), senão o arredondamento muda; src/nativo.py fixa
// as flags. Ordem das contas, conferida contra o numpy 2.5.2 (diário, 2026-11-20):
//   - norma l1 das derivadas: canais somados em sequência, da esquerda para a direita, ((d0 + d1) + d2);
//   - cumsum: sequencial, começando do primeiro elemento;
//   - janela: busca do primeiro índice com posição estritamente maior (searchsorted, side="right"), feita com
//     dois ponteiros que só avançam, válido porque o domínio transformado é estritamente crescente na linha;
//   - média: (SAT[u] - SAT[l]) / (u - l).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int MAX_CANAIS = 16;

int threads_max() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

int thread_atual() {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

// Soma da esquerda para a direita, como np.sum(axis=2) nas derivadas do nc.py.
inline double soma_canais(const double* d, int c) {
    double s = d[0];
    for (int k = 1; k < c; ++k) s = s + d[k];
    return s;
}

// Filtro de média com janela no domínio transformado, ao longo das linhas (TransformedDomainBoxFilter_Horizontal).
// img e out: (h, w, c); pos: (h, w); counts: (h, w) ou nullptr; sats: um buffer de (w + 1) * c por thread.
void box_h(const double* img, const double* pos_all, int h, int w, int c, double r, double* out, int64_t* counts,
           double* sats) {
#pragma omp parallel
    {
        double* sat = sats + (size_t)thread_atual() * (size_t)(w + 1) * c;
#pragma omp for schedule(static)
        for (int y = 0; y < h; ++y) {
            const double* row = img + (size_t)y * w * c;
            const double* pos = pos_all + (size_t)y * w;
            // tabela de somas acumuladas com uma coluna de zeros à esquerda: sat[x + 1] = cumsum até x
            for (int k = 0; k < c; ++k) {
                sat[k] = 0.0;
                double s = row[k];
                sat[(size_t)c + k] = s;
                for (int x = 1; x < w; ++x) {
                    s = s + row[(size_t)x * c + k];
                    sat[(size_t)(x + 1) * c + k] = s;
                }
            }
            int l = 0, u = 0;
            for (int x = 0; x < w; ++x) {
                const double lo = pos[x] - r, hi = pos[x] + r;
                while (l < w && pos[l] <= lo) ++l;   // primeiro índice com pos > lo
                while (u < w && pos[u] <= hi) ++u;   // primeiro índice com pos > hi (w se nenhum)
                const int n = u - l;
                if (counts) counts[(size_t)y * w + x] = n;
                double* o = out + ((size_t)y * w + x) * c;
                const double* su = sat + (size_t)u * c;
                const double* sl = sat + (size_t)l * c;
                for (int k = 0; k < c; ++k) o[k] = (su[k] - sl[k]) / (double)n;
            }
        }
    }
}

// (h, w, c) -> (w, h, c), em blocos para caber no cache. Só cópia: não muda valor nenhum.
void transpoe(const double* a, int h, int w, int c, double* b) {
    const int B = 32;
#pragma omp parallel for schedule(static)
    for (int xb = 0; xb < w; xb += B)
        for (int yb = 0; yb < h; yb += B)
            for (int x = xb; x < std::min(xb + B, w); ++x)
                for (int y = yb; y < std::min(yb + B, h); ++y)
                    std::memcpy(b + ((size_t)x * h + y) * c, a + ((size_t)y * w + x) * c, sizeof(double) * c);
}

}  // namespace

extern "C" {

// Versão da interface C da biblioteca; nc_cpp.py confere antes de chamar.
int tcc_versao() { return 1; }

int tcc_threads() { return threads_max(); }

void tcc_define_threads(int n) {
#ifdef _OPENMP
    if (n > 0) omp_set_num_threads(n);
#else
    (void)n;
#endif
}

// nc(image, sigma_s, sigma_r, num_iterations, joint_image) do nc.py.
//   image: h*w*c doubles, C-contíguo (linha a linha, canais intercalados)
//   joint: h*w*cj doubles ou nullptr (então a própria imagem define as bordas)
//   out:   h*w*c doubles (não pode ser o mesmo buffer de image)
//   maps:  nullptr ou 2*N*h*w int64: os mapas na ordem do nc.py (iteração 0 horizontal, iteração 0 vertical, ...),
//          cada um (h, w), na orientação da imagem
// Devolve 0 se deu certo; 1 se faltou memória; 2 se algum argumento é inválido.
int tcc_nc(const double* image, int h, int w, int c, const double* joint, int cj, double sigma_s, double sigma_r,
           int num_iterations, double* out, int64_t* maps) {
    if (!image || !out || h <= 0 || w <= 0 || c <= 0 || num_iterations < 0) return 2;
    if (!joint) {
        joint = image;
        cj = c;
    }
    if (cj <= 0 || cj > MAX_CANAIS) return 2;
    try {
        const size_t hw = (size_t)h * w, n = hw * c;
        std::vector<double> ctH(hw), ctV(hw), dV(hw), tmp(n), t2(n);
        std::vector<int64_t> cnt(maps ? hw : 0);
        std::vector<double> sats((size_t)threads_max() * (size_t)(std::max(h, w) + 1) * c);
        const double razao = sigma_s / sigma_r;

        // Domain transform (Equação 11 do artigo): derivadas em norma l1 sobre os canais da imagem conjunta. A
        // primeira coluna de dIdx e a primeira linha de dIdy ficam em zero, como no original.
#pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            double dif[MAX_CANAIS];
            double acc = 0.0;
            for (int x = 0; x < w; ++x) {
                const double* p = joint + ((size_t)y * w + x) * cj;
                double dIdx = 0.0;
                if (x > 0) {
                    for (int k = 0; k < cj; ++k) dif[k] = std::fabs(p[k] - p[k - cj]);
                    dIdx = soma_canais(dif, cj);
                }
                const double dH = 1.0 + razao * dIdx;
                acc = (x == 0) ? dH : acc + dH;
                ctH[(size_t)y * w + x] = acc;
                double dIdy = 0.0;
                if (y > 0) {
                    const double* q = p - (size_t)w * cj;
                    for (int k = 0; k < cj; ++k) dif[k] = std::fabs(p[k] - q[k]);
                    dIdy = soma_canais(dif, cj);
                }
                dV[(size_t)y * w + x] = 1.0 + razao * dIdy;
            }
        }
        // cumsum vertical, já na grade transposta: ctV[x][y]
#pragma omp parallel for schedule(static)
        for (int x = 0; x < w; ++x) {
            double acc = 0.0;
            for (int y = 0; y < h; ++y) {
                acc = (y == 0) ? dV[x] : acc + dV[(size_t)y * w + x];
                ctV[(size_t)x * h + y] = acc;
            }
        }

        std::memcpy(out, image, sizeof(double) * n);
        const int N = num_iterations;
        for (int i = 0; i < N; ++i) {
            // Equação 14 do artigo, na ordem do nc.py: ((σs · √3) · 2^(N-i-1)) / √(4^N - 1)
            const double sigma_H = sigma_s * std::sqrt(3.0) * std::pow(2.0, N - (i + 1)) / std::sqrt(std::pow(4.0, N) - 1.0);
            const double r = std::sqrt(3.0) * sigma_H;

            box_h(out, ctH.data(), h, w, c, r, tmp.data(), maps ? cnt.data() : nullptr, sats.data());
            if (maps) std::memcpy(maps + (size_t)(2 * i) * hw, cnt.data(), sizeof(int64_t) * hw);
            transpoe(tmp.data(), h, w, c, t2.data());                                   // (w, h, c)

            box_h(t2.data(), ctV.data(), w, h, c, r, tmp.data(), maps ? cnt.data() : nullptr, sats.data());
            if (maps) {                                                                 // de (w, h) para (h, w)
                int64_t* m = maps + (size_t)(2 * i + 1) * hw;
#pragma omp parallel for schedule(static)
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x) m[(size_t)y * w + x] = cnt[(size_t)x * h + y];
            }
            transpoe(tmp.data(), w, h, c, out);                                         // volta a (h, w, c)
        }
    } catch (const std::bad_alloc&) {
        return 1;
    }
    return 0;
}

}  // extern "C"
