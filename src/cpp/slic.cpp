// Versão compilada do pipeline, etapa 4 (2026-11-21): o SLIC do bloco da região (scripts/limpa_regiao.py).
//
// Porta os dois núcleos Cython de skimage/segmentation/_slic.pyx, do scikit-image 0.26.0 (a versão instalada):
// _slic_cython e _enforce_label_connectivity_cython, no caminho usado aqui (sem máscara, sem SLIC-zero, imagem em
// float64). O que o slic() faz antes deles (foto em float, reescala, Lab, centros na grade, razão) fica no Python,
// feito pelo próprio skimage sobre as cores distintas da foto (src/superpixels_cpp.py); daqui vêm a contagem dessas
// cores e o espalhamento do resultado pelos pixels.
//
// Iguais ao Cython, que continua sendo o gabarito (diário, 2026-11-21):
//   - o binário do skimage foi compilado sem FMA nem AVX (conferido com objdump) e aqui -ffp-contract=off: cada conta
//     em double sai igual, desde que na mesma ordem; as expressões seguem o .pyx termo a termo;
//   - max e min do Cython: max(a, b) é (b > a) ? b : a, no tipo mais largo (double), truncado ao converter;
//   - a atribuição dos pixels é paralela, por ladrilhos de 64 x 64: cada pixel vê os centros na mesma ordem (k
//     crescente) e fica com o primeiro de menor distância, como no laço sequencial;
//   - as somas dos novos centros seguem a ordem de varredura, sem paralelismo;
//   - pixel sem centro na hora de recalcular: no Cython isso escreve fora do array (sem máscara não há teste);
//     aqui a função devolve 5 e o Python usa o skimage.

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <new>

namespace {

// <Py_ssize_t> de um double: trunca. NaN (centro de segmento vazio, 0/0) e valor fora do intervalo viram INT64_MIN,
// que é o que a conversão do Cython (cvttsd2si) dá no x86-64; com os dois limites iguais o laço fica vazio.
inline int64_t trunca(double v) {
    if (!(v > -9.0e18 && v < 9.0e18)) return INT64_MIN;
    return (int64_t)v;
}

inline double max_cy(double a, double b) { return (b > a) ? b : a; }
inline double min_cy(double a, double b) { return (b < a) ? b : a; }

// Uma linha da janela de um centro: o laço em x do Cython, com os três canais em planos separados e escrito sem desvio
// para o compilador vetorizar (em vetor, as operações são as mesmas, elemento a elemento; o `(d > dist_center) ? ...`
// escolhe valores, não arredonda). xs[x] = (double)x, porque o g++ não vetoriza a conversão de int64 para double.
// Devolve diferente de zero se algum pixel mudou de centro.
int64_t linha3(const double* __restrict L, const double* __restrict A, const double* __restrict B,
               double* __restrict dist, int64_t* __restrict near, const double* __restrict xs, int64_t xa, int64_t xb,
               double cx, double sx, double dzdy, double spatial_weight, double s0, double s1, double s2,
               int64_t rotulo) {
    int64_t mudou = 0;
    for (int64_t x = xa; x < xb; ++x) {
        double dx = sx * (cx - xs[x]);
        dx *= dx;
        double dist_center = (dzdy + dx) * spatial_weight;   // (dz + dy + dx) * spatial_weight
        const double t0 = L[x] - s0, t1 = A[x] - s1, t2 = B[x] - s2;
        double dist_color = 0;
        dist_color += t0 * t0;
        dist_color += t1 * t1;
        dist_color += t2 * t2;
        dist_center += dist_color;
        const double d = dist[x];
        const int64_t m = -(int64_t)(d > dist_center);
        near[x] = (near[x] & ~m) | (rotulo & m);
        dist[x] = (d > dist_center) ? dist_center : d;
        mudou |= m;
    }
    return mudou;
}

}  // namespace

extern "C" {

int tcc_slic_versao() { return 1; }

// Cores distintas de uma imagem RGB uint8 (n pixels): `cores` (n_cores x 3) em ordem crescente de R<<16 | G<<8 | B e,
// para cada pixel, o índice da sua cor. 0 ok; 1 sem memória; 2 argumento inválido; 3 mais cores que `cap`.
int tcc_cores_unicas(const uint8_t* rgb, int64_t n, int32_t* indice, uint8_t* cores, int64_t cap, int64_t* n_cores) {
    if (n < 0 || !rgb || !indice || !cores || !n_cores) return 2;
    const int64_t palavras = (int64_t(1) << 24) / 64;
    uint64_t* bits = new (std::nothrow) uint64_t[(size_t)palavras]();
    int32_t* antes = new (std::nothrow) int32_t[(size_t)palavras];
    if (!bits || !antes) {
        delete[] bits;
        delete[] antes;
        return 1;
    }
    for (int64_t p = 0; p < n; ++p) {
        const uint32_t c = (uint32_t(rgb[3 * p]) << 16) | (uint32_t(rgb[3 * p + 1]) << 8) | uint32_t(rgb[3 * p + 2]);
        bits[c >> 6] |= uint64_t(1) << (c & 63);
    }
    int64_t total = 0;
    for (int64_t w = 0; w < palavras; ++w) {
        antes[w] = (int32_t)total;
        total += __builtin_popcountll(bits[w]);
    }
    if (total > cap) {
        delete[] bits;
        delete[] antes;
        return 3;
    }
    int64_t j = 0;
    for (int64_t w = 0; w < palavras; ++w) {
        uint64_t b = bits[w];
        while (b) {
            const uint32_t c = (uint32_t)(w * 64 + __builtin_ctzll(b));
            cores[3 * j] = (uint8_t)(c >> 16);
            cores[3 * j + 1] = (uint8_t)((c >> 8) & 255);
            cores[3 * j + 2] = (uint8_t)(c & 255);
            ++j;
            b &= b - 1;
        }
    }
#pragma omp parallel for schedule(static)
    for (int64_t p = 0; p < n; ++p) {
        const uint32_t c = (uint32_t(rgb[3 * p]) << 16) | (uint32_t(rgb[3 * p + 1]) << 8) | uint32_t(rgb[3 * p + 2]);
        const uint64_t abaixo = bits[c >> 6] & ((uint64_t(1) << (c & 63)) - 1);
        indice[p] = antes[c >> 6] + __builtin_popcountll(abaixo);
    }
    *n_cores = total;
    delete[] bits;
    delete[] antes;
    return 0;
}

// saida[p, :] = tabela[indice[p], :], com `canais` valores por linha.
int tcc_espalha_cores(const double* tabela, int64_t canais, const int32_t* indice, int64_t n, double* saida) {
    if (n < 0 || canais < 1 || !tabela || !indice || !saida) return 2;
#pragma omp parallel for schedule(static)
    for (int64_t p = 0; p < n; ++p)
        for (int64_t c = 0; c < canais; ++c) saida[p * canais + c] = tabela[(int64_t)indice[p] * canais + c];
    return 0;
}

// _slic_cython com mask=None, slic_zero=False, ignore_color=False, np_floats = double e três canais (Lab).
// image: (depth, height, width, n_canais), C-contígua, n_canais = 3. segments: (n_segments, 3 + n_canais), alterado no lugar como no
// Cython. nearest: (depth, height, width), a saída. step_z, step_y, step_x: os passos de regular_grid, que o Cython
// recalcula e aqui vêm do Python. 0 ok; 1 sem memória; 2 argumento inválido; 5 pixel sem centro ao recalcular.
int tcc_slic(const double* image, int64_t depth, int64_t height, int64_t width, int64_t n_canais, double* segments,
             int64_t n_segments, float step, int64_t max_num_iter, const double* spacing, int64_t start_label,
             int64_t step_z, int64_t step_y, int64_t step_x, int64_t* nearest) {
    if (depth <= 0 || height <= 0 || width <= 0 || n_canais != 3 || n_segments <= 0 || max_num_iter < 0 || !image ||
        !segments || !spacing || !nearest)
        return 2;
    const int64_t n_features = 3 + n_canais;
    const int64_t n = depth * height * width;
    const int64_t mask_label = start_label - 1;
    double* distance = new (std::nothrow) double[(size_t)n];
    int64_t* n_segment_elems = new (std::nothrow) int64_t[(size_t)n_segments];
    if (!distance || !n_segment_elems) {
        delete[] distance;
        delete[] n_segment_elems;
        return 1;
    }
    for (int64_t p = 0; p < n; ++p) nearest[p] = mask_label;

    const double sz = spacing[0], sy = spacing[1], sx = spacing[2];
    const float step2 = step * step;                    // cnp.float32_t * cnp.float32_t: produto em float
    const double spatial_weight = 1.0 / (double)step2;  // 1.0 / (step * step), em double

    // Janela de cada centro, recalculada a cada iteração com a conta do Cython; os canais em planos; xs[x] = x.
    int64_t* janela = new (std::nothrow) int64_t[(size_t)(6 * n_segments)];
    double* planos = new (std::nothrow) double[(size_t)(3 * n)];
    double* xs = new (std::nothrow) double[(size_t)width];
    if (!janela || !planos || !xs) {
        delete[] distance;
        delete[] n_segment_elems;
        delete[] janela;
        delete[] planos;
        delete[] xs;
        return 1;
    }
#pragma omp parallel for schedule(static)
    for (int64_t p = 0; p < n; ++p)
        for (int64_t c = 0; c < 3; ++c) planos[c * n + p] = image[3 * p + c];
    for (int64_t x = 0; x < width; ++x) xs[x] = (double)x;
    // Ladrilhos de LADO x LADO pixels: cada um passa pelos centros em ordem crescente de k, só na parte da janela
    // que cai nele. Para cada pixel a sequência de centros é a mesma do laço do Cython (todos os que o cobrem, em
    // ordem crescente de k), então o resultado é o mesmo; o ladrilho cabe no cache.
    const int64_t LADO = 64;
    const int64_t lad_y = (height + LADO - 1) / LADO, lad_x = (width + LADO - 1) / LADO;
    const int64_t n_lad = depth * lad_y * lad_x;

    int rc = 0;
    for (int64_t i = 0; i < max_num_iter; ++i) {
        for (int64_t k = 0; k < n_segments; ++k) {
            const double cz = segments[k * n_features];
            const double cy = segments[k * n_features + 1];
            const double cx = segments[k * n_features + 2];
            int64_t* j = janela + 6 * k;
            j[0] = trunca(max_cy(cz - (double)(2 * step_z), 0.0));
            j[1] = trunca(min_cy((cz + (double)(2 * step_z)) + 1.0, (double)depth));
            j[2] = trunca(max_cy(cy - (double)(2 * step_y), 0.0));
            j[3] = trunca(min_cy((cy + (double)(2 * step_y)) + 1.0, (double)height));
            j[4] = trunca(max_cy(cx - (double)(2 * step_x), 0.0));
            j[5] = trunca(min_cy((cx + (double)(2 * step_x)) + 1.0, (double)width));
        }

        int change = 0;
#pragma omp parallel for schedule(dynamic) reduction(| : change)
        for (int64_t t = 0; t < n_lad; ++t) {
            const int64_t z = t / (lad_y * lad_x);
            const int64_t ty0 = ((t / lad_x) % lad_y) * LADO, tx0 = (t % lad_x) * LADO;
            const int64_t ty1 = ty0 + LADO < height ? ty0 + LADO : height;
            const int64_t tx1 = tx0 + LADO < width ? tx0 + LADO : width;
            for (int64_t y = ty0; y < ty1; ++y)
                for (int64_t x = tx0; x < tx1; ++x) distance[(z * height + y) * width + x] = DBL_MAX;

            for (int64_t k = 0; k < n_segments; ++k) {
                const int64_t* j = janela + 6 * k;
                if (z < j[0] || z >= j[1]) continue;
                const int64_t ya = j[2] > ty0 ? j[2] : ty0, yb = j[3] < ty1 ? j[3] : ty1;
                const int64_t xa = j[4] > tx0 ? j[4] : tx0, xb = j[5] < tx1 ? j[5] : tx1;
                if (ya >= yb || xa >= xb) continue;
                const double* sk = segments + k * n_features;
                const double cz = sk[0], cy = sk[1], cx = sk[2];
                const int64_t rotulo = k + start_label;

                double dz = sz * (cz - (double)z);
                dz *= dz;
                for (int64_t y = ya; y < yb; ++y) {
                    double dy = sy * (cy - (double)y);
                    dy *= dy;
                    const double dzdy = dz + dy;   // (dz + dy + dx) = ((dz + dy) + dx)
                    const int64_t linha = (z * height + y) * width;
                    if (linha3(planos + linha, planos + n + linha, planos + 2 * n + linha, distance + linha,
                               nearest + linha, xs, xa, xb, cx, sx, dzdy, spatial_weight, sk[3], sk[4], sk[5], rotulo))
                        change = 1;
                }
            }
        }

        if (!change) break;

        // novos centros: somas na ordem de varredura, como no Cython
        for (int64_t k = 0; k < n_segments; ++k) n_segment_elems[k] = 0;
        for (int64_t j = 0; j < n_segments * n_features; ++j) segments[j] = 0;
        for (int64_t z = 0; z < depth && !rc; ++z)
            for (int64_t y = 0; y < height && !rc; ++y)
                for (int64_t x = 0; x < width; ++x) {
                    const int64_t p = (z * height + y) * width + x;
                    const int64_t k = nearest[p] - start_label;
                    if (k < 0 || k >= n_segments) {
                        rc = 5;
                        break;
                    }
                    n_segment_elems[k] += 1;
                    double* s = segments + k * n_features;
                    s[0] += (double)z;
                    s[1] += (double)y;
                    s[2] += (double)x;
                    for (int64_t c = 3; c < n_features; ++c) s[c] += image[p * 3 + c - 3];
                }
        if (rc) break;
        for (int64_t k = 0; k < n_segments; ++k)
            for (int64_t c = 0; c < n_features; ++c) segments[k * n_features + c] /= (double)n_segment_elems[k];
    }

    delete[] distance;
    delete[] n_segment_elems;
    delete[] janela;
    delete[] planos;
    delete[] xs;
    return rc;
}

// _enforce_label_connectivity_cython. segments e connected: (depth, height, width). 0 ok; 1 sem memória; 2 argumento
// inválido (max_size < 1: no Cython, escrita fora de coord_list).
int tcc_slic_conectividade(const int64_t* segments, int64_t depth, int64_t height, int64_t width, int64_t min_size,
                           int64_t max_size, int64_t start_label, int64_t* connected) {
    if (depth <= 0 || height <= 0 || width <= 0 || max_size < 1 || !segments || !connected) return 2;
    static const int64_t ddx[6] = {1, -1, 0, 0, 0, 0};
    static const int64_t ddy[6] = {0, 0, 1, -1, 0, 0};
    static const int64_t ddz[6] = {0, 0, 0, 0, 1, -1};
    const int64_t mask_label = start_label - 1;
    const int64_t n = depth * height * width;
    int64_t* coord_list = new (std::nothrow) int64_t[(size_t)(3 * max_size)];
    if (!coord_list) return 1;
    for (int64_t p = 0; p < n; ++p) connected[p] = mask_label;

    int64_t current_new_label = start_label;
    for (int64_t z = 0; z < depth; ++z)
        for (int64_t y = 0; y < height; ++y)
            for (int64_t x = 0; x < width; ++x) {
                const int64_t p = (z * height + y) * width + x;
                if (segments[p] == mask_label) continue;
                if (connected[p] > mask_label) continue;

                int64_t adjacent = current_new_label;
                const int64_t label = segments[p];
                connected[p] = current_new_label;
                int64_t current_segment_size = 1;
                int64_t bfs_visited = 0;
                coord_list[0] = z;
                coord_list[1] = y;
                coord_list[2] = x;

                while (bfs_visited < current_segment_size && current_segment_size < max_size) {
                    for (int i = 0; i < 6; ++i) {
                        const int64_t zz = coord_list[3 * bfs_visited] + ddz[i];
                        const int64_t yy = coord_list[3 * bfs_visited + 1] + ddy[i];
                        const int64_t xx = coord_list[3 * bfs_visited + 2] + ddx[i];
                        if (0 <= xx && xx < width && 0 <= yy && yy < height && 0 <= zz && zz < depth) {
                            const int64_t q = (zz * height + yy) * width + xx;
                            if (segments[q] == label && connected[q] == mask_label) {
                                connected[q] = current_new_label;
                                coord_list[3 * current_segment_size] = zz;
                                coord_list[3 * current_segment_size + 1] = yy;
                                coord_list[3 * current_segment_size + 2] = xx;
                                current_segment_size += 1;
                                if (current_segment_size >= max_size) break;
                            } else if (connected[q] > mask_label && connected[q] != current_new_label) {
                                adjacent = connected[q];
                            }
                        }
                    }
                    bfs_visited += 1;
                }

                if (current_segment_size < min_size) {
                    for (int64_t i = 0; i < current_segment_size; ++i)
                        connected[(coord_list[3 * i] * height + coord_list[3 * i + 1]) * width + coord_list[3 * i + 2]] =
                            adjacent;
                } else {
                    current_new_label += 1;
                }
            }
    delete[] coord_list;
    return 0;
}

}  // extern "C"
