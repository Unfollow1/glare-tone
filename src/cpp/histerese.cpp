// Versão compilada do pipeline, etapa 5 (2026-11-23): a histerese por traço de src/tracos/histerese.py.
//
// Igual ao Python, que continua sendo o gabarito. O que cada função reproduz (conferido contra o numpy 2.5.2, o scipy e
// o OpenBLAS desta máquina; diário, 2026-11-23):
//   - _tangentes: np.gradient dos pontos (passo 1, edge_order 1) e cos/sin do dobro do arctan2, em float64. Num
//     caminho 8-conexo as derivadas só tomam valores em {-1, -0,5, 0, 0,5, 1}, e os 25 pares viram uma tabela calculada
//     pelo próprio numpy (histerese_cpp.py). Outra derivada: a função devolve 4 e o Python faz a conta;
//   - a direção média de cada candidato: média float64 do numpy (soma em pares, dividida por n), np.hypot e a divisão;
//   - _carimba: atribuição com índice repetido, o último valor vence, float64 gravado em float32;
//   - distance_transform_edt(~aceita) <= d: a distância do scipy é sqrt(float64(dy² + dx²)) até o pixel aceito mais
//     perto. Basta procurar um pixel aceito na vizinhança com essa mesma conta; o mapa inteiro não é preciso;
//   - concorda: somas float32 do numpy (em pares), np.hypot em float32, r / m em float32, e o produto
//     dir_cand[i] @ [c, s], que o numpy entrega ao OpenBLAS e sai como fma(d1, s, d0 * c) (medido em 100 000 pares).
// A soma em pares é a mesma de atributos.cpp (copiada aqui para os dois arquivos ficarem independentes).

#include <cmath>
#include <cstdint>
#include <new>
#include <vector>

namespace {

template <typename T>
T soma_par(const T* a, int64_t n) {
    if (n < 8) {
        T res = (T)-0.0;
        for (int64_t i = 0; i < n; ++i) res += a[i];
        return res;
    }
    if (n <= 128) {
        T r[8];
        for (int k = 0; k < 8; ++k) r[k] = a[k];
        int64_t i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int k = 0; k < 8; ++k) r[k] += a[i + k];
        T res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i];
        return res;
    }
    int64_t n2 = n / 2;
    n2 -= n2 % 8;
    return soma_par(a, n2) + soma_par(a + n2, n - n2);
}

template <typename T>
T soma_numpy(const T* a, int64_t n) {
    return (T)0.0 + soma_par(a, n);
}

inline int indice_derivada(double d) {
    const double k = 2.0 * d;
    for (int j = -2; j <= 2; ++j)
        if (k == (double)j) return j + 2;
    return -1;
}

// cos 2θ e sen 2θ da tangente em cada ponto de um traço; 4 se alguma derivada sair da tabela.
int tangentes_traco(const int64_t* p, int64_t n, const double* tc, const double* ts, double* c, double* s) {
    if (n < 2) {
        for (int64_t i = 0; i < n; ++i) c[i] = s[i] = 0.0;
        return 0;
    }
    for (int64_t i = 0; i < n; ++i) {
        double d0, d1;
        if (i == 0) {
            d0 = ((double)p[2] - (double)p[0]) / 1.0;
            d1 = ((double)p[3] - (double)p[1]) / 1.0;
        } else if (i == n - 1) {
            d0 = ((double)p[2 * i] - (double)p[2 * (i - 1)]) / 1.0;
            d1 = ((double)p[2 * i + 1] - (double)p[2 * (i - 1) + 1]) / 1.0;
        } else {
            d0 = ((double)p[2 * (i + 1)] - (double)p[2 * (i - 1)]) / 2.0;
            d1 = ((double)p[2 * (i + 1) + 1] - (double)p[2 * (i - 1) + 1]) / 2.0;
        }
        const int i0 = indice_derivada(d0), i1 = indice_derivada(d1);
        if (i0 < 0 || i1 < 0) return 4;
        c[i] = tc[5 * i0 + i1];
        s[i] = ts[5 * i0 + i1];
    }
    return 0;
}

struct Vizinhanca {
    std::vector<int> dy, dx;
    explicit Vizinhanca(double d) {
        const int r = d >= 0 ? (int)std::floor(d) : -1;
        for (int y = -r; y <= r; ++y)
            for (int x = -r; x <= r; ++x)
                if (std::sqrt((double)(y * y + x * x)) <= d) {
                    dy.push_back(y);
                    dx.push_back(x);
                }
    }
};

// distance_transform_edt(~aceita)[y, x] <= d
inline bool perto(const uint8_t* aceita, int64_t h, int64_t w, int64_t y, int64_t x, const Vizinhanca& v) {
    for (size_t k = 0; k < v.dy.size(); ++k) {
        const int64_t yy = y + v.dy[k], xx = x + v.dx[k];
        if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
        if (aceita[yy * w + xx]) return true;
    }
    return false;
}

struct Somas {
    const float *c, *s, *m;
};

// concorda() do Python, sobre os pontos (ys, xs) já escolhidos.
bool concorda(const std::vector<int64_t>& idx, const Somas& so, const double* dir, double limiar,
              std::vector<float>& bc, std::vector<float>& bs, std::vector<float>& bm) {
    const size_t n = idx.size();
    bc.resize(n);
    bs.resize(n);
    bm.resize(n);
    for (size_t k = 0; k < n; ++k) {
        bc[k] = so.c[idx[k]];
        bs[k] = so.s[idx[k]];
        bm[k] = so.m[idx[k]];
    }
    const float c = soma_numpy(bc.data(), (int64_t)n);
    const float s = soma_numpy(bs.data(), (int64_t)n);
    const float m = soma_numpy(bm.data(), (int64_t)n);
    if (m < 1.0f) return false;
    const float r = std::hypot(c, s);
    if (r / m < 0.5f) return false;
    const double dot = std::fma(dir[1], (double)s, dir[0] * (double)c);
    return dot / (double)r >= limiar;
}

}  // namespace

extern "C" {

int tcc_histerese_versao() { return 1; }

// _tangentes de cada traço, concatenadas: cos e sen, float64, um por ponto. tab_cos, tab_sin: 25 float64, índice
// 5*i(d_linha) + i(d_coluna).
int tcc_hist_tangentes(const int64_t* pontos, const int64_t* offsets, int64_t n_tracos, const double* tab_cos,
                       const double* tab_sin, double* cos_out, double* sin_out) {
    if (n_tracos < 0 || !offsets || !tab_cos || !tab_sin) return 2;
    int erro = 0;
#pragma omp parallel for schedule(dynamic, 256) reduction(max : erro)
    for (int64_t t = 0; t < n_tracos; ++t) {
        const int64_t o = offsets[t], n = offsets[t + 1] - o;
        const int rc = tangentes_traco(pontos + 2 * o, n, tab_cos, tab_sin, cos_out + o, sin_out + o);
        if (rc > erro) erro = rc;
    }
    return erro;
}

// Direção média de cada traço (dir_cand do Python), n_tracos * 2 float64.
int tcc_hist_direcoes(const int64_t* offsets, int64_t n_tracos, const double* cos_p, const double* sin_p,
                      double* dir_out) {
    if (n_tracos < 0 || !offsets || !dir_out) return 2;
#pragma omp parallel for schedule(static)
    for (int64_t t = 0; t < n_tracos; ++t) {
        const int64_t o = offsets[t], n = offsets[t + 1] - o;
        double v0 = 0.0, v1 = 0.0;
        if (n > 0) {
            v0 = soma_numpy(cos_p + o, n) / (double)n;
            v1 = soma_numpy(sin_p + o, n) / (double)n;
        }
        const double nrm = std::hypot(v0, v1);
        if (nrm > 1e-6) {
            dir_out[2 * t] = v0 / nrm;
            dir_out[2 * t + 1] = v1 / nrm;
        } else {
            dir_out[2 * t] = 0.0;
            dir_out[2 * t + 1] = 0.0;
        }
    }
    return 0;
}

// _carimba dos traços `lista`, nessa ordem: campo_c, campo_s (float32) e massa = 1; com `aceita` != nullptr, marca
// também os pixels do traço (o `aceita[...] = True` do Python). 2 se algum ponto sair da imagem (nada é escrito).
int tcc_hist_carimba(const int64_t* pontos, const int64_t* offsets, const int64_t* lista, int64_t n_lista,
                     const double* cos_p, const double* sin_p, int64_t h, int64_t w, float* campo_c, float* campo_s,
                     float* massa, uint8_t* aceita) {
    if (n_lista < 0 || h <= 0 || w <= 0 || !campo_c || !campo_s || !massa) return 2;
    for (int64_t k = 0; k < n_lista; ++k) {
        const int64_t t = lista[k];
        for (int64_t i = offsets[t]; i < offsets[t + 1]; ++i) {
            const int64_t y = pontos[2 * i], x = pontos[2 * i + 1];
            if (y < 0 || y >= h || x < 0 || x >= w) return 2;
        }
    }
    for (int64_t k = 0; k < n_lista; ++k) {
        const int64_t t = lista[k];
        for (int64_t i = offsets[t]; i < offsets[t + 1]; ++i) {
            const int64_t q = pontos[2 * i] * w + pontos[2 * i + 1];
            campo_c[q] = (float)cos_p[i];
            campo_s[q] = (float)sin_p[i];
            massa[q] = 1.0f;
            if (aceita) aceita[q] = 1;
        }
    }
    return 0;
}

// Uma rodada do laço do Python: para cada candidato pendente (na ordem dada), entra[k] = 1 se ele entra, pelo toque ou
// pela continuação, com o estado do começo da rodada. 2 se algum ponto sair da imagem.
int tcc_hist_rodada(const int64_t* pontos, const int64_t* offsets, const int64_t* pendentes, int64_t n_pend,
                    const double* dir, int64_t h, int64_t w, const uint8_t* aceita, const float* soma_c,
                    const float* soma_s, const float* soma_m, double d_toque, double d_continua, double lim_toque,
                    double lim_continua, int usa_direcao, uint8_t* entra) {
    if (n_pend < 0 || h <= 0 || w <= 0 || !aceita || !soma_c || !soma_s || !soma_m || !entra) return 2;
    for (int64_t k = 0; k < n_pend; ++k) {
        const int64_t t = pendentes[k];
        for (int64_t i = offsets[t]; i < offsets[t + 1]; ++i) {
            const int64_t y = pontos[2 * i], x = pontos[2 * i + 1];
            if (y < 0 || y >= h || x < 0 || x >= w) return 2;
        }
    }
    const Vizinhanca vt(d_toque), vc(d_continua);
    const Somas so{soma_c, soma_s, soma_m};
#pragma omp parallel
    {
        std::vector<int64_t> idx;
        std::vector<float> bc, bs, bm;
#pragma omp for schedule(dynamic, 64)
        for (int64_t k = 0; k < n_pend; ++k) {
            const int64_t t = pendentes[k];
            const int64_t o = offsets[t], n = offsets[t + 1] - o;
            const int64_t* p = pontos + 2 * o;
            const double* d = dir + 2 * t;
            uint8_t sim = 0;
            if (n > 0) {
                idx.clear();
                for (int64_t i = 0; i < n; ++i)
                    if (perto(aceita, h, w, p[2 * i], p[2 * i + 1], vt)) idx.push_back(p[2 * i] * w + p[2 * i + 1]);
                if (!idx.empty() && (!usa_direcao || concorda(idx, so, d, lim_toque, bc, bs, bm))) {
                    sim = 1;
                } else {
                    idx.clear();
                    const int64_t pontas[2] = {0, n - 1};
                    for (int j = 0; j < 2; ++j) {
                        const int64_t i = pontas[j];
                        if (perto(aceita, h, w, p[2 * i], p[2 * i + 1], vc)) idx.push_back(p[2 * i] * w + p[2 * i + 1]);
                    }
                    if (!idx.empty() && (!usa_direcao || concorda(idx, so, d, lim_continua, bc, bs, bm))) sim = 1;
                }
            }
            entra[k] = sim;
        }
    }
    return 0;
}

}  // extern "C"
