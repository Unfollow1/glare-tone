// Versão compilada do pipeline, etapa 3 (2026-11-20): os laços por traço de src/tracos/atributos.py (padrão e
// histerese) e o comprimento de arco de Traco, usado em extrai_tracos.
// Etapa 4 (2026-11-21): a média de um mapa float32 por traço (limpa_regiao.py) e o laço que rotula os traços em
// saliencia.mapa_de_dono.
//
// Iguais ao Python, que continua sendo o gabarito. Conferido contra o numpy 2.5.2 desta máquina (diário, 2026-11-20):
//   - soma de array 1-D (float32 e float64): a soma em pares do numpy (pairwise_sum, blocos de 8 acumuladores até
//     128 elementos, metade arredondada para múltiplo de 8 acima disso), começando do zero, sobre todos os elementos;
//   - média de float32: float32(double(soma em float32) / double(n));
//   - atribuição com índice repetido: o último valor vence;
//   - cos(2θ) e sin(2θ) da orientação: as derivadas de um caminho de pixels 8-conexo só tomam valores em
//     {-1, -0,5, 0, 0,5, 1}, então os 25 pares viram uma tabela calculada pelo próprio numpy (atributos_cpp.py). Se
//     aparecer outra derivada, a função devolve 4 e o Python faz a conta.

#include <cmath>
#include <cstdint>
#include <new>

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

// np.sum de um array 1-D: a identidade 0 mais a soma em pares de todos os elementos.
template <typename T>
T soma_numpy(const T* a, int64_t n) {
    return (T)0.0 + soma_par(a, n);
}

// float(mapa[linhas, colunas].mean()) com o mapa em float32.
double media_f32(const float* valores, int64_t n) {
    const float s = soma_numpy(valores, n);
    return (double)(float)((double)s / (double)n);
}

// Traco.comprimento: np.hypot dos passos, somado como o numpy soma.
double comprimento(const int64_t* p, int64_t n, double* passos) {
    if (n < 2) return 0.0;
    for (int64_t i = 0; i + 1 < n; ++i)
        passos[i] = std::hypot((double)p[2 * (i + 1)] - (double)p[2 * i], (double)p[2 * (i + 1) + 1] - (double)p[2 * i + 1]);
    return soma_numpy(passos, n - 1);
}

inline int64_t prende(int64_t v, int64_t lo, int64_t hi) { return v < lo ? lo : (v > hi ? hi : v); }

// índice 0..4 de uma derivada em {-1, -0,5, 0, 0,5, 1}; -1 se for outra
inline int indice_derivada(double d) {
    const double k = 2.0 * d;
    for (int j = -2; j <= 2; ++j)
        if (k == (double)j) return j + 2;
    return -1;
}

}  // namespace

extern "C" {

int tcc_atributos_versao() { return 2; }

// Comprimento de arco de cada traço (Traco.comprimento). pontos: N*2 int64; offsets: n_tracos + 1.
int tcc_comprimentos(const int64_t* pontos, const int64_t* offsets, int64_t n_tracos, double* saida) {
    if (n_tracos < 0 || !offsets || !saida) return 2;
    int64_t maior = 0;
    for (int64_t t = 0; t < n_tracos; ++t) {
        const int64_t n = offsets[t + 1] - offsets[t];
        if (n < 0) return 2;
        if (n > maior) maior = n;
    }
    double* passos = new (std::nothrow) double[(size_t)(maior > 1 ? maior : 1)];
    if (!passos) return 1;
    for (int64_t t = 0; t < n_tracos; ++t)
        saida[t] = comprimento(pontos + 2 * offsets[t], offsets[t + 1] - offsets[t], passos);
    delete[] passos;
    return 0;
}

// O laço de mapas_de_contexto: cos(2θ), sin(2θ) e máscara em float32, h*w, já zerados pelo chamador; a última
// escrita vale, na ordem dos traços e dos pontos. tab_cos, tab_sin: 25 float32, índice 5*i(d_linha) + i(d_coluna).
int tcc_mapas_orientacao(const int64_t* pontos, const int64_t* offsets, int64_t n_tracos, int64_t h, int64_t w,
                         const float* tab_cos, const float* tab_sin, float* cos2, float* sin2, float* mascara) {
    if (n_tracos < 0 || h <= 0 || w <= 0 || !offsets || !tab_cos || !tab_sin || !cos2 || !sin2 || !mascara) return 2;
    // Primeiro confere se todas as derivadas estão na tabela, para não deixar os mapas pela metade.
    for (int pass = 0; pass < 2; ++pass) {
        for (int64_t t = 0; t < n_tracos; ++t) {
            const int64_t* p = pontos + 2 * offsets[t];
            const int64_t n = offsets[t + 1] - offsets[t];
            if (n < 2) continue;
            for (int64_t i = 0; i < n; ++i) {
                double d0, d1;   // np.gradient(pontos, axis=0), passo 1, edge_order 1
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
                if (pass == 0) continue;
                // np.clip(pontos[:, k].astype(int), 0, lado - 1): coordenadas já inteiras
                const int64_t y = prende(p[2 * i], 0, h - 1), x = prende(p[2 * i + 1], 0, w - 1);
                const size_t q = (size_t)(y * w + x);
                cos2[q] = tab_cos[5 * i0 + i1];
                sin2[q] = tab_sin[5 * i0 + i1];
                mascara[q] = 1.0f;
            }
        }
    }
    return 0;
}

// O laço por traço de calcula: comprimento, retidão, médias de quatro mapas float32 (h*w) e centróide (n_tracos*2).
int tcc_atributos(const int64_t* pontos, const int64_t* offsets, int64_t n_tracos, int64_t h, int64_t w,
                  const float* gradiente, const float* densidade, const float* coerencia, const float* persistencia,
                  double* o_comprimento, double* o_retidao, double* o_contraste, double* o_densidade,
                  double* o_coerencia, double* o_persistencia, double* o_centroide) {
    if (n_tracos < 0 || h <= 0 || w <= 0 || !offsets) return 2;
    int64_t maior = 1;
    for (int64_t t = 0; t < n_tracos; ++t) {
        const int64_t n = offsets[t + 1] - offsets[t];
        if (n < 1) return 2;   // o Python falharia em pontos[-1]
        if (n > maior) maior = n;
    }
    double* passos = new (std::nothrow) double[(size_t)maior];
    float* valores = new (std::nothrow) float[(size_t)maior];
    if (!passos || !valores) {
        delete[] passos;
        delete[] valores;
        return 1;
    }
    const float* mapas[4] = {gradiente, densidade, coerencia, persistencia};
    double* saidas[4] = {o_contraste, o_densidade, o_coerencia, o_persistencia};
    for (int64_t t = 0; t < n_tracos; ++t) {
        const int64_t* p = pontos + 2 * offsets[t];
        const int64_t n = offsets[t + 1] - offsets[t];
        const double comp = comprimento(p, n, passos);
        const double ponta = std::hypot((double)p[2 * (n - 1)] - (double)p[0], (double)p[2 * (n - 1) + 1] - (double)p[1]);
        o_comprimento[t] = comp;
        o_retidao[t] = comp > 0 ? ponta / comp : 0.0;
        for (int m = 0; m < 4; ++m) {
            for (int64_t i = 0; i < n; ++i) {
                const int64_t y = prende(p[2 * i], 0, h - 1), x = prende(p[2 * i + 1], 0, w - 1);
                valores[i] = mapas[m][(size_t)(y * w + x)];
            }
            saidas[m][t] = media_f32(valores, n);
        }
        // pontos.mean(axis=0): somas de inteiros, exatas em double, divididas por n
        double sy = 0.0, sx = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            sy += (double)p[2 * i];
            sx += (double)p[2 * i + 1];
        }
        o_centroide[2 * t] = sy / (double)n;
        o_centroide[2 * t + 1] = sx / (double)n;
    }
    delete[] passos;
    delete[] valores;
    return 0;
}

// Etapa 4 (2026-11-21): np.array([mapa[t.pontos[:, 0], t.pontos[:, 1]].mean() for t in tracos]) com o mapa em float32
// (limpa_regiao.py). Sem prender as coordenadas, como no Python: ponto fora do mapa (que o numpy daria como erro ou,
// se negativo, contaria a partir do fim) e traço vazio (média de nada) devolvem 2, e o Python faz a conta.
int tcc_medias_f32(const int64_t* pontos, const int64_t* offsets, int64_t n_tracos, int64_t h, int64_t w,
                   const float* mapa, float* saida) {
    if (n_tracos < 0 || h <= 0 || w <= 0 || !offsets || !mapa || !saida) return 2;
    int64_t maior = 1;
    for (int64_t t = 0; t < n_tracos; ++t) {
        const int64_t n = offsets[t + 1] - offsets[t];
        if (n < 1) return 2;
        if (n > maior) maior = n;
    }
    for (int64_t i = 0; i < offsets[n_tracos]; ++i)
        if (pontos[2 * i] < 0 || pontos[2 * i] >= h || pontos[2 * i + 1] < 0 || pontos[2 * i + 1] >= w) return 2;
    float* valores = new (std::nothrow) float[(size_t)maior];
    if (!valores) return 1;
    for (int64_t t = 0; t < n_tracos; ++t) {
        const int64_t* p = pontos + 2 * offsets[t];
        const int64_t n = offsets[t + 1] - offsets[t];
        for (int64_t i = 0; i < n; ++i) valores[i] = mapa[(size_t)(p[2 * i] * w + p[2 * i + 1])];
        saida[t] = (float)media_f32(valores, n);
    }
    delete[] valores;
    return 0;
}

// Etapa 4: o laço de saliencia.mapa_de_dono, rotulo[pontos do traço i] = i + 1, traço por traço (o último vence).
// `rotulo` (h, w) int32 chega zerado. Ponto fora da imagem devolve 2 antes de escrever, e o Python faz a conta.
int tcc_rotula_tracos(const int64_t* pontos, const int64_t* offsets, int64_t n_tracos, int64_t h, int64_t w,
                      int32_t* rotulo) {
    if (n_tracos < 0 || n_tracos >= INT32_MAX || h <= 0 || w <= 0 || !offsets || !rotulo) return 2;
    for (int64_t t = 0; t < n_tracos; ++t)
        if (offsets[t + 1] < offsets[t]) return 2;
    for (int64_t i = 0; i < offsets[n_tracos]; ++i)
        if (pontos[2 * i] < 0 || pontos[2 * i] >= h || pontos[2 * i + 1] < 0 || pontos[2 * i + 1] >= w) return 2;
    for (int64_t t = 0; t < n_tracos; ++t)
        for (int64_t i = offsets[t]; i < offsets[t + 1]; ++i)
            rotulo[(size_t)(pontos[2 * i] * w + pontos[2 * i + 1])] = (int32_t)(t + 1);
    return 0;
}

}  // extern "C"
