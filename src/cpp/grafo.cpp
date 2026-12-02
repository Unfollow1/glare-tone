// Versão compilada do pipeline, etapa 2 (2026-11-20): o núcleo dos traços de src/tracos/grafo.py.
//
// resolve_juncoes (com _adjacencia e _direcao_do_ramo) e cobre_com_caminhos (com anda), na mesma ordem de
// operações do Python, que continua sendo o gabarito. Os cinco blocos de traço (padrão, região, histerese,
// híbrida, pós) passam por aqui via extrai_tracos; o wrapper é src/tracos/grafo_cpp.py.
//
// Aritmética, conferida contra o numpy 2.5.2 desta máquina, com o OpenBLAS 0.3.34 no núcleo SkylakeX (diário,
// 2026-11-20). O numpy entrega os produtos de matriz ao OpenBLAS, que usa FMA:
//   - hypot: o da libm, como o numpy (escalar e em array);
//   - junções, direcoes @ direcoes.T (dsyrk): fma(a1, b1, a0 * b0);
//   - anda, passo @ direcao (dgemv), com 2 ou mais candidatos: fma(p0, d0, p1 * d1). Com dois vizinhos
//     geometricamente empatados, quem desempata é o resíduo desse FMA (±2,2e-17), não o zero exato;
//   - argmin e argmax: primeira ocorrência, em ordem de linha, como no numpy.
// Em outro processador o OpenBLAS pode escolher outro núcleo, e o próprio Python pode desempatar diferente.

#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

namespace {

// Adjacência em CSR, como _adjacencia: os vizinhos do nó i em viz[inicio[i]:inicio[i+1]], com o id da aresta.
// A ordem dentro de cada nó é a do argsort estável de [arestas; arestas invertidas] pela primeira coluna:
// primeiro as arestas em que o nó é a origem, em ordem de id; depois aquelas em que é o destino, em ordem de id.
struct Adj {
    std::vector<int64_t> inicio, viz, id;
};

void adjacencia(int64_t n, const int64_t* ar, int64_t m, Adj& A) {
    A.inicio.assign((size_t)n + 1, 0);
    for (int64_t k = 0; k < m; ++k) {
        A.inicio[(size_t)ar[2 * k] + 1]++;
        A.inicio[(size_t)ar[2 * k + 1] + 1]++;
    }
    for (int64_t i = 0; i < n; ++i) A.inicio[(size_t)i + 1] += A.inicio[(size_t)i];
    A.viz.assign((size_t)(2 * m), 0);
    A.id.assign((size_t)(2 * m), 0);
    std::vector<int64_t> pos(A.inicio.begin(), A.inicio.end() - 1);
    for (int64_t k = 0; k < m; ++k) {
        const int64_t a = ar[2 * k], b = ar[2 * k + 1];
        A.viz[(size_t)pos[(size_t)a]] = b;
        A.id[(size_t)pos[(size_t)a]++] = k;
    }
    for (int64_t k = 0; k < m; ++k) {
        const int64_t a = ar[2 * k], b = ar[2 * k + 1];
        A.viz[(size_t)pos[(size_t)b]] = a;
        A.id[(size_t)pos[(size_t)b]++] = k;
    }
}

inline int64_t grau(const Adj& A, int64_t i) { return A.inicio[(size_t)i + 1] - A.inicio[(size_t)i]; }

// _direcao_do_ramo: anda até `passos` pixels ramo adentro sem voltar, e devolve o versor do deslocamento.
void direcao_do_ramo(int64_t no, int64_t vizinho, const int64_t* coords, const Adj& A, int passos, double* out) {
    int64_t anterior = no, atual = vizinho;
    for (int s = 0; s < passos - 1; ++s) {
        int64_t conta = 0, unico = -1;
        for (int64_t q = A.inicio[(size_t)atual]; q < A.inicio[(size_t)atual + 1]; ++q) {
            if (A.viz[(size_t)q] != anterior) {
                ++conta;
                unico = A.viz[(size_t)q];
            }
        }
        if (conta != 1) break;  // ponta ou outra junção
        anterior = atual;
        atual = unico;
    }
    const double dy = (double)coords[2 * atual] - (double)coords[2 * no];
    const double dx = (double)coords[2 * atual + 1] - (double)coords[2 * no + 1];
    const double norma = std::hypot(dy, dx);
    if (norma > 0) {
        out[0] = dy / norma;
        out[1] = dx / norma;
    } else {
        out[0] = 0.0;
        out[1] = 0.0;
    }
}

// resolve_juncoes: em cada nó de grau >= 3, pareia gulosamente os ramos mais opostos e corta o que sobra.
void resolve_juncoes(int64_t n, const int64_t* coords, int64_t m, int passos, const Adj& A, uint8_t* remover) {
    for (int64_t k = 0; k < m; ++k) remover[k] = 0;
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> D, P;
    std::vector<char> livre;
    for (int64_t no = 0; no < n; ++no) {
        const int64_t g = grau(A, no);
        if (g < 3) continue;
        const int64_t base = A.inicio[(size_t)no];
        D.assign((size_t)(2 * g), 0.0);
        for (int64_t r = 0; r < g; ++r) direcao_do_ramo(no, A.viz[(size_t)(base + r)], coords, A, passos, &D[(size_t)(2 * r)]);
        P.assign((size_t)(g * g), 0.0);
        for (int64_t i = 0; i < g; ++i)
            for (int64_t j = 0; j < g; ++j)
                P[(size_t)(i * g + j)] =
                    (i == j) ? inf : std::fma(D[(size_t)(2 * i + 1)], D[(size_t)(2 * j + 1)], D[(size_t)(2 * i)] * D[(size_t)(2 * j)]);
        livre.assign((size_t)g, 1);
        int64_t nlivres = g;
        bool algum_par = false;
        while (nlivres >= 2) {
            // np.argmin na submatriz dos ramos livres (em ordem crescente), primeira ocorrência em ordem de linha
            bool primeiro = true;
            double melhor = 0.0;
            int64_t a = -1, b = -1;
            for (int64_t i = 0; i < g; ++i) {
                if (!livre[(size_t)i]) continue;
                for (int64_t j = 0; j < g; ++j) {
                    if (!livre[(size_t)j]) continue;
                    const double v = P[(size_t)(i * g + j)];
                    if (primeiro || v < melhor) {
                        melhor = v;
                        a = i;
                        b = j;
                        primeiro = false;
                    }
                }
            }
            if (P[(size_t)(a * g + b)] > -0.5) break;  // só vale como continuação se forem quase opostos
            livre[(size_t)a] = 0;
            livre[(size_t)b] = 0;
            nlivres -= (a == b) ? 1 : 2;
            algum_par = true;
        }
        for (int64_t r = 0; r < g; ++r)
            if (livre[(size_t)r] || !algum_par) remover[A.id[(size_t)(base + r)]] = 1;
    }
}

// cobre_com_caminhos: caminhos gulosos que cobrem todas as arestas, das pontas para as junções e daí aos ciclos.
// Escreve os nós de cada caminho em `nos` e o fim de cada caminho em `offsets` (offsets[0] = 0).
bool cobre(int64_t n, const int64_t* coords, const int64_t* ar, int64_t m, int64_t* nos, int64_t cap_nos,
           int64_t* offsets, int64_t cap_off, int64_t& n_caminhos, int64_t& n_nos) {
    Adj A;
    adjacencia(n, ar, m, A);
    std::vector<uint8_t> usada((size_t)m, 0);
    std::vector<int64_t> ordem;
    ordem.reserve((size_t)n);
    for (int64_t i = 0; i < n; ++i)
        if (grau(A, i) == 1) ordem.push_back(i);
    for (int64_t i = 0; i < n; ++i)
        if (grau(A, i) >= 3) ordem.push_back(i);
    for (int64_t i = 0; i < n; ++i)
        if (grau(A, i) == 2) ordem.push_back(i);

    auto tem_livre = [&](int64_t no) {
        for (int64_t q = A.inicio[(size_t)no]; q < A.inicio[(size_t)no + 1]; ++q)
            if (!usada[(size_t)A.id[(size_t)q]]) return true;
        return false;
    };

    n_caminhos = 0;
    n_nos = 0;
    if (cap_off < 1) return false;
    offsets[0] = 0;
    int64_t cand[8], cand_id[8];
    for (const int64_t partida : ordem) {
        while (tem_livre(partida)) {
            const int64_t comeco = n_nos;
            if (n_nos >= cap_nos) return false;
            nos[n_nos++] = partida;
            int64_t atual = partida;
            bool tem_direcao = false;
            double d0 = 0.0, d1 = 0.0;
            while (true) {
                int k = 0;
                for (int64_t q = A.inicio[(size_t)atual]; q < A.inicio[(size_t)atual + 1]; ++q) {
                    if (usada[(size_t)A.id[(size_t)q]]) continue;
                    if (k == 8) return false;  // grau acima de 8: não existe em grafo 8-conexo de pixels
                    cand[k] = A.viz[(size_t)q];
                    cand_id[k] = A.id[(size_t)q];
                    ++k;
                }
                if (k == 0) break;
                int escolha = 0;
                if (tem_direcao && k > 1) {
                    double melhor = 0.0;
                    for (int c = 0; c < k; ++c) {
                        const double py = (double)coords[2 * cand[c]] - (double)coords[2 * atual];
                        const double px = (double)coords[2 * cand[c] + 1] - (double)coords[2 * atual + 1];
                        const double nr = std::hypot(py, px);
                        const double p0 = nr > 0 ? py / nr : 0.0;
                        const double p1 = nr > 0 ? px / nr : 0.0;
                        const double v = std::fma(p0, d0, p1 * d1);
                        if (c == 0 || v > melhor) {
                            melhor = v;
                            escolha = c;
                        }
                    }
                }
                const int64_t proximo = cand[escolha];
                usada[(size_t)cand_id[escolha]] = 1;
                const double dy = (double)coords[2 * proximo] - (double)coords[2 * atual];
                const double dx = (double)coords[2 * proximo + 1] - (double)coords[2 * atual + 1];
                const double nr = std::hypot(dy, dx);
                if (nr > 0) {
                    d0 = dy / nr;
                    d1 = dx / nr;
                    tem_direcao = true;
                }
                atual = proximo;
                if (n_nos >= cap_nos) return false;
                nos[n_nos++] = atual;
            }
            if (n_nos - comeco > 1) {
                if (n_caminhos + 1 >= cap_off) return false;
                offsets[++n_caminhos] = n_nos;
            } else {
                n_nos = comeco;
                break;
            }
        }
    }
    return true;
}

}  // namespace

extern "C" {

// Versão da interface de tcc_tracos; grafo_cpp.py confere antes de chamar.
int tcc_grafo_versao() { return 1; }

// A topologia de extrai_tracos depois do grafo: junções, arestas cortadas e caminhos.
//   coords: n*2 int64 (linha, coluna); arestas: m*2 int64 (índices de nó), como constroi_grafo devolve
//   remover: m bytes; 1 = aresta cortada por resolve_juncoes (as limpas são arestas[remover == 0], na ordem)
//   nos, offsets: caminhos de cobre_com_caminhos sobre as limpas; o caminho i é nos[offsets[i]:offsets[i+1]].
//                 Bastam cap_nos = 2*m e cap_off = m + 1
//   resumo: [número de caminhos, total de nós nos caminhos, nós de grau >= 3 no grafo original]
// Devolve 0 se deu certo; 1 se faltou memória; 2 se algum argumento é inválido; 3 se a capacidade não bastou.
int tcc_tracos(const int64_t* coords, int64_t n, const int64_t* arestas, int64_t m, int passos, uint8_t* remover,
               int64_t* nos, int64_t cap_nos, int64_t* offsets, int64_t cap_off, int64_t* resumo) {
    if (n < 0 || m < 0 || (n > 0 && !coords) || (m > 0 && (!arestas || !remover)) || !offsets || !resumo) return 2;
    for (int64_t k = 0; k < 2 * m; ++k)
        if (arestas[k] < 0 || arestas[k] >= n) return 2;
    try {
        Adj A;
        adjacencia(n, arestas, m, A);
        int64_t juncoes = 0;
        for (int64_t i = 0; i < n; ++i) juncoes += grau(A, i) >= 3;
        resolve_juncoes(n, coords, m, passos, A, remover);
        std::vector<int64_t> limpas;
        limpas.reserve((size_t)(2 * m));
        for (int64_t k = 0; k < m; ++k)
            if (!remover[k]) {
                limpas.push_back(arestas[2 * k]);
                limpas.push_back(arestas[2 * k + 1]);
            }
        int64_t n_caminhos = 0, n_nos = 0;
        if (!cobre(n, coords, limpas.data(), (int64_t)(limpas.size() / 2), nos, cap_nos, offsets, cap_off, n_caminhos, n_nos))
            return 3;
        resumo[0] = n_caminhos;
        resumo[1] = n_nos;
        resumo[2] = juncoes;
    } catch (const std::bad_alloc&) {
        return 1;
    }
    return 0;
}

}  // extern "C"
