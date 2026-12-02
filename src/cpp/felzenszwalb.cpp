// Versão compilada do pipeline, etapa 8 (2026-11-23): o núcleo de `_felzenszwalb_cython` do scikit-image 0.26.0
// (src/skimage/segmentation/_felzenszwalb_cy.pyx da tag v0.26.0, com find_root e join_trees de measure/_ccomp.pyx), que
// segmenta a foto abstraída no tom por região (scripts/livre/tom_regiao.py).
//
// O Python (src/felzenszwalb_cpp.py) faz, com o próprio scikit-image e o numpy, tudo o que vem antes dos laços: a
// conversão para float64, o gaussiano, os custos das arestas e o np.argsort deles. O argsort fica no numpy porque não é
// estável e há muitos empates (cores iguais dão custo 0); a ordem dos empates muda a segmentação. Aqui vêm os dois laços
// sequenciais de união e a rotulagem final, termo a termo:
//   - o par de cada aresta sai do índice dela, na ordem de np.vstack([right, down, dright, uright]) e com os pares de
//     np.c_ do Cython, em vez de montar e reordenar os 12 milhões de pares;
//   - inner_cost é float32 no Cython: cint (double) + scale / size (divisão em double, cdivision), gravado em float e
//     comparado com o custo em double. O binário do skimage não usa FMA nem AVX (objdump), e aqui não há o que contrair;
//   - min(a, b) do Cython: b se b < a, senão a;
//   - o "unravel" (flat = flat[flat] até parar) é a raiz de cada pixel, e np.unique(..., return_inverse) é a posição da
//     raiz entre as raízes em ordem crescente;
//   - o find_root/join_trees do skimage foi trocado por um union-find rápido, sem mudar decisão nem rótulo (ver UF).

#include <cmath>
#include <cstdint>
#include <vector>

namespace {

// Union-find com união por tamanho e compressão por metades, no lugar do find_root/join_trees do skimage (que só
// encurta caminhos ao unir e deixa cadeias longas: 9 s por chamada nos laços). A troca não muda nada do que o algoritmo
// decide: a raiz do skimage é sempre o menor índice da componente (join_trees escolhe o mínimo das duas raízes), então
// os rótulos finais dependem só da partição; e tamanho e custo interno são por componente, guardados na raiz, qualquer
// que seja a raiz. Ver o fim de tcc_felz para a numeração.
struct UF {
    std::vector<int64_t> pai;
    std::vector<int64_t> tam;          // tamanho da árvore, para unir a menor na maior (não é o segment_size)
    explicit UF(int64_t n) : pai(n), tam(n, 1) {
        for (int64_t i = 0; i < n; ++i) pai[i] = i;
    }
    inline int64_t raiz(int64_t x) {
        while (pai[x] != x) {
            pai[x] = pai[pai[x]];
            x = pai[x];
        }
        return x;
    }
    inline int64_t une(int64_t a, int64_t b) {     // a e b já são raízes distintas; devolve a raiz nova
        if (tam[a] < tam[b]) {
            const int64_t t = a;
            a = b;
            b = t;
        }
        pai[b] = a;
        tam[a] += tam[b];
        return a;
    }
};

struct Arestas {
    int64_t h, w, nr, nd, ndr, nur;
    // os dois pixels da aresta k (índice na ordem original, antes do argsort)
    inline void par(int64_t k, int64_t& a, int64_t& b) const {
        if (k < nr) {
            const int64_t y = k / (w - 1), x = k % (w - 1);
            a = y * w + x + 1;
            b = y * w + x;
            return;
        }
        k -= nr;
        if (k < nd) {
            const int64_t y = k / w, x = k % w;
            a = (y + 1) * w + x;
            b = y * w + x;
            return;
        }
        k -= nd;
        if (k < ndr) {
            const int64_t y = k / (w - 1), x = k % (w - 1);
            a = (y + 1) * w + x + 1;
            b = y * w + x;
            return;
        }
        k -= ndr;
        const int64_t y = k / (w - 1), x = k % (w - 1);
        a = y * w + x + 1;
        b = (y + 1) * w + x;
    }
};

}  // namespace

extern "C" {

int tcc_felz_versao() { return 2; }

// Os custos das arestas do _felzenszwalb_cython: np.sqrt(np.sum((a - b) * (a - b), axis=-1)) para right, down, dright
// e uright, nessa ordem, cada um em ordem de linha. A soma no eixo dos canais (4 ou 5) é em sequência no numpy (abaixo de
// 8 elementos não há soma em pares), começando do primeiro canal; os termos são >= 0, então começar do zero dá o mesmo.
// image: h*w*c float64 contíguo (depois do gaussiano). saida: n_custos float64.
int tcc_felz_custos(const double* image, int64_t h, int64_t w, int64_t c, double* saida) {
    if (h < 2 || w < 2 || c < 1 || c >= 8 || !image || !saida) return 2;
    const int64_t nr = h * (w - 1), nd = (h - 1) * w, ndr = (h - 1) * (w - 1);
    auto custo = [&](int64_t pa, int64_t pb) {
        const double* a = image + pa * c;
        const double* b = image + pb * c;
        double s = 0.0;
        for (int64_t k = 0; k < c; ++k) {
            const double d1 = a[k] - b[k];
            const double d2 = a[k] - b[k];
            const double q = d1 * d2;
            s = k == 0 ? q : s + q;
        }
        return std::sqrt(s);
    };
#pragma omp parallel for schedule(static)
    for (int64_t y = 0; y < h; ++y) {
        for (int64_t x = 0; x + 1 < w; ++x) saida[y * (w - 1) + x] = custo(y * w + x + 1, y * w + x);
        if (y + 1 < h) {
            for (int64_t x = 0; x < w; ++x) saida[nr + y * w + x] = custo((y + 1) * w + x, y * w + x);
            for (int64_t x = 0; x + 1 < w; ++x)
                saida[nr + nd + y * (w - 1) + x] = custo((y + 1) * w + x + 1, y * w + x);
            for (int64_t x = 0; x + 1 < w; ++x)
                saida[nr + nd + ndr + y * (w - 1) + x] = custo((y + 1) * w + x, y * w + x + 1);
        }
    }
    return 0;
}

// costs: n_custos float64 na ordem original; fila: np.argsort(costs) (int64); scale já dividido por 255.
// saida: h*w int64, o rótulo de cada pixel. 2 se os tamanhos não baterem.
int tcc_felz(const double* costs, const int64_t* fila, int64_t n_custos, int64_t h, int64_t w, double scale,
             int64_t min_size, int64_t* saida) {
    if (h <= 0 || w <= 0 || !costs || !fila || !saida) return 2;
    const int64_t nr = h * (w - 1), nd = (h - 1) * w, ndr = (h - 1) * (w - 1);
    if (n_custos != nr + nd + 2 * ndr) return 2;
    const Arestas ar{h, w, nr, nd, ndr, ndr};
    const int64_t n = h * w;
    UF uf(n);
    std::vector<int64_t> segment_size(n, 1);
    std::vector<double> cint(n, 0.0);

    for (int64_t e = 0; e < n_custos; ++e) {
        const int64_t k = fila[e];
        if (k < 0 || k >= n_custos) return 2;
        int64_t a, b;
        ar.par(k, a, b);
        const int64_t seg0 = uf.raiz(a);
        const int64_t seg1 = uf.raiz(b);
        if (seg0 == seg1) continue;
        const float inner_cost0 = (float)(cint[seg0] + scale / (double)segment_size[seg0]);
        const float inner_cost1 = (float)(cint[seg1] + scale / (double)segment_size[seg1]);
        const float menor = (inner_cost1 < inner_cost0) ? inner_cost1 : inner_cost0;
        const double custo = costs[k];
        if (custo < (double)menor) {
            const int64_t soma = segment_size[seg0] + segment_size[seg1];
            const int64_t seg_new = uf.une(seg0, seg1);
            segment_size[seg_new] = soma;
            cint[seg_new] = custo;
        }
    }

    for (int64_t e = 0; e < n_custos; ++e) {
        int64_t a, b;
        ar.par(fila[e], a, b);
        const int64_t seg0 = uf.raiz(a);
        const int64_t seg1 = uf.raiz(b);
        if (seg0 == seg1) continue;
        if (segment_size[seg0] < min_size || segment_size[seg1] < min_size) {
            const int64_t soma = segment_size[seg0] + segment_size[seg1];
            const int64_t seg_new = uf.une(seg0, seg1);
            segment_size[seg_new] = soma;
        }
    }

    // No skimage, o rótulo é a posição da raiz (o menor pixel da componente) entre as raízes em ordem crescente, ou
    // seja, a ordem em que as componentes aparecem varrendo os pixels do primeiro ao último.
    std::vector<int64_t> rotulo(n, -1);
    int64_t prox = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t r = uf.raiz(i);
        if (rotulo[r] < 0) rotulo[r] = prox++;
        saida[i] = rotulo[r];
    }
    return 0;
}

}  // extern "C"
