# glare tone

Converte uma fotografia em cenário de quadrinho em preto e branco: linha, retícula de pontos e preto sólido.
É um pipeline paramétrico, sem modelo generativo: cada decisão vem de um filtro, de um limiar ou de uma regra
sobre a foto, e a mesma foto dá sempre a mesma imagem.

Código do Trabalho de Conclusão de Curso em Ciência da Computação (UFRGS, 2026). A base técnica é o
*domain transform* (Gastal e Oliveira, SIGGRAPH 2011), na realização de convolução normalizada (NC).

## Uso

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python glare_tone.py foto.jpg saida/
```

Saem quatro PNGs com o maior lado de 2000 px: `_final` (a imagem composta), `_linha`, `_tom` (retícula e linha)
e `_preto`. A foto é levada a 2000 px no maior lado antes de tudo, porque os parâmetros são medidos em pixels e
foram ajustados nessa resolução.

Partes do pipeline têm uma versão em C++ (`src/cpp/`), compilada na primeira execução com o `g++` e o OpenMP
da máquina, em `build/`. Sem compilador, o pipeline usa a versão em Python, que dá o mesmo resultado, mais
devagar. A variável `TCC_IMPL=python` força o Python.

## O que cada arquivo faz

| Etapa | Arquivos |
|---|---|
| Abstração: NC aplicado três vezes, σs = 20, σr = 0,2 | `src/dt/`, `src/tracos/abstracao.py` |
| Linha do XDoG: camada de padrão, detecção, limpeza por traço e por região, histerese por traço | `src/etapas.py` (`linha_do_xdog`), `src/xdog.py`, `src/tracos/`, `src/superpixels.py`, `src/linha_xdog_aux.py` |
| FDoG | `src/linha_fdog.py`, `src/fluxo.py` |
| Linha híbrida | `src/hibrida.py` |
| Pós-processamento: prolongamento e céu | `src/linha_pos.py` |
| Tom por região, mínimo de branco, textura densa e ilhas | `src/tom_regiao.py`, `src/segmentacao.py` |
| Preto sólido, retícula e composição | `src/tom_preto.py`, `src/preto.py` |
| O pipeline inteiro, em ordem | `src/etapas.py` (`processa`) |

## Atalhos da interface

A monografia (Capítulo 6) descreve uma interface de ajuste local, em que o usuário seleciona áreas, troca tons, apaga e
desenha linha e exporta o resultado em camadas, num arquivo PSD. O código dela ainda não está neste repositório. Os
atalhos são os do Photoshop sempre que ele tem uma função equivalente.

| Atalho | Função |
|---|---|
| W, Shift+W | varinha, mancha de tom |
| L, Shift+L | laço poligonal, laço livre; com Shift, o laço poligonal prende o ângulo em múltiplos de 45° |
| M, R | retângulo; R alterna entre pegar a área e pegar as regiões |
| E, P, I, H | borracha, caneta, conta-gotas, mão (ou espaço segurado) |
| Shift, Alt | somar à seleção, subtrair da seleção |
| Ctrl+D, Ctrl+A, Ctrl+Shift+I | limpar, selecionar tudo, inverter a seleção |
| Ctrl+E | expandir a seleção em 1 pixel |
| Ctrl+Alt+R | refinar a seleção pelo GrabCut |
| 0 a 4, A | classe de tom, do branco (0) ao preto (4); A volta ao tom automático |
| X, [ e ] | caneta em preto ou em branco; espessura da caneta |
| Shift+clique, Alt+clique | borracha em trecho reto a partir de uma âncora; borracha no traço inteiro |
| Delete | apagar a linha dentro da seleção |
| Ctrl+clique | na imagem, ir para a camada de cima naquele ponto; no nome, selecionar a camada |
| / | travar a edição na camada ativa |
| Ctrl+] e Ctrl+[ | subir e descer a camada ativa |
| V, O | alternar cinzas e retícula; mostrar a foto por cima |
| Ctrl+Z, Ctrl+Shift+Z | desfazer, refazer |
| Ctrl+S, Ctrl+Alt+S | salvar as edições, exportar as camadas |

## Reprodutibilidade

Os módulos são as mesmas funções que geraram os resultados da monografia, com os parâmetros finais. Nas 16 cenas
do conjunto de teste, cada etapa daqui sai igual, pixel a pixel, à saída guardada do trabalho, da foto abstraída à
imagem composta. As versões das bibliotecas estão fixas em `requirements.txt`.

A implementação do NC em `src/dt/nc.py` é uma reimplementação em Python feita a partir do código de referência
dos autores do *domain transform*, disponível em <http://inf.ufrgs.br/~eslgastal/DomainTransform/>, e dá
resultado idêntico ao dele. O código de referência não está neste repositório.

## Referências

- E. S. L. Gastal e M. M. Oliveira. Domain Transform for Edge-Aware Image and Video Processing. *ACM Transactions
  on Graphics* (SIGGRAPH), 2011.
- H. Winnemöller, J. E. Kyprianidis e S. C. Olsen. XDoG: An eXtended difference-of-Gaussians compendium including
  advanced image stylization. *Computers & Graphics*, 2012.
- H. Kang, S. Lee e C. K. Chui. Coherent Line Drawing. *NPAR*, 2007.
- J. E. Kyprianidis e J. Döllner. Image Abstraction by Structure Adaptive Filtering. *EG UK Theory and Practice
  of Computer Graphics*, 2008.
- R. Achanta et al. SLIC Superpixels Compared to State-of-the-Art Superpixel Methods. *IEEE TPAMI*, 2012.
- P. F. Felzenszwalb e D. P. Huttenlocher. Efficient Graph-Based Image Segmentation. *IJCV*, 2004.

## Licença

MIT. Ver `LICENSE`.
