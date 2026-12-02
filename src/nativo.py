"""
Biblioteca nativa (C++) do pipeline, chamada por ctypes (versão compilada, etapa 1, 2026-11-20).

Decisão de 2026-11-19 (diário): o C++ entra como biblioteca chamada pelo Python de hoje, etapa por etapa, e cada
etapa só troca depois de sair igual à do Python nas 16 cenas. O Python continua sendo o gabarito.

O que este módulo faz:
- compila todos os `src/cpp/*.cpp` numa biblioteca só, com o g++ e o OpenMP da máquina, e a carrega. O nome do
  arquivo leva uma assinatura dos fontes e das flags (`build/libtcc-<assinatura>.so`): fonte mudado, biblioteca
  nova; mesmo fonte, a mesma, inclusive nas cópias de `scripts/` e `src/` que `tempo_pipeline.py` e
  `processa_foto.py` fazem (elas apontam `TCC_BUILD` para o `build/` do repositório). `build/` fica fora do git e
  pode ser apagada a qualquer hora;
- decide se o pipeline usa o C++, pela variável de ambiente `TCC_IMPL`:
    auto    (padrão) C++ se compilar e carregar; senão avisa uma vez e usa o Python, que dá o mesmo resultado
    cpp     C++ obrigatório: erro se não compilar
    python  só o Python (o gabarito), em todo o pipeline

Flags fixas: -O3, OpenMP, -ffp-contract=off (sem FMA) e sem -ffast-math, para o arredondamento ser o do numpy.
Threads: o padrão do OpenMP (todos os núcleos lógicos); `OMP_NUM_THREADS` muda. Num processo filho criado por
fork depois de a biblioteca ser usada, o C++ passa a rodar com 1 thread: o OpenMP do GCC não sobrevive a fork com
as threads já criadas, e vários processos com várias threads cada só disputariam os mesmos núcleos.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import sys
from pathlib import Path

__all__ = ["modo", "usa_cpp", "biblioteca", "compila", "funcao", "ErroNativo"]

RAIZ = Path(__file__).resolve().parents[1]
FONTES = RAIZ / "src" / "cpp"
FLAGS = ("-O3", "-fopenmp", "-ffp-contract=off", "-std=c++17", "-shared", "-fPIC")
SUFIXO = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
MODOS = ("auto", "cpp", "python")

_lib = None
_avisado = False


class ErroNativo(RuntimeError):
    """A biblioteca C++ não compilou ou não carregou."""


def modo():
    m = os.environ.get("TCC_IMPL", "auto").strip().lower() or "auto"
    if m not in MODOS:
        raise ValueError(f"TCC_IMPL={m!r}; use um de {MODOS}")
    return m


def _fontes():
    return sorted(p for p in FONTES.iterdir() if p.suffix in (".cpp", ".h", ".hpp"))


def _assinatura():
    h = hashlib.sha256(" ".join(FLAGS).encode())
    for p in _fontes():
        h.update(p.name.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()[:12]


def compila():
    """Caminho da biblioteca para os fontes de agora; compila se ainda não existe."""
    pasta = Path(os.environ.get("TCC_BUILD") or RAIZ / "build")
    alvo = pasta / f"libtcc-{_assinatura()}{SUFIXO}"
    if alvo.exists():
        return alvo
    pasta.mkdir(parents=True, exist_ok=True)
    tmp = alvo.with_name(f"{alvo.name}.{os.getpid()}.tmp")
    cpps = [str(p) for p in _fontes() if p.suffix == ".cpp"]
    cmd = ["g++", *FLAGS, "-o", str(tmp), *cpps]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
    except OSError as e:
        raise ErroNativo(f"não achei o g++ ({e})") from e
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise ErroNativo(f"g++ falhou:\n{r.stderr.strip()}")
    os.replace(tmp, alvo)          # atômico: outro processo nunca vê a biblioteca pela metade
    return alvo


def _no_filho():
    if _lib is not None:
        _lib.tcc_define_threads(1)


def biblioteca():
    """A biblioteca carregada (compila na primeira vez). Levanta ErroNativo se não der."""
    global _lib
    if _lib is None:
        caminho = compila()
        try:
            lib = ctypes.CDLL(str(caminho))
        except OSError as e:
            raise ErroNativo(f"não carreguei {caminho} ({e})") from e
        lib.tcc_versao.restype = ctypes.c_int
        lib.tcc_versao.argtypes = []
        lib.tcc_threads.restype = ctypes.c_int
        lib.tcc_threads.argtypes = []
        lib.tcc_define_threads.restype = None
        lib.tcc_define_threads.argtypes = [ctypes.c_int]
        _lib = lib
        if hasattr(os, "register_at_fork"):
            os.register_at_fork(after_in_child=_no_filho)
    return _lib


def funcao(nome, restype, argtypes):
    """Uma função da biblioteca, com os tipos declarados."""
    f = getattr(biblioteca(), nome)
    f.restype = restype
    f.argtypes = argtypes
    return f


def usa_cpp():
    """True se o pipeline deve chamar o C++ (ver TCC_IMPL no topo)."""
    global _avisado
    m = modo()
    if m == "python":
        return False
    try:
        biblioteca()
        return True
    except ErroNativo as e:
        if m == "cpp":
            raise
        if not _avisado:
            print(f"[nativo] C++ indisponível; usando o Python, mesmo resultado, mais devagar. {e}", file=sys.stderr)
            _avisado = True
        return False
