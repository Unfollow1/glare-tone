"""
Traços: esqueleto, grafo, atributos e decisões por traço inteiro.

No repositório `glare-tone`, só o que o pipeline final usa.
"""

from .grafo import Traco, constroi_grafo, esqueletiza, extrai_tracos, resolve_juncoes

__all__ = ["Traco", "constroi_grafo", "esqueletiza", "extrai_tracos", "resolve_juncoes"]
