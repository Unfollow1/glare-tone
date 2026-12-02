"""
Port em Python do domain transform (Gastal e Oliveira, SIGGRAPH 2011).

Uso: `from dt import nc`. O `nc` é o Python, gabarito da versão compilada; `nc_cpp` é a mesma conta em C++, igual
bit a bit (2026-11-20). O pipeline escolhe entre os dois por `nativo.usa_cpp()`.

Cuidado: `dt.nc` é ambíguo — existe o submódulo `dt/nc.py` e a função `nc`
reexportada aqui, que tem precedência. `import dt.nc as x` devolve a **função**,
não o módulo. Para chegar ao módulo, use `importlib.import_module("dt.nc")`.
"""

from .nc import NormalizationMap, nc
from .nc_cpp import nc_cpp

__all__ = ["nc", "nc_cpp", "NormalizationMap"]
