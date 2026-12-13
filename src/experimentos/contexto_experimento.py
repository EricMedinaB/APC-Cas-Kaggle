"""
Created on 12/11/2026
@author: Eric Medina
"""

from dataclasses import dataclass
from pathlib import Path

from models.mod_artefactos import Artefacto

@dataclass(frozen=True)
class ContextoExperimento:
    entradas: dict[str, Artefacto]
    directorio: Path | str
    ruta_dataset: Path
    mostrar_imagenes: bool