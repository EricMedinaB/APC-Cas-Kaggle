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
    ruta_manifest: Path | None = None
    hash_manifest: str | None = None
    semilla_efectiva: int | None = None
    hash_dataset: str | None = None
