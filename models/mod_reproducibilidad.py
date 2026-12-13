"""
Created on 10/11/2026
@author: Eric Medina
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel

class Equipo(BaseModel):
    plataforma: str
    procesador: str
    gpu: str | None
    cuda: str | None
    vram_bytes: Any

    
class InformacionRun(BaseModel):
    # Entorno
    fecha_inicio_utc: datetime
    version_python: str
    ejecutable_python: str
    versiones_librerias: dict[str, Any]

    # Hardware
    equipo: Equipo

    # Git
    version_git: str | None
    git_dirty: bool | None

    # Dataset
    hash_dataset: str
    manifest_dataset: dict
    hash_manifest: str | None = None

    # Reproducibilidad
    configuracion_determinismo: dict[str, bool | str | None]