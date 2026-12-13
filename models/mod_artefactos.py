"""
Created on 12/11/2026
@author: Eric Medina
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, JsonValue

class Artefacto(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    
    tipo: str = Field(min_length=1)
    ruta: Path
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("ruta")
    @classmethod
    def validarRuta(cls, ruta: Path) -> Path:
        """Exige una ruta independiente del directorio de trabajo y la resuelve."""
        if not ruta.is_absolute():
            raise ValueError(
                f"La ruta del artefacto debe ser absoluta: {ruta}"
            )

        return ruta.resolve()

class ReferenciaArtefacto(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clave: str = Field(min_length=1)
    entrada: str | None = None

class EspecificacionArtefacto(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tipo: str = Field(min_length=1)

class ErrorArtefacto(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tipo: str = Field(min_length = 1)
    error: str | None = None