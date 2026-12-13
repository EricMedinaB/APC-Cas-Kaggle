"""
Created on 9/11/2026
@author: Eric Medina
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field

# Seed

Seed = Annotated[int, Field(ge=0, le=2**32 - 1)]

# ============
# DIAGNÓSTICOS
# ============

Diagnostico1 = Literal["no_cicatricial", "cicatricial"]
MARCADORES_AUSENCIA = frozenset({
    "", "na", "n/a", "nan", "nat", "none", "null", "<na>", "n/d", "sin dato", "sin datos",
})
DIAGNOSTICOS_AUSENTES = frozenset({"desconocido", "no_aplicable"})


def esNombreSubtipo(valor: object) -> bool:
    """Comprueba el formato de un nombre de subtipo sin normalizarlo."""
    return (
        isinstance(valor, str)
        and bool(valor)
        and valor == valor.strip()
        and valor not in (".", "..")
        and not any(caracter in valor for caracter in "/\\\x00\r\n")
    )


def _validarSubtipo(valor: str) -> str:
    if not esNombreSubtipo(valor) or valor.casefold() in MARCADORES_AUSENCIA | DIAGNOSTICOS_AUSENTES:
        raise ValueError("Se requiere una etiqueta de subtipo válida y presente")
    return valor


Diagnostico2 = Annotated[str, Field(strict=True, min_length=1), AfterValidator(_validarSubtipo)]
CampoDiagnostico = Literal["diagnostico1", "diagnostico2"]
MapeoClases = dict[CampoDiagnostico, dict[Diagnostico2, Diagnostico2]]

# =========================
# CARACTERÍSTICAS (REVISAR)
# =========================

Genero = Literal["hombre", "mujer"]
Centro = Literal["centro1", "centro2"]

class Caracteristicas(BaseModel):
    genero: Genero
    edad: int
    centro: Centro

# =====================
# PARTICIONES
# =====================

Particiones = Literal["global", "train", "validacion", "test_interno", "test_externo"]

    
