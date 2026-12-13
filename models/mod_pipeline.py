"""
Created on 10/11/2026
@author: Eric Medina
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from models.mod_experimentos import ParametrosExperimento
from models.mod_resultados import RegistroEjecucionExperimento
from models.modelos import Seed

PoliticaResultados = Literal[
    "estricto_total",
    "estricto_parcial",
    "blando"
]

class ParametrosPipeline(BaseModel):
    model_config = ConfigDict(extra="forbid")

    global_seed: Seed = 42
    id: Annotated[int, Field(ge=0)]
    ruta: Path | str | None = None
    ruta_dataset: Path | str
    mostrar_imagenes: bool = False
    experimentos: dict[Annotated[int, Field(ge=0)], ParametrosExperimento]
    politica_resultados: PoliticaResultados

    # IDs de las decisiones de diseño asociadas a la ejecución.
    decisiones_vinculadas: list[str] = Field(default_factory=list)  

    
    @field_validator("experimentos")
    @classmethod
    def validarIdsExperimentos(cls, experimentos):
        """Comprueba que cada clave coincide con el ID que declara su experimento."""
        for id_experimento, experimento in experimentos.items():
            if id_experimento != experimento.id:
                raise ValueError(
                    f"El ID de la clave ({id_experimento}) "
                    f"no coincide con el ID del experimento ({experimento.id})"
                )
        return experimentos


class ResultadosPipeline(BaseModel):
    model_config = ConfigDict(extra="forbid")
    
    resultados_experimentos: list[RegistroEjecucionExperimento]
    duracion_total: float

EstadoDelExperimento = Literal["pendiente", "ejecutado", "bloqueado", "cancelado"]