"""
Created on 09/12/2026
@author: Eric Medina

Parámetros específicos y expansión de la comparación de modelos congelados.
"""

from dataclasses import dataclass
from itertools import product
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from models.mod_clasificadores import (
    Activacion, Booleano, CapasOcultas, ClasificadorLinear, ClasificadorMLP,
    ConfiguracionClasificador, Dropout, EnteroPositivo, Normalizacion,
)
Positivo = Annotated[float, Field(gt=0, strict=True, allow_inf_nan=False)]
NoNegativo = Annotated[float, Field(ge=0, strict=True, allow_inf_nan=False)]


class OpcionesComparacion(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GridClasificadorMLP(OpcionesComparacion):
    tipo: Literal["mlp"] = "mlp"
    capas_ocultas: list[CapasOcultas] = Field(min_length=1, default_factory=lambda: [[128]])
    activacion: list[Activacion] = Field(min_length=1, default_factory=lambda: ["relu"])
    dropout: list[Dropout] = Field(min_length=1, default_factory=lambda: [0.0])
    normalizacion: list[Normalizacion] = Field(min_length=1, default_factory=lambda: ["ninguna"])
    bias: list[Booleano] = Field(min_length=1, default_factory=lambda: [True])


GridClasificador = Annotated[ClasificadorLinear | GridClasificadorMLP, Field(discriminator="tipo")]


class GridEntrenamiento(OpcionesComparacion):
    learning_rate: list[Positivo] = Field(min_length=1, default_factory=lambda: [0.001])
    weight_decay: list[NoNegativo] = Field(min_length=1, default_factory=lambda: [0.0001])
    epocas: list[EnteroPositivo] = Field(min_length=1, default_factory=lambda: [30])
    batch_size: list[EnteroPositivo] = Field(min_length=1, default_factory=lambda: [64])
    balancear_clases: list[Booleano] = Field(min_length=1, default_factory=lambda: [False])


class HiperparametrosCabeza(OpcionesComparacion):
    learning_rate: Positivo
    weight_decay: NoNegativo
    epocas: EnteroPositivo
    batch_size: EnteroPositivo
    balancear_clases: Booleano


class GuardadoModelos(OpcionesComparacion):
    estrategia: Literal[
        "ninguno", "todos", "mejores_globales", "mejores_por_backbone", "mejores_por_backbone_clasificador",
    ] = "mejores_por_backbone"
    top_k: EnteroPositivo = 1


@dataclass(frozen=True)
class ConfiguracionCongelada:
    id: str
    entrada: str
    clasificador: ConfiguracionClasificador
    entrenamiento: HiperparametrosCabeza


def _expandirGrid(grid: dict):
    # dict conserva el orden del contrato y elimina los valores repetidos en cada eje.
    ejes = [dict.fromkeys(tuple(v) if isinstance(v, list) else v for v in valores) for valores in grid.values()]
    for valores in product(*ejes):
        yield dict(zip(grid, valores, strict=True))


def expandirConfiguraciones(backbones, clasificadores, entrenamiento) -> list[ConfiguracionCongelada]:
    """Expande el producto cartesiano sin acceder a los datos del experimento."""
    arquitecturas = {}
    for grid in clasificadores:
        opciones = ({},) if grid.tipo == "linear" else _expandirGrid(grid.model_dump(exclude={"tipo"}))
        for valores in opciones:
            clasificador = ClasificadorLinear() if grid.tipo == "linear" else ClasificadorMLP(**valores)
            arquitecturas.setdefault(clasificador.model_dump_json(), clasificador)
    hiperparametros = list(_expandirGrid(entrenamiento.model_dump()))
    combinaciones = product(backbones, arquitecturas.values(), hiperparametros)
    return [
        ConfiguracionCongelada(f"c{i:03d}", entrada.id, clasificador, HiperparametrosCabeza(**valores))
        for i, (entrada, clasificador, valores) in enumerate(combinaciones, 1)
    ]
