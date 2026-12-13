"""
Created on 10/12/2026
@author: Eric Medina

Composición y expansión determinista de ensembles para comparación OOF.
"""

from dataclasses import dataclass
from itertools import combinations
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from models.mod_metricas_clasificacion import EvaluacionComparativa

IdCandidato = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]*$", max_length=48)]
TamanoEnsemble = Annotated[int, Field(ge=2, strict=True)]


class PredictorCandidato(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: IdCandidato
    predicciones_oof: str = Field(min_length=1, pattern=r"\S")


class DefinicionEnsemble(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: IdCandidato
    miembros: list[IdCandidato] = Field(min_length=2)

    @model_validator(mode="after")
    def validarMiembros(self):
        if len(set(self.miembros)) != len(self.miembros):
            raise ValueError(f"{self.id}: los miembros deben ser distintos")
        return self


class CombinacionesAutomaticas(BaseModel):
    model_config = ConfigDict(extra="forbid")

    numero_predictores: list[TamanoEnsemble] = Field(min_length=1)

    @field_validator("numero_predictores")
    @classmethod
    def ordenarTamanos(cls, tamanos: list[int]) -> list[int]:
        return sorted(set(tamanos))


class EvaluacionEnsembles(EvaluacionComparativa):
    calcular_brier_score: bool = Field(default=True, strict=True)
    calcular_nll: bool = Field(default=True, strict=True)


@dataclass(frozen=True)
class ExpansionEnsembles:
    ensembles: dict[str, tuple[str, ...]]
    explicitos: int
    automaticos: int
    duplicados: int


def expandirEnsembles(
    predictores: list[PredictorCandidato],
    explicitos: list[DefinicionEnsemble],
    automaticas: CombinacionesAutomaticas | None,
) -> ExpansionEnsembles:
    """Expande parámetros validados, priorizando el primer ID explícito de cada composición."""
    ids = sorted(p.id for p in predictores)
    reservados = set(ids) | {e.id for e in explicitos}
    ensembles = {}
    vistos = set()
    for ensemble in explicitos:
        miembros = tuple(sorted(ensemble.miembros))
        if miembros not in vistos:
            vistos.add(miembros)
            ensembles[ensemble.id] = miembros

    consecutivo = total_automaticos = 0
    for tamano in automaticas.numero_predictores if automaticas else ():
        for miembros in combinations(ids, tamano):
            total_automaticos += 1
            if miembros in vistos:
                continue
            consecutivo += 1
            while f"e{consecutivo:03d}" in reservados:
                consecutivo += 1
            ensembles[f"e{consecutivo:03d}"] = miembros

    return ExpansionEnsembles(
        ensembles, len(explicitos), total_automaticos, len(explicitos) + total_automaticos - len(ensembles),
    )
