"""
Created on 09/12/2026
@author: Eric Medina

Contratos compartidos de selección y reducción de métricas de clasificación.
"""

from dataclasses import dataclass
from math import isfinite

from pydantic import BaseModel, ConfigDict, Field, model_validator

from models.mod_clasificadores import Booleano, EnteroPositivo


@dataclass(frozen=True)
class DefinicionMetrica:
    nombre: str
    escalar: str | None
    direccion: str | None

    def reducir(self, resultado: dict) -> float | None:
        valor = resultado.get(self.escalar) if self.escalar else None
        return float(valor) if valor is not None and isfinite(valor) else None


def _metrica(
    nombre: str, escalar: str | None = "macro", *,
    direccion: str | None = "maximizar", habilitada: bool = True,
):
    """Asocia la reducción al mismo campo que activa la métrica en el JSON."""
    return Field(default=habilitada, strict=True, json_schema_extra={
        "title": nombre, "reduccion": escalar, "direccion": direccion,
    })


class SeleccionMetricasClasificacion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    calcular_accuracy: bool = _metrica("Accuracy", "valor")
    calcular_balanced_accuracy: bool = _metrica("Balanced accuracy", "valor")
    calcular_precision: bool = _metrica("Precisión")
    calcular_recall: bool = _metrica("Sensibilidad")
    calcular_especificidad: bool = _metrica("Especificidad")
    calcular_f1: bool = _metrica("F1")
    calcular_auroc: bool = _metrica("AUROC")
    calcular_auprc: bool = _metrica("AUPRC trapezoidal")
    calcular_average_precision: bool = _metrica("Average Precision")
    calcular_mcc: bool = _metrica("MCC", "valor")
    calcular_vpn: bool = _metrica("Valor predictivo negativo", None, direccion=None)
    calcular_matriz_confusion: bool = _metrica("Matriz de confusión", None, direccion=None)
    calcular_brier_score: bool = _metrica("Brier Score", "valor", direccion="minimizar", habilitada=False)
    calcular_nll: bool = _metrica("Negative Log-Likelihood", "valor", direccion="minimizar", habilitada=False)

    def metricasHabilitadas(self) -> tuple[str, ...]:
        return tuple(metrica for metrica in METRICAS_CLASIFICACION if getattr(self, f"calcular_{metrica}"))


DEFINICIONES_METRICAS = {
    campo.removeprefix("calcular_"): DefinicionMetrica(
        info.json_schema_extra["title"], info.json_schema_extra["reduccion"], info.json_schema_extra["direccion"],
    )
    for campo, info in SeleccionMetricasClasificacion.model_fields.items()
}
METRICAS_CLASIFICACION = tuple(DEFINICIONES_METRICAS)


class EvaluacionComparativa(SeleccionMetricasClasificacion):
    metrica_seleccion: str = "auroc"

    @model_validator(mode="after")
    def validarSeleccion(self):
        metrica = DEFINICIONES_METRICAS.get(self.metrica_seleccion)
        if metrica is None or metrica.direccion is None:
            raise ValueError(f"Métrica de selección desconocida o no ordenable: {self.metrica_seleccion}")
        if self.metrica_seleccion not in self.metricasHabilitadas():
            raise ValueError("La métrica seleccionada debe estar habilitada")
        return self


class GraficosComparativos(BaseModel):
    model_config = ConfigDict(extra="forbid")

    habilitado: Booleano = True
    max_configuraciones: EnteroPositivo = 20
