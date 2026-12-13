"""
Created on 10/11/2026
@author: Eric Medina
"""

from abc import ABC, abstractmethod

from models.mod_artefactos import EspecificacionArtefacto
from models.mod_experimentos import ParametrosExperimento
from models.mod_resultados import ResultadosExperimento
from src.experimentos.contexto_experimento import ContextoExperimento


class ExperimentoBase(ABC):

    def __init__(self, parametros: ParametrosExperimento) -> None:
        self.parametros = parametros

    def validarTiposEntradas(self, tipos: dict[str, str]) -> None:
        """Permite comprobar los tipos declarados por los productores antes de ejecutar."""

    @abstractmethod
    def obtenerSalidasPrevistas(
        self
    ) -> dict[str, EspecificacionArtefacto]:
        """Declara los artefactos previstos por clave y tipo a partir de la configuración."""
        raise NotImplementedError

    @abstractmethod
    def ejecutar(
        self,
        contexto: ContextoExperimento
    ) -> ResultadosExperimento:
        """Ejecuta el experimento con las entradas y rutas que proporciona el pipeline."""
        raise NotImplementedError
