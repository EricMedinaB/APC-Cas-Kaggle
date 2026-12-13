"""
Created on 10/11/2026
@author: Eric Medina
"""

from typing import get_args

from models.mod_experimentos import ParametrosExperimento
from models.mod_resultados import ResultadosExperimento

def obtenerTiposExperimentos() -> list[str]:
    """Devuelve los valores del discriminador de la unión de parámetros."""
    union_type = get_args(ParametrosExperimento)[0]
    classes = get_args(union_type)

    return [
        get_args(cls.model_fields["type"].annotation)[0]
        for cls in classes
    ]

def obtenerTiposResultados() -> list[str]:
    """Devuelve los valores del discriminador de la unión de resultados."""
    union_type = get_args(ResultadosExperimento)[0]
    classes = get_args(union_type)
    
    return [
        get_args(cls.model_fields["type"].annotation)[0]
        for cls in classes
    ]
