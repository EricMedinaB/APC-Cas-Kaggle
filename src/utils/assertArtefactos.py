"""
Created on 13/11/2026
@author: Eric Medina
"""

from pathlib import Path

from models.mod_artefactos import Artefacto

def validarRutasArtefactos(
    artefactos: dict[str, Artefacto]
) -> None:

    for clave, artefacto in artefactos.items():
        ruta = Path(artefacto.ruta)

        if not ruta.exists():
            raise FileNotFoundError(
                f"El artefacto '{clave}' de tipo "
                f"'{artefacto.tipo}' no existe: {ruta}"
            )     

