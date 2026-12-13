"""Paletas, guardado de figuras y mapas de calor compartidos por BRISC."""

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

from src.utils.utils_brisc import DIAGNOSTICOS, PLANOS, SPLITS

if TYPE_CHECKING:
    from src.experimentos.contexto_experimento import ContextoExperimento

COLORES_DIAGNOSTICO = dict(zip(DIAGNOSTICOS, ("#2369a1", "#cf7029", "#2c886a", "#8c5a9e")))
COLORES_SPLIT = dict(zip(SPLITS, ("#276584", "#a14c35")))
COLORES_PLANO = dict(zip(PLANOS, ("#597922", "#875695", "#176d73")))
COLOR_GENERAL = "#476781"
COLORES_ESTADO = {"valido": "#2c886a", "ausente": "#b27731", "invalido": "#a34548"}


def guardarFigura(figura, contexto: "ContextoExperimento", nombre: str, formato: str) -> None:
    try:
        carpeta = Path(contexto.directorio) / "graficos"
        archivo = carpeta / f"{nombre}.{formato}"
        archivo.parent.mkdir(parents=True, exist_ok=True)
        figura.savefig(archivo, dpi=170, bbox_inches="tight", facecolor="white")
        if contexto.mostrar_imagenes:
            plt.show()
    finally:
        plt.close(figura)


def mapaCalor(figura, ax, matriz, filas, columnas, titulo, *, vmin=0, vmax=1, cmap="Blues", unidad=""):
    color = plt.get_cmap(cmap).copy()
    color.set_bad("#ebedf0")
    imagen = ax.imshow(np.ma.masked_invalid(np.asarray(matriz, dtype=float)), aspect="auto",
                       vmin=vmin, vmax=vmax, cmap=color, interpolation="nearest")
    ax.set_xticks(range(len(columnas)), columnas, rotation=45, ha="right")
    ax.set_yticks(range(len(filas)), filas)
    ax.set_title(titulo)
    figura.colorbar(imagen, ax=ax, shrink=0.85, label=unidad)
    return imagen
