"""
Created on 10/11/2026
@author: Eric Medina
"""
import json
import os
import tempfile
from pathlib import Path

import pandas as pd
from pydantic import BaseModel

# ========
# JSON
# ========

def guardarJSON(
    archivo: BaseModel,
    ruta: Path | str
) -> None:

    ruta = Path(ruta)

    # Una serialización fallida debe dejar intacto el destino.
    contenido = archivo.model_dump_json(indent=4)

    # Crear el directorio si no existe
    ruta.parent.mkdir(parents=True, exist_ok=True)

    ruta_temporal = None

    try:
        # El temporal debe estar en el mismo directorio
        # para permitir un reemplazo atómico.
        fd, nombre_temporal = tempfile.mkstemp(
            prefix=f".{ruta.name}.",
            suffix=".tmp",
            dir=ruta.parent
        )

        ruta_temporal = Path(nombre_temporal)

        with os.fdopen(fd, "w", encoding="utf-8") as fichero:
            fichero.write(contenido)
            fichero.flush()
            os.fsync(fichero.fileno())

        # Sustituir el destino solo cuando el archivo
        # temporal se ha escrito correctamente.
        os.replace(ruta_temporal, ruta)

    finally:
        if ruta_temporal is not None:
            ruta_temporal.unlink(missing_ok=True)

    print(f"    [GUARDADO   ] JSON: {ruta}", flush=True)


def cargarJSON(
        ruta: Path | str,
        modelo: type[BaseModel]
) -> BaseModel:
    ruta = Path(ruta)

    contenido = ruta.read_text(encoding="utf-8")
    return modelo.model_validate_json(contenido)


def guardarDatosJSON(datos: dict, ruta: Path) -> None:
    """Publica un diccionario como JSON estricto mediante escritura atómica."""
    guardarTexto(json.dumps(datos, ensure_ascii=False, indent=2, allow_nan=False) + "\n", ruta)

def crearDirectorio(ruta: Path | str) -> None:
    ruta = Path(ruta)
    ruta.mkdir(parents=True, exist_ok=True)

# ========
# CSV
# ========

def guardarCSV(
    dataframe: pd.DataFrame,
    ruta: Path | str,
    index: bool = False
) -> None:

    ruta = Path(ruta)

    # Crear el directorio si no existe
    ruta.parent.mkdir(parents=True, exist_ok=True)

    ruta_temporal = None

    try:
        # Crear un archivo temporal en el mismo directorio
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            prefix=f".{ruta.name}.",
            suffix=".tmp",
            dir=ruta.parent,
            delete=False
        ) as fichero:

            ruta_temporal = Path(fichero.name)

            dataframe.to_csv(
                fichero,
                index=index,
                lineterminator="\n",
            )

            # Fuerza la escritura del temporal antes de reemplazar el destino.
            fichero.flush()
            os.fsync(fichero.fileno())

        # Reemplazar el destino de forma atómica
        os.replace(ruta_temporal, ruta)

    finally:
        if ruta_temporal is not None:
            ruta_temporal.unlink(missing_ok=True)

    print(f"    [GUARDADO   ] CSV: {ruta}", flush=True)


# ===================
# TEXTO / MARKDOWN
# ===================

def guardarTexto(contenido: str, ruta: Path | str) -> None:
    """Guarda texto UTF-8 de forma atómica, como guardarJSON()."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta_temporal = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n",
            prefix=f".{ruta.name}.", suffix=".tmp",
            dir=ruta.parent, delete=False,
        ) as fichero:
            ruta_temporal = Path(fichero.name)
            fichero.write(contenido)
            fichero.flush()
            os.fsync(fichero.fileno())
        os.replace(ruta_temporal, ruta)
    finally:
        if ruta_temporal is not None:
            ruta_temporal.unlink(missing_ok=True)
    print(f"    [GUARDADO   ] Texto: {ruta}", flush=True)
