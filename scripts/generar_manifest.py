"""Reconstruye el manifest de clasificación a partir de archivos físicos."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

# Permite ejecutar «python scripts/generar_manifest.py» desde la CLI.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.archivos import guardarCSV, guardarTexto
from src.utils.utils_brisc import (
    CAMPOS_MANIFEST, ERRORES_IMAGEN, abrirJPEG, cargarManifest, comprobarAcompanantes,
    estructuraImagen, interpretarNombre, recorrerDataset,
)

NOMBRES = ("manifest.csv", "manifest.json", "manifest.csv.sha256", "manifest.json.sha256")


@contextmanager
def _bloquearSalida(salida: Path):
    bloqueo = salida / ".generar_manifest.lock"
    try:
        archivo = bloqueo.open("x", encoding="utf-8")
    except FileExistsError as error:
        raise ValueError(f"Hay otra publicación en curso o un bloqueo pendiente: {bloqueo}") from error
    try:
        archivo.close()
        yield
    finally:
        bloqueo.unlink()


def _publicar(staging: Path, salida: Path, anteriores: dict[str, bytes]) -> None:
    publicados = []
    try:
        for nombre in NOMBRES:
            (staging / nombre).replace(salida / nombre)
            publicados.append(nombre)
    except OSError:
        for nombre in publicados:
            destino = salida / nombre
            if nombre in anteriores:
                anterior = staging / nombre
                anterior.write_bytes(anteriores[nombre])
                anterior.replace(destino)
            else:
                destino.unlink()
        raise


def generarManifest(raiz: Path, salida: Path) -> list[str]:
    """Publica ambas representaciones y devuelve los problemas detectados."""
    raiz, salida = raiz.resolve(), salida.resolve()
    if not raiz.is_dir():
        raise NotADirectoryError(raiz)
    if salida.is_relative_to(raiz):
        raise ValueError("El directorio del manifest debe estar fuera del dataset.")
    archivos, problemas = recorrerDataset(raiz)
    incidencias = [f"{ruta}: {codigo}. {detalle}" for ruta, codigo, detalle in problemas]
    filas = []
    for ruta in archivos:
        relativa = ruta.relative_to(raiz)
        if ruta.suffix.lower() != ".jpg":
            incidencias.append(f"{relativa.as_posix()}: archivo inesperado o extensión inválida.")
            continue
        fila = dict.fromkeys(CAMPOS_MANIFEST)
        fila.update(relative_path=relativa.as_posix(), filename=ruta.name)
        try:
            nombre = interpretarNombre(ruta.name)
            fila.update(nombre)
            if (not estructuraImagen(relativa.parts)
                    or relativa.parts[:2] != (nombre["split"], nombre["tumor_label"])):
                incidencias.append(f"{relativa.as_posix()}: la estructura no coincide con el nombre.")
        except ValueError as error:
            incidencias.append(f"{relativa.as_posix()}: {error}")
        try:
            contenido = ruta.read_bytes()
            fila.update(file_size_bytes=len(contenido), sha256=hashlib.sha256(contenido).hexdigest())
            gris = abrirJPEG(contenido)
            fila.update(width=gris.width, height=gris.height)
        except ERRORES_IMAGEN as error:
            incidencias.append(f"{relativa.as_posix()}: imagen ilegible. {error}")
        filas.append(fila)

    if not filas:
        incidencias.append("No se encontraron archivos JPG.")
    filas.sort(key=lambda fila: fila["relative_path"])
    salida.mkdir(parents=True, exist_ok=True)
    with _bloquearSalida(salida), tempfile.TemporaryDirectory(dir=salida, prefix=".manifest-") as temporal:
        staging = Path(temporal)
        guardarCSV(pd.DataFrame(filas, columns=CAMPOS_MANIFEST, dtype=object), staging / NOMBRES[0])
        guardarTexto(json.dumps(filas, ensure_ascii=False, indent=2, allow_nan=False) + "\n", staging / NOMBRES[1])
        for nombre in NOMBRES[:2]:
            huella = hashlib.sha256((staging / nombre).read_bytes()).hexdigest()
            guardarTexto(f"{huella}  {nombre}\n", staging / f"{nombre}.sha256")
        escrito = cargarManifest(staging / NOMBRES[0])
        adjuntos = comprobarAcompanantes(escrito)
        if escrito.problemas or adjuntos:
            raise ValueError(f"Error al verificar el manifest generado: {escrito.problemas + adjuntos}")
        for fila, estados in zip(escrito.filas, escrito.estados, strict=True):
            campos = [campo for campo, estado in estados.items() if estado != "valido"]
            if campos:
                incidencias.append(f"{fila['relative_path']}: campos ausentes o inválidos: {', '.join(campos)}.")

        anteriores = {n: (salida / n).read_bytes() for n in NOMBRES if (salida / n).is_file()}
        if anteriores and any(v != (staging / n).read_bytes() for n, v in anteriores.items()):
            # Directorio estable para cada conjunto anterior, incluso si estaba incompleto.
            identidad = hashlib.sha256(
                json.dumps({n: hashlib.sha256(v).hexdigest() for n, v in anteriores.items()}).encode("utf-8")
            ).hexdigest()[:24]
            copia = salida / "copias_manifest" / identidad
            copia.mkdir(parents=True, exist_ok=True)
            for nombre, datos in anteriores.items():
                destino = copia / nombre
                if not destino.exists():
                    shutil.copyfile(salida / nombre, destino)
                if destino.read_bytes() != datos:
                    raise ValueError(f"No se pudo validar la copia del manifest anterior: {destino}")
            print(f"Copia del manifest anterior: {copia}")

        _publicar(staging, salida, anteriores)
    return incidencias


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("salida", type=Path)
    args = parser.parse_args()
    try:
        incidencias = generarManifest(args.dataset, args.salida)
    except (OSError, ValueError) as error:
        print(f"Error al generar el manifest: {error}", file=sys.stderr)
        return 1
    for incidencia in incidencias:
        print(incidencia, file=sys.stderr)
    print(f"Manifest escrito en {args.salida}. Avisos de entrada: {len(incidencias)}.")
    return 2 if incidencias else 0


if __name__ == "__main__":
    sys.exit(main())
