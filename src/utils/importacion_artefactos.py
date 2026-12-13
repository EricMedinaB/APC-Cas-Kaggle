"""
Created on 20/11/2026
@author: Eric Medina

Copias verificadas de artefactos entre ejecuciones del framework.

El archivo fuente debe pertenecer al directorio de la ejecución anterior.
Los hashes de directorio incluyen rutas, archivos y directorios vacíos en orden
estable. No se admiten enlaces simbólicos en los artefactos importados.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from pathlib import Path


def rutaArtefactoParaIO(ruta: Path | str) -> Path:
    """Admite rutas largas de Windows sin alterar las rutas de los descriptores."""
    ruta = Path(ruta)
    if os.name != "nt":
        return ruta
    absoluta = os.path.abspath(ruta)
    prefijo = "\\\\?\\"
    if absoluta.startswith(prefijo):
        return Path(absoluta)
    if absoluta.startswith("\\\\"):
        return Path(prefijo + "UNC\\" + absoluta[2:])
    return Path(prefijo + absoluta)


def sha256Recurso(ruta: Path | str) -> str:
    """SHA-256 de un archivo o hash v2 de un árbol completo de directorios."""
    return _sha256Recurso(ruta, directorio_v1=False)


def _sha256Recurso(ruta: Path | str, *, directorio_v1: bool) -> str:
    recurso = rutaArtefactoParaIO(ruta)
    if recurso.is_symlink():
        raise ValueError(f"No se permiten enlaces simbólicos: {recurso}")
    if not recurso.exists():
        raise FileNotFoundError(f"No existe el recurso: {recurso}")

    digest = hashlib.sha256()
    if recurso.is_file():
        with recurso.open("rb") as fichero:
            for bloque in iter(lambda: fichero.read(1024 * 1024), b""):
                digest.update(bloque)
        return digest.hexdigest()

    if not recurso.is_dir():
        raise ValueError(f"El recurso no es un archivo ni directorio: {recurso}")

    digest.update(b"TREE_SHA256_V1\0" if directorio_v1 else b"TREE_SHA256_V2\0")
    for elemento in sorted(recurso.rglob("*"), key=lambda ruta_elemento: ruta_elemento.relative_to(recurso).as_posix()):
        if elemento.is_symlink():
            raise ValueError(f"Enlace simbólico prohibido en artefacto: {elemento}")
        relativa = elemento.relative_to(recurso).as_posix().encode("utf-8")
        if elemento.is_dir():
            digest.update(b"D\0" + relativa + b"\0")
        elif elemento.is_file():
            digest.update(b"F\0" + relativa + b"\0")
            digest_archivo = digest if directorio_v1 else hashlib.sha256()
            with elemento.open("rb") as fichero:
                for bloque in iter(lambda: fichero.read(1024 * 1024), b""):
                    digest_archivo.update(bloque)
            if not directorio_v1:
                # Tras la ruta terminada en NUL, el digest ocupa siempre 32 bytes.
                digest.update(digest_archivo.digest())
        else:
            raise ValueError(f"Elemento especial no soportado: {elemento}")
    return digest.hexdigest()


def copiarRecursoVerificado(
    origen: Path,
    destino: Path,
    hash_esperado: str | None = None,
    *,
    algoritmo_hash: str | None = None,
) -> str:
    """Copia un recurso a un destino nuevo, comprobando ambos hashes.

    La copia nunca se enlaza al origen. No reemplaza un destino existente.
    La ruta del temporal está en el mismo directorio que el destino.
    """
    origen = rutaArtefactoParaIO(origen)
    destino = rutaArtefactoParaIO(destino)
    if destino.exists() or destino.is_symlink():
        raise FileExistsError(f"Ya existe el destino de importación: {destino}")
    if not destino.parent.is_dir():
        raise NotADirectoryError(f"No existe el directorio destino: {destino.parent}")

    digest_origen = sha256Recurso(origen)
    if hash_esperado is not None:
        digest_verificacion = digest_origen
        if origen.is_dir() and (
            algoritmo_hash == "sha256_recurso_v1"
            or (algoritmo_hash is None and digest_origen != hash_esperado.lower())
        ):
            digest_verificacion = _sha256Recurso(origen, directorio_v1=True)
        if digest_verificacion != hash_esperado.lower():
            raise ValueError(
                f"Hash del origen incorrecto para {origen}. "
                f"Esperado: {hash_esperado}, calculado: {digest_verificacion}"
            )

    temporal: Path | None = None
    try:
        if origen.is_dir():
            temporal = Path(tempfile.mkdtemp(prefix=f".{destino.name}.", dir=destino.parent))
            # La raíz temporal ya está creada: copiar elementos dentro de ella.
            for elemento in origen.iterdir():
                nuevo = temporal / elemento.name
                if elemento.is_symlink():
                    raise ValueError(f"Enlace simbólico prohibido: {elemento}")
                if elemento.is_dir():
                    shutil.copytree(elemento, nuevo, symlinks=True)
                elif elemento.is_file():
                    shutil.copy2(elemento, nuevo)
                else:
                    raise ValueError(f"Elemento especial no soportado: {elemento}")
        else:
            fd, temporal_nombre = tempfile.mkstemp(prefix=f".{destino.name}.", dir=destino.parent)
            os.close(fd)
            temporal = Path(temporal_nombre)
            shutil.copy2(origen, temporal)

        digest_copia = sha256Recurso(temporal)
        if digest_copia != digest_origen:
            raise ValueError(
                f"La copia no coincide con el origen: {origen} -> {destino}"
            )

        if destino.exists() or destino.is_symlink():
            raise FileExistsError(f"Ya existe el destino de importación: {destino}")
        os.replace(temporal, destino)
        temporal = None
        return digest_copia
    finally:
        if temporal is not None:
            if temporal.is_dir() and not temporal.is_symlink():
                shutil.rmtree(temporal)
            else:
                temporal.unlink(missing_ok=True)
