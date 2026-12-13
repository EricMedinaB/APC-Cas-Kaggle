"""Identidad de imagen, lectura del manifest y geometría de BRISC 2025."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from math import gcd
from pathlib import Path, PurePosixPath, PureWindowsPath

from PIL import Image

SPLITS = ("train", "test")
TUMORES = {"gl": "glioma", "me": "meningioma", "no": "no_tumor", "pi": "pituitary"}
DIAGNOSTICOS = tuple(TUMORES.values())
PLANOS = {"ax": "axial", "co": "coronal", "sa": "sagittal"}
ESTRATOS = tuple(f"{diagnostico}_{plano}" for diagnostico in DIAGNOSTICOS for plano in PLANOS)
CAMPOS_MANIFEST = (
    "relative_path", "filename", "split", "index", "tumor_code", "tumor_label",
    "plane_code", "plane_label", "sequence", "width", "height", "file_size_bytes", "sha256",
)
ENTEROS = {"index", "width", "height", "file_size_bytes"}
CAMPOS_IDENTIDAD = CAMPOS_MANIFEST[:9]
PATRON_NOMBRE = re.compile(
    r"brisc2025_(train|test)_([0-9]{5})_(gl|me|no|pi)_(ax|co|sa)_t1\.jpg"
)
PATRON_HASH = re.compile(r"[0-9a-f]{64}")
UMBRAL_OSCURO = 5
ERRORES_IMAGEN = (OSError, ValueError, SyntaxError, Image.DecompressionBombError)
NUMERICAS_TECNICAS = ("width", "height", "pixeles", "aspect_ratio", "file_size_bytes", "bytes_por_pixel")
FilaManifest = dict[str, str | int | None]


def interpretarNombre(nombre: str) -> FilaManifest:
    coincidencia = PATRON_NOMBRE.fullmatch(nombre)
    if coincidencia is None or int(coincidencia[2]) == 0:
        raise ValueError(f"Nombre BRISC inválido: {nombre}")
    split, indice, tumor, plano = coincidencia.groups()
    return {
        "filename": nombre, "split": split, "index": int(indice), "tumor_code": tumor,
        "tumor_label": TUMORES[tumor], "plane_code": plano, "plane_label": PLANOS[plano],
        "sequence": "T1",
    }


def partesRuta(relativa: str) -> tuple[str, ...]:
    posix = PurePosixPath(relativa)
    windows = PureWindowsPath(relativa)
    if (not posix.parts or posix.is_absolute() or windows.drive or "\\" in relativa
            or ":" in relativa or "\0" in relativa or ".." in posix.parts
            or posix.as_posix() != relativa):
        raise ValueError(f"Ruta relativa no portable: {relativa!r}")
    return posix.parts


def rutaImagen(raiz: Path, relativa: str) -> Path:
    partes = partesRuta(relativa)
    raiz = raiz.resolve()
    ruta = raiz.joinpath(*partes)
    # Rechazar también enlaces internos: un alias de train podría apuntar a test.
    if ruta.resolve() != ruta:
        raise ValueError(f"Ruta de imagen con enlace o redirección: {relativa}")
    return ruta


def estructuraImagen(partes: tuple[str, ...]) -> bool:
    return len(partes) == 3 and partes[0] in SPLITS and partes[1] in DIAGNOSTICOS


def recorrerDataset(raiz: Path) -> tuple[list[Path], list[tuple[str, str, str]]]:
    """Enumera archivos físicos y permite informar de incidencias incluso fuera del manifest."""
    archivos = []
    incidencias = []

    for split in SPLITS:
        if not (raiz / split).is_dir():
            incidencias.append((split, "split_ausente", "No existe la carpeta oficial."))
            continue
        for diagnostico in DIAGNOSTICOS:
            relativa = f"{split}/{diagnostico}"
            if not (raiz / relativa).is_dir():
                incidencias.append((relativa, "diagnostico_ausente", "No existe la carpeta de diagnóstico."))

    def errorRecorrido(error: OSError) -> None:
        relativa = Path(error.filename).relative_to(raiz).as_posix()
        incidencias.append((relativa, "directorio_ilegible", str(error)))

    for carpeta, directorios, nombres in os.walk(raiz, onerror=errorRecorrido):
        for nombre in sorted(directorios + nombres):
            ruta = Path(carpeta) / nombre
            relativa = ruta.relative_to(raiz)
            if ruta.is_symlink() or (hasattr(ruta, "is_junction") and ruta.is_junction()):
                if nombre in directorios:
                    directorios.remove(nombre)
                incidencias.append((relativa.as_posix(), "enlace", "Se requiere un archivo o carpeta física."))
            elif nombre in directorios:
                partes = relativa.parts
                if (partes[0] not in SPLITS or len(partes) > 2
                        or (len(partes) == 2 and partes[1] not in DIAGNOSTICOS)):
                    incidencias.append((relativa.as_posix(), "directorio_inesperado", "Se espera split/diagnóstico."))
            elif ruta.is_file():
                archivos.append(ruta)
            else:
                incidencias.append((relativa.as_posix(), "archivo_inesperado", "No es un archivo regular."))
        directorios.sort()
    return sorted(archivos), incidencias


def abrirJPEG(contenido: bytes) -> Image.Image:
    """Decodifica el JPEG completo y devuelve una imagen de grises de 8 bits."""
    with Image.open(io.BytesIO(contenido), formats=["JPEG"]) as imagen:
        imagen.load()
        return imagen.convert("L")


def _convertir(campo: str, valor: str) -> str | int:
    if campo in ENTEROS:
        if not re.fullmatch(r"[0-9]{1,20}", valor):
            raise ValueError("Se espera un entero positivo.")
        return int(valor)
    vocabularios = {
        "split": SPLITS, "tumor_code": TUMORES, "tumor_label": DIAGNOSTICOS,
        "plane_code": PLANOS, "plane_label": PLANOS.values(), "sequence": ("T1",),
    }
    if ((campo in vocabularios and valor not in vocabularios[campo])
            or (campo == "sha256" and not PATRON_HASH.fullmatch(valor))):
        raise ValueError("Valor fuera del vocabulario BRISC.")
    return valor


def _validarFila(raw: dict) -> tuple[FilaManifest, dict[str, str]]:
    fila = dict.fromkeys(CAMPOS_MANIFEST)
    estados = dict.fromkeys(CAMPOS_MANIFEST, "valido")
    for campo in CAMPOS_MANIFEST:
        valor = raw.get(campo)
        if valor is None or not valor.strip():
            estados[campo] = "ausente"
            continue
        try:
            fila[campo] = _convertir(campo, valor)
            if campo in ENTEROS and fila[campo] <= 0:
                estados[campo] = "invalido"
        except ValueError:
            estados[campo] = "invalido"
            if campo == "split":
                fila[campo] = valor

    def comprobar(campo: str, esperado: str | int) -> None:
        if estados[campo] == "valido" and fila[campo] != esperado:
            estados[campo] = "invalido"

    if ruta := fila["relative_path"]:
        try:
            partes = partesRuta(ruta)
        except ValueError:
            partes = ()
        if estructuraImagen(partes):
            comprobar("filename", partes[2])
            comprobar("split", partes[0])
            comprobar("tumor_label", partes[1])
            try:
                nombre = interpretarNombre(partes[2])
            except ValueError:
                estados["relative_path"] = "invalido"
                if estados["filename"] == "valido":
                    estados["filename"] = "invalido"
            else:
                if nombre["split"] != partes[0] or nombre["tumor_label"] != partes[1]:
                    estados["relative_path"] = "invalido"
                for campo, valor in nombre.items():
                    comprobar(campo, valor)
        else:
            estados["relative_path"] = "invalido"
    elif fila["filename"]:
        try:
            interpretarNombre(fila["filename"])
        except ValueError:
            estados["filename"] = "invalido"
    return fila, estados


@dataclass
class ManifestBRISC:
    ruta: Path
    sha256: str
    filas: list[FilaManifest]
    estados: list[dict[str, str]]
    problemas: list[str]

    def train(self) -> list[FilaManifest]:
        """Valida las identidades de train antes de que se abra cualquier imagen."""
        seleccion = []
        for fila, estados in zip(self.filas, self.estados, strict=True):
            relativa = fila["relative_path"] or ""
            if fila["split"] != "train" and not relativa.startswith("train/"):
                continue
            invalidos = [campo for campo in CAMPOS_IDENTIDAD if estados[campo] != "valido"]
            if invalidos:
                raise ValueError(f"Identidad de train inválida en {relativa!r}: {', '.join(invalidos)}")
            seleccion.append({campo: fila[campo] if estados[campo] == "valido" else None for campo in CAMPOS_MANIFEST})
        if self.problemas:
            raise ValueError(f"Manifest incompatible: {self.problemas[0]}")
        if not seleccion:
            raise ValueError("El manifest no contiene imágenes de train.")
        return sorted(seleccion, key=lambda fila: fila["relative_path"])


def cargarManifest(ruta: Path, sha_esperado: str | None = None) -> ManifestBRISC:
    contenido = ruta.read_bytes()
    huella = hashlib.sha256(contenido).hexdigest()
    if sha_esperado is not None and huella != sha_esperado:
        raise ValueError("El manifest científico cambió durante esta ejecución.")
    problemas = []
    filas, estados = [], []
    try:
        lector = csv.DictReader(io.StringIO(contenido.decode("utf-8-sig"), newline=""), strict=True)
        if (len(lector.fieldnames or ()) != len(CAMPOS_MANIFEST)
                or set(lector.fieldnames or ()) != set(CAMPOS_MANIFEST)):
            problemas.append("Las columnas del CSV deben coincidir con el esquema BRISC de clasificación.")
        for numero, raw in enumerate(lector, start=2):
            fila, estado = _validarFila(raw)
            if None in raw or any(raw.get(campo) is None for campo in CAMPOS_MANIFEST):
                problemas.append(f"Fila {numero}: número de columnas inválido.")
            filas.append(fila)
            estados.append(estado)
    except (csv.Error, UnicodeDecodeError) as error:
        problemas.append(f"CSV inválido: {error}")

    rutas = Counter(fila["relative_path"] for fila in filas if fila["relative_path"])
    indices = Counter(
        (fila["split"], fila["index"]) for fila, estado in zip(filas, estados, strict=True)
        if estado["relative_path"] == estado["split"] == estado["index"] == "valido"
    )
    for fila, estado in zip(filas, estados, strict=True):
        if rutas[fila["relative_path"]] > 1:
            estado["relative_path"] = "invalido"
        if indices[fila["split"], fila["index"]] > 1:
            estado["index"] = "invalido"
    return ManifestBRISC(ruta, huella, filas, estados, problemas)


def comprobarAcompanantes(manifest: ManifestBRISC) -> list[tuple[str, str, str]]:
    """Comprueba archivos adjuntos al CSV cuando se suministran."""
    csv_path = manifest.ruta
    json_path = csv_path.with_suffix(".json")
    incidencias = []
    for ruta in (csv_path, json_path):
        firma = ruta.with_suffix(ruta.suffix + ".sha256")
        if not ruta.is_file():
            if firma.exists():
                incidencias.append((ruta.name, "manifest_adjunto_ausente", "Existe una firma sin su archivo."))
            continue
        if not firma.is_file():
            incidencias.append((firma.name, "firma_ausente", "No se puede verificar el archivo adjunto."))
            continue
        try:
            campos = firma.read_text(encoding="utf-8").split()
            huella = manifest.sha256 if ruta == csv_path else hashlib.sha256(ruta.read_bytes()).hexdigest()
            if campos not in ([huella], [huella, ruta.name]):
                incidencias.append((firma.name, "firma_incorrecta", "El SHA-256 o el nombre firmado no coincide."))
        except (OSError, ValueError) as error:
            incidencias.append((firma.name, "firma_incorrecta", str(error)))
    if json_path.is_file():
        try:
            filas = json.loads(json_path.read_text(encoding="utf-8"))
            if (not isinstance(filas, list) or len(filas) != len(manifest.filas)
                    or any(
                        not isinstance(a, dict) or a.keys() != b.keys()
                        or any(type(a[c]) is not type(b[c]) or a[c] != b[c] for c in b)
                        for a, b in zip(filas, manifest.filas)
                    )):
                incidencias.append((json_path.name, "manifest_json_distinto", "El JSON difiere del CSV canónico."))
        except (OSError, ValueError) as error:
            incidencias.append((json_path.name, "manifest_json_invalido", str(error)))
    return incidencias


def geometria(fila: FilaManifest) -> dict:
    """Deriva atributos técnicos sin incorporarlos al manifest."""
    ancho, alto, bytes_archivo = (fila.get(campo) for campo in ("width", "height", "file_size_bytes"))
    if ancho is None or alto is None:
        return dict.fromkeys(("resolucion", "proporcion", "orientacion", "pixeles", "aspect_ratio", "bytes_por_pixel"))
    divisor = gcd(ancho, alto)
    pixeles = ancho * alto
    return {
        "resolucion": f"{ancho}×{alto}", "proporcion": f"{ancho // divisor}:{alto // divisor}",
        "orientacion": "cuadrada" if ancho == alto else "horizontal" if ancho > alto else "vertical",
        "pixeles": pixeles, "aspect_ratio": ancho / alto,
        "bytes_por_pixel": bytes_archivo / pixeles if bytes_archivo is not None else None,
    }


def estrato(fila: FilaManifest) -> str:
    return f"{fila['tumor_label']}_{fila['plane_code']}"
