"""
Created on 30/11/2026
@author: Eric Medina

Lectura del NPZ canónico e interpretación común de sus metadatos.
"""

import os
import re
import tempfile
from collections.abc import Iterable
from datetime import date, datetime
from hashlib import sha256
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import MappingProxyType
from typing import get_args
from zipfile import BadZipFile
from zlib import error as ErrorDescompresion

import numpy as np
import pandas as pd
from pydantic import TypeAdapter

from models.modelos import DIAGNOSTICOS_AUSENTES, MARCADORES_AUSENCIA, Diagnostico1, MapeoClases, esNombreSubtipo


CAMPOS_NPZ = (
    "rutas_imagenes", "id_paciente", "diagnostico1", "diagnostico2", "edad",
    "sexo", "fecha_imagen", "centro", "dispositivo", "fototipo", "pelo_afro",
)
FOTOTIPOS = ("1", "2", "3", "4", "5", "6")
PATRON_FOTOTIPO = r"([1-6])(?:\.0+)?"
CATEGORIAS_PELO_AFRO = ("false", "true")
CARACTERISTICAS_INVARIANTES = frozenset({"sexo", "fototipo", "pelo_afro"})
_EQUIVALENCIAS_PELO_AFRO = {
    "false": "false", "0": "false", "no": "false",
    "true": "true", "1": "true", "yes": "true", "sí": "true", "si": "true",
}
EQUIVALENCIAS_DIAGNOSTICO1 = MappingProxyType({"no cicatricial": "no_cicatricial"})
SEXOS = frozenset({"M", "V", "M (trans)", "V (trans)"})
CATEGORIAS_FIJAS = (
    ("sexo", tuple(sorted(SEXOS))),
    ("fototipo", tuple(map(int, FOTOTIPOS))),
    ("pelo_afro", CATEGORIAS_PELO_AFRO),
    ("diagnostico1", get_args(Diagnostico1)),
)
CAMPOS_INTERPRETADOS = (
    "edad", "sexo", "centro", "dispositivo", "fototipo", "pelo_afro", "diagnostico1", "diagnostico2",
    "id_paciente", "fecha_imagen",
)
CLASES_EXPERIMENTALES = "clases_experimentales"
_ADAPTADOR_MAPEO_CLASES = TypeAdapter(MapeoClases)


def leerClasesExperimentales(metadata: dict) -> MapeoClases:
    """Lee el mapping original a experimental de un artefacto del DAG."""
    return _ADAPTADOR_MAPEO_CLASES.validate_python(metadata.get(CLASES_EXPERIMENTALES, {}))


def huellasPacientes(pacientes: Iterable[str]) -> set[str]:
    return {sha256(paciente.encode("utf-8")).hexdigest() for paciente in set(pacientes)}


def edadPorPaciente(datos: pd.DataFrame) -> pd.Series:
    """Elige la edad válida en la primera fecha válida y, en empate, la menor edad."""
    candidatas = datos.dropna(subset=["edad", "id_paciente"])
    primeras = candidatas.sort_values(["fecha_imagen", "edad"], na_position="last")
    return primeras.drop_duplicates("id_paciente").set_index("id_paciente")["edad"]


def ordenarSubtipos(valores: Iterable[str]) -> list[str]:
    """Ordena las etiquetas observadas y conserva el orden histórico de las dos clases del TFM."""
    return sorted(set(valores), reverse=True)


def ordenarClasesDiagnosticas(diagnostico: str, observadas: Iterable[str], mapeo: dict[str, str]) -> list[str]:
    if diagnostico == "diagnostico1":
        return list(dict.fromkeys(mapeo.get(categoria, categoria) for categoria in get_args(Diagnostico1)))
    return ordenarSubtipos(observadas)


def interpretarFecha(valor: str) -> date | None:
    """Interpreta fechas ISO completas y conserva el día local de las marcas horarias."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[T ][0-9].*)?", valor):
        return None
    try:
        return date.fromisoformat(valor) if len(valor) == 10 else datetime.fromisoformat(valor).date()
    except ValueError:
        return None


def normalizarPeloAfro(valor: str) -> str | None:
    """Devuelve la categoría canónica, cadena vacía si falta o None si es inválida."""
    texto = valor.strip().casefold()
    return "" if texto in MARCADORES_AUSENCIA else _EQUIVALENCIAS_PELO_AFRO.get(texto)


def normalizarCategoriaCaracteristica(campo: str, valor: str | int | float | bool) -> str | int | None:
    """Interpreta una categoría solicitada usando las convenciones del NPZ."""
    if campo == "fototipo":
        coincidencia = re.fullmatch(PATRON_FOTOTIPO, str(valor).strip())
        return int(coincidencia[1]) if coincidencia else None
    if campo == "pelo_afro":
        return (normalizarPeloAfro(str(valor)) or None) if not isinstance(valor, float) else None
    if not isinstance(valor, str) or valor.strip().casefold() in MARCADORES_AUSENCIA:
        return None
    if campo == "sexo" and valor not in SEXOS:
        return None
    return valor


def rutaRelativa(valor: str, raiz: Path, *, admitir_raiz: bool = False) -> str:
    """Normaliza los separadores y acepta rutas absolutas solo dentro de la raíz."""
    ruta = PurePosixPath(valor.replace("\\", "/"))
    nativa = Path(valor)
    if not valor or "\x00" in valor or ".." in ruta.parts:
        raise ValueError(f"Ruta de imagen o de auditoría insegura: {valor!r}")
    if nativa.is_absolute():
        if not nativa.is_relative_to(raiz):
            raise ValueError(f"Ruta fuera de la raíz del dataset: {valor!r}")
        ruta = PurePosixPath(nativa.relative_to(raiz).as_posix())
    if ruta.is_absolute() or PureWindowsPath(ruta.as_posix()).drive or any(":" in p for p in ruta.parts):
        raise ValueError(f"Ruta de imagen o de auditoría insegura: {valor!r}")
    if not ruta.parts and not admitir_raiz:
        raise ValueError(f"Se esperaba una ruta de imagen: {valor!r}")
    return ruta.as_posix()


def guardarNPZ(arrays: dict[str, np.ndarray], ruta: Path) -> None:
    """Escribe los arrays comprimidos mediante un reemplazo atómico."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    temporal = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{ruta.name}.", suffix=".tmp", dir=ruta.parent, delete=False,
        ) as fichero:
            temporal = Path(fichero.name)
            np.savez_compressed(fichero, **arrays)
            fichero.flush()
            os.fsync(fichero.fileno())
        os.replace(temporal, ruta)
    finally:
        if temporal is not None:
            temporal.unlink(missing_ok=True)


def convertirArrayATexto(array: np.ndarray) -> np.ndarray:
    return np.char.decode(array, "utf-8") if array.dtype.kind == "S" else array.astype(str)


def leerArraysNPZCanonico(ruta: Path, *, alias: str = "dataset_npz") -> dict[str, np.ndarray]:
    """Valida los campos canónicos y conserva los arrays originales, incluidos sus dtypes."""
    columnas = {}
    try:
        contenido = np.load(ruta, allow_pickle=False)
        if isinstance(contenido, np.ndarray):
            raise ValueError("Se esperaba un archivo NPZ")
        with contenido as npz:
            faltantes = sorted(set(CAMPOS_NPZ) - set(npz.files))
            extras = sorted(set(npz.files) - set(CAMPOS_NPZ))
            if faltantes or extras or len(npz.files) != len(CAMPOS_NPZ):
                raise ValueError(
                    f"Se requieren los {len(CAMPOS_NPZ)} campos canónicos sin duplicados. "
                    f"Campos ausentes: {faltantes}. Campos adicionales: {extras}"
                )
            longitud = None
            tipos = {"edad": "USiuf", "fototipo": "USiuf", "fecha_imagen": "USM"}
            for campo in CAMPOS_NPZ:
                try:
                    array = npz[campo]
                except (ValueError, ErrorDescompresion) as exc:
                    raise ValueError(f"No se puede cargar el array '{campo}': {exc}") from exc
                if array.ndim != 1:
                    raise ValueError(f"El array '{campo}' debe ser unidimensional")
                if longitud is not None and len(array) != longitud:
                    raise ValueError(f"Longitud de '{campo}': {len(array)} filas, se esperaban {longitud}")
                longitud = len(array)
                if array.dtype.kind not in tipos.get(campo, "US"):
                    raise ValueError(f"Tipo no admitido para '{campo}': {array.dtype}")
                if array.dtype.kind == "S":
                    try:
                        convertirArrayATexto(array)
                    except UnicodeDecodeError as exc:
                        raise ValueError(f"El array '{campo}' contiene texto que no es UTF-8") from exc
                columnas[campo] = array
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"No existe el archivo {alias}: {ruta}") from exc
    except (ValueError, BadZipFile, EOFError) as exc:
        raise ValueError(f"{alias} inválido ({ruta.name}): {exc}") from exc
    return columnas


def leerNPZCanonico(ruta: Path, *, alias: str = "dataset_npz") -> pd.DataFrame:
    """Lee las columnas como texto para interpretar los metadatos posteriormente."""
    return pd.DataFrame({
        campo: pd.Series(convertirArrayATexto(array), dtype="string")
        for campo, array in leerArraysNPZCanonico(ruta, alias=alias).items()
    })


def validarMetadatosConservados(
    originales: dict[str, np.ndarray], procesados: dict[str, np.ndarray],
) -> None:
    """Comprueba los metadatos fila a fila, incluidos NaN, NaT y la representación original."""
    for campo in CAMPOS_NPZ:
        if campo == "rutas_imagenes":
            continue
        original, procesado = originales[campo], procesados[campo]
        if original.dtype != procesado.dtype or original.tobytes() != procesado.tobytes():
            raise ValueError(f"El NPZ procesado ha modificado {campo} respecto al NPZ canónico")


def interpretarMetadatos(literales: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Distingue valores válidos, ausentes e inválidos sin cambiar el índice."""
    datos = literales.copy()
    calidad = pd.DataFrame(index=datos.index)
    categorias = dict(CATEGORIAS_FIJAS)
    for campo in CAMPOS_INTERPRETADOS:
        literal = datos[campo]
        recortado = literal.str.strip()
        marcas = MARCADORES_AUSENCIA
        if campo in ("diagnostico1", "diagnostico2"):
            marcas = marcas | DIAGNOSTICOS_AUSENTES
        ausentes = recortado.str.casefold().isin(marcas)
        valores = literal.mask(ausentes)
        if campo == "edad":
            edades = pd.to_numeric(recortado.mask(ausentes), errors="coerce").astype(float)
            valores = edades.where(edades.between(0, 120))
        elif campo == "fototipo":
            valores = recortado.str.extract(rf"\A{PATRON_FOTOTIPO}\Z", expand=False).astype("Int64")
        elif campo == "pelo_afro":
            ausentes = ausentes | literal.isna()
            valores = valores.map(normalizarPeloAfro, na_action="ignore")
        elif campo in categorias:
            if campo == "diagnostico1":
                valores = valores.replace(EQUIVALENCIAS_DIAGNOSTICO1)
            valores = valores.where(valores.isin(categorias[campo]))
        elif campo == "diagnostico2":
            ausentes = ausentes | literal.isna()
            valores = valores.where(valores.map(esNombreSubtipo))
        elif campo == "fecha_imagen":
            fechas = {valor: interpretarFecha(valor) for valor in recortado[~ausentes].unique()}
            valores = recortado.map(fechas)
        elif campo == "id_paciente":
            valores = valores.where(recortado.eq(literal) & ~literal.str.contains(r"[/\\\x00\r\n]"))
        datos[campo] = valores
        calidad[campo] = np.select([ausentes, valores.isna()], ["ausente", "invalido"], default="valido")
    return datos, calidad


def cargarDataset(ruta: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carga los metadatos interpretados junto a su estado por campo y fila."""
    return interpretarMetadatos(leerNPZCanonico(ruta))


def unificarNPZ(rutas_npz: list[Path]) -> dict[str, np.ndarray]:
    """Concatena varios NPZ canónicos conservando el orden de sus filas."""
    if not rutas_npz:
        raise ValueError("Se requiere al menos un archivo NPZ")

    datasets = [leerArraysNPZCanonico(ruta) for ruta in rutas_npz]

    return {
        campo: np.concatenate([dataset[campo] for dataset in datasets])
        for campo in CAMPOS_NPZ
    }
