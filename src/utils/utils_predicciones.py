"""
Created on 10/12/2026
@author: Eric Medina

Lectura y alineación de predicciones diagnósticas OOF por imagen.
"""

from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from typing import get_args
from zipfile import BadZipFile
from zlib import error as ErrorDescompresion

import numpy as np

from models.mod_artefactos import Artefacto
from models.modelos import CampoDiagnostico
from src.utils.importacion_artefactos import sha256Recurso
from src.utils.utils_dataset import (
    CLASES_EXPERIMENTALES, EQUIVALENCIAS_DIAGNOSTICO1, convertirArrayATexto,
    leerClasesExperimentales, rutaRelativa,
)

CAMPOS_IMAGEN_OOF = (
    "id_unidad", "id_paciente", "rutas_imagenes", "rutas_imagenes_originales", "fold_validacion",
    "etiquetas_originales", "etiquetas_reales", "indices_etiquetas_reales",
)


def validarProbabilidades(probabilidades: np.ndarray) -> None:
    """Valida una matriz de probabilidades por imagen y clase sin modificarla."""
    if probabilidades.ndim != 2 or not all(probabilidades.shape) or probabilidades.dtype.kind not in "fiu":
        raise ValueError("Se requiere una matriz numérica no vacía de probabilidades (imágenes, clases)")
    if (
        not np.isfinite(probabilidades).all() or np.any(probabilidades < 0) or np.any(probabilidades > 1)
        or not np.allclose(probabilidades.sum(axis=1, dtype=np.float64), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("Probabilidades inválidas: deben ser finitas, pertenecer a [0, 1] y sumar 1 por fila")


@dataclass(frozen=True)
class PrediccionesOOF:
    arrays: dict[str, np.ndarray]
    probabilidades: np.ndarray
    nombre_modelo: str
    vocabulario: tuple[str, ...]
    diagnostico: str
    mapping: dict
    metadata: dict
    fuente: dict
    filas_folds: dict[int, np.ndarray]
    origen_folds: dict[int, dict]
    rutas_originales: tuple[str, ...]
    rutas_procesadas: tuple[str, ...]


def _rutaImagen(valor: str, raiz: str | None) -> str:
    """Normaliza rutas publicadas tanto en POSIX como en Windows, sin acceder a ellas."""
    ruta = PureWindowsPath(valor) if PureWindowsPath(valor).drive else PurePosixPath(valor.replace("\\", "/"))
    if "\x00" in valor or ".." in ruta.parts or (ruta.drive and not ruta.is_absolute()):
        raise ValueError(f"Ruta de imagen inválida: {valor!r}")
    if ruta.is_absolute():
        if raiz:
            base = type(ruta)(raiz)
            if not base.is_absolute() or not ruta.is_relative_to(base):
                raise ValueError(f"Ruta de imagen fuera de la raíz publicada: {valor!r}")
            ruta = ruta.relative_to(base)
        else:
            return ruta.as_posix()
    return rutaRelativa(ruta.as_posix(), Path("."))


def _texto(array: np.ndarray, campo: str, *, vacio: bool = False) -> np.ndarray:
    if array.dtype.kind not in "US":
        raise ValueError(f"{campo} debe contener texto")
    texto = convertirArrayATexto(array)
    if not vacio and (np.char.strip(texto) == "").any():
        raise ValueError(f"{campo} contiene valores vacíos")
    return texto


def _leerArrays(ruta: Path) -> dict[str, np.ndarray]:
    campos = (*CAMPOS_IMAGEN_OOF, "id_modelo", "nombres_modelos", "vocabulario", "rutas_imagenes_modelos",
              "probabilidades_originales", "probabilidades_finales", "predicciones", "logits_disponibles", "logits")
    try:
        archivo = np.load(ruta, allow_pickle=False)
        if not isinstance(archivo, np.lib.npyio.NpzFile):
            raise ValueError("El archivo de predicciones debe ser un NPZ")
        with archivo:
            if len(archivo.files) != len(set(archivo.files)):
                raise ValueError("El NPZ contiene campos duplicados")
            if faltantes := set(campos) - set(archivo.files):
                raise ValueError(f"Faltan campos de predicciones OOF: {sorted(faltantes)}")
            return {campo: archivo[campo] for campo in campos}
    except (BadZipFile, ErrorDescompresion, EOFError) as exc:
        raise ValueError(f"NPZ de predicciones ilegible: {exc}") from exc


def _validarMatrices(datos: dict[str, np.ndarray], n: int, clases: int) -> None:
    for campo in ("logits", "probabilidades_originales", "probabilidades_finales"):
        if datos[campo].shape != (1, n, clases):
            raise ValueError(f"Dimensiones incorrectas en {campo}, se esperaba (1, {n}, {clases})")
    for campo in ("probabilidades_originales", "probabilidades_finales"):
        validarProbabilidades(datos[campo][0])
    for campo, forma in (("predicciones", (1, n)), ("indices_etiquetas_reales", (n,))):
        indices = datos[campo]
        if indices.shape != forma or indices.dtype.kind not in "iu" or (indices < 0).any() or (indices >= clases).any():
            raise ValueError(f"Dimensiones o índices incompatibles en {campo}")
    indicador, logits = datos["logits_disponibles"], datos["logits"]
    if indicador.shape != (1,) or indicador.dtype.kind != "b" or logits.dtype.kind not in "fiu":
        raise ValueError("Formato incompatible de logits o de su indicador de disponibilidad")
    if not (np.isfinite(logits).all() if indicador[0] else np.isnan(logits).all()):
        raise ValueError("Los logits contradicen el indicador de disponibilidad")
    if datos["rutas_imagenes_modelos"].shape != (1, n):
        raise ValueError("Dimensiones incompatibles en rutas_imagenes_modelos")
    _texto(datos["rutas_imagenes_modelos"], "rutas_imagenes_modelos")


def _leerOrigenes(metadata: dict, folds: dict[int, np.ndarray]) -> dict[int, dict]:
    fuentes = metadata.get("origen_folds", [])
    if not isinstance(fuentes, list):
        raise ValueError("origen_folds debe ser una lista")
    origenes = {}
    for fuente in fuentes:
        if not isinstance(fuente, dict) or type(fuente.get("fold")) is not int:
            raise ValueError("Procedencia inválida en origen_folds")
        fold = fuente["fold"]
        if fold not in folds or fold in origenes:
            raise ValueError(f"Procedencia inesperada o duplicada para el fold {fold}")
        origen, npz = fuente.get("origen"), fuente.get("npz")
        for datos, campo in ((origen, "sha256_npz_origen"), (npz, "sha256")):
            if datos is not None and (
                not isinstance(datos, dict) or (
                    campo in datos and not re.fullmatch(r"[a-fA-F0-9]{64}", str(datos[campo]))
                )
            ):
                raise ValueError(f"Fold {fold}: procedencia inválida para {campo}")
        for raiz in (fuente.get("raiz_imagenes"), (origen or {}).get("raiz_imagenes_origen")):
            if raiz is not None and (not isinstance(raiz, str) or not raiz):
                raise ValueError(f"Fold {fold}: raíz de imágenes inválida")
        origenes[fold] = fuente
    return origenes


def _identidadesImagenes(
    arrays: dict[str, np.ndarray], folds: dict[int, np.ndarray], origenes: dict[int, dict],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    originales = [""] * len(arrays["id_unidad"])
    procesadas = originales.copy()
    identidades_procesadas = set()
    for fold, filas in folds.items():
        procedencia = origenes.get(fold, {})
        raiz = procedencia.get("raiz_imagenes")
        raiz_original = (procedencia.get("origen") or {}).get("raiz_imagenes_origen")
        try:
            for i in filas:
                procesadas[i] = _rutaImagen(arrays["rutas_imagenes"][i], raiz)
                identidad = (raiz, procesadas[i]) if raiz else (fold, procesadas[i])
                if identidad in identidades_procesadas:
                    raise ValueError(f"Ruta preprocesada duplicada: {procesadas[i]}")
                identidades_procesadas.add(identidad)
                if original := arrays["rutas_imagenes_originales"][i]:
                    originales[i] = _rutaImagen(original, raiz_original)
        except ValueError as exc:
            raise ValueError(f"Fold {fold}: {exc}") from exc
    conocidas = [ruta for ruta in originales if ruta]
    if len(conocidas) != len(set(conocidas)):
        raise ValueError("El OOF contiene rutas originales duplicadas")
    return tuple(originales), tuple(procesadas)


def leerPrediccionesOOF(artefacto: Artefacto) -> PrediccionesOOF:
    """Lee un único predictor OOF completo en el formato de predicciones v1."""
    metadata = artefacto.metadata
    if artefacto.tipo != "npz":
        raise ValueError(f"Se esperaba un artefacto OOF npz, se recibió {artefacto.tipo}")
    if metadata.get("oof_completa") is not True:
        raise ValueError("OOF incompleto o sin declaración de completitud")
    diagnostico = metadata.get("diagnostico")
    if (
        diagnostico not in get_args(CampoDiagnostico) or metadata.get("unidad_prediccion") != "imagen"
        or CLASES_EXPERIMENTALES not in metadata or metadata.get("version_formato", 1) != 1
    ):
        raise ValueError("Metadatos OOF incompatibles: se requieren diagnóstico, unidad imagen, mapping y formato v1")
    mapping = leerClasesExperimentales(metadata)
    if not artefacto.ruta.is_file():
        raise FileNotFoundError(f"No existe el NPZ OOF: {artefacto.ruta}")
    sha256 = sha256Recurso(artefacto.ruta)
    if metadata.get("sha256") not in (None, sha256):
        raise ValueError("El SHA-256 no coincide con el artefacto OOF publicado")
    fuente = {"ruta": str(artefacto.ruta), "tipo": "npz", "sha256": sha256}
    if "framework_importacion" in metadata:
        fuente["importacion"] = metadata["framework_importacion"]

    datos = _leerArrays(artefacto.ruta)
    nombres = _texto(datos["nombres_modelos"], "nombres_modelos")
    if nombres.shape != (1,):
        raise ValueError("El NPZ OOF debe corresponder a un único predictor")
    vocabulario = _texto(datos["vocabulario"], "vocabulario")
    if vocabulario.ndim != 1 or len(vocabulario) < 2 or len(set(vocabulario)) != len(vocabulario):
        raise ValueError("Vocabulario OOF inválido o con clases duplicadas")
    if metadata.get("vocabulario") != vocabulario.tolist():
        raise ValueError("El vocabulario del NPZ y de sus metadatos no coincide")

    unidades = datos["id_unidad"]
    if (
        unidades.ndim != 1 or not unidades.size or unidades.dtype.kind not in "iu"
        or (unidades < 0).any() or len(np.unique(unidades)) != len(unidades)
    ):
        raise ValueError("id_unidad debe ser un vector no vacío de índices enteros, no negativos y únicos")
    n = len(unidades)
    for campo in (*CAMPOS_IMAGEN_OOF, "id_modelo"):
        if datos[campo].shape != (n,):
            raise ValueError(f"Dimensiones incompatibles en {campo}, se esperaban {n} filas")
        if campo not in {"id_unidad", "fold_validacion", "indices_etiquetas_reales"}:
            datos[campo] = _texto(datos[campo], campo, vacio=campo == "rutas_imagenes_originales")
    _validarMatrices(datos, n, len(vocabulario))
    if not np.array_equal(vocabulario[datos["indices_etiquetas_reales"]], datos["etiquetas_reales"]):
        raise ValueError("Los índices y las etiquetas experimentales no corresponden al vocabulario")
    mapeo_diagnostico = mapping.get(diagnostico, {})
    equivalencias = EQUIVALENCIAS_DIAGNOSTICO1 if diagnostico == "diagnostico1" else {}
    etiquetas = (equivalencias.get(e, e) for e in datos["etiquetas_originales"])
    if not np.array_equal([mapeo_diagnostico.get(e, e) for e in etiquetas], datos["etiquetas_reales"]):
        raise ValueError("Las etiquetas experimentales contradicen el mapping OOF")

    numeros = datos["fold_validacion"]
    if numeros.dtype.kind not in "iu" or (numeros < 1).any():
        raise ValueError("fold_validacion debe contener números de fold enteros positivos")
    folds = {int(fold): np.flatnonzero(numeros == fold) for fold in np.unique(numeros)}
    if len(folds) < 2:
        raise ValueError("Un OOF de validación cruzada debe contener al menos dos folds")
    if "folds" in metadata:
        declarados = metadata["folds"]
        if (
            not isinstance(declarados, list) or not all(type(f) is int for f in declarados)
            or sorted(declarados) != list(folds)
        ):
            raise ValueError("Los folds del NPZ y de sus metadatos no coinciden")
    pacientes = set()
    for fold, indices in folds.items():
        observados = set(datos["id_paciente"][indices])
        if pacientes & observados:
            raise ValueError(f"Fold {fold}: hay pacientes compartidos entre folds de validación")
        pacientes.update(observados)

    origenes = _leerOrigenes(metadata, folds)
    originales, procesadas = _identidadesImagenes(datos, folds, origenes)
    return PrediccionesOOF(
        {campo: datos[campo] for campo in CAMPOS_IMAGEN_OOF}, datos["probabilidades_originales"][0],
        nombres.item(), tuple(vocabulario.tolist()), diagnostico, mapping, metadata, fuente,
        folds, origenes, originales, procesadas,
    )


def _hashOrigen(fuente: dict) -> str | None:
    huella = (fuente.get("origen") or {}).get("sha256_npz_origen")
    return huella.lower() if huella else None


def _raizOrigen(fuente: dict) -> str | None:
    raiz = (fuente.get("origen") or {}).get("raiz_imagenes_origen")
    return _rutaImagen(raiz, None) if raiz else None


def _mismoNPZProcesado(a: dict, b: dict) -> bool:
    npz_a, npz_b = a.get("npz") or {}, b.get("npz") or {}
    raiz_a, raiz_b = a.get("raiz_imagenes"), b.get("raiz_imagenes")
    if not npz_a.get("sha256") or npz_a["sha256"] != npz_b.get("sha256"):
        return False
    if raiz_a and raiz_b:
        return _rutaImagen(raiz_a, None) == _rutaImagen(raiz_b, None)
    return bool(identidadesSalida(npz_a) & identidadesSalida(npz_b))


def identidadesSalida(fuente: dict, importacion_anterior: object = None) -> set[tuple]:
    """Identifica una salida por ruta o procedencia de importación, sin usar sus valores predictivos."""
    identidades = set()
    if isinstance(ruta := fuente.get("ruta"), str) and ruta:
        identidades.add(("ruta", _rutaImagen(ruta, None)))
    for origen in (fuente.get("importacion"), importacion_anterior):
        if not isinstance(origen, dict):
            continue
        raiz, experimento, clave = (origen.get(c) for c in ("ruta_run_origen", "id_experimento_origen", "clave_origen"))
        if isinstance(raiz, str) and raiz and type(experimento) is int and isinstance(clave, str) and clave:
            identidades.add(("importacion", _rutaImagen(raiz, None), experimento, clave))
    return identidades


def alinearPrediccionesOOF(referencia: PrediccionesOOF, candidato: PrediccionesOOF) -> np.ndarray:
    """Devuelve, para cada fila de referencia, el índice inequívoco en el candidato."""
    if referencia.diagnostico != candidato.diagnostico:
        raise ValueError("Diagnóstico incompatible")
    if set(referencia.vocabulario) != set(candidato.vocabulario):
        raise ValueError("Clases de salida incompatibles")
    mapping_a, mapping_b = (
        {k: v for k, v in oof.mapping.get(oof.diagnostico, {}).items() if k != v}
        for oof in (referencia, candidato)
    )
    if mapping_a != mapping_b:
        raise ValueError("Mapping de clases experimentales incompatible")
    if referencia.filas_folds.keys() != candidato.filas_folds.keys():
        raise ValueError("Folds de validación incompatibles")

    orden = np.empty(len(referencia.probabilidades), dtype=np.intp)
    for fold, filas in referencia.filas_folds.items():
        otras = candidato.filas_folds[fold]
        if len(filas) != len(otras):
            raise ValueError(f"Fold {fold}: distinto número de imágenes")
        fuente_a, fuente_b = (oof.origen_folds.get(fold, {}) for oof in (referencia, candidato))
        hash_a, hash_b = _hashOrigen(fuente_a), _hashOrigen(fuente_b)
        if hash_a and hash_b and hash_a != hash_b:
            raise ValueError(f"Fold {fold}: SHA-256 incompatibles para el NPZ original")
        raiz_a, raiz_b = _raizOrigen(fuente_a), _raizOrigen(fuente_b)
        if raiz_a and raiz_b and raiz_a != raiz_b and not (hash_a and hash_b):
            raise ValueError(f"Fold {fold}: raíces originales distintas sin un SHA-256 común")
        origen_a = [referencia.rutas_originales[i] for i in filas]
        origen_b = [candidato.rutas_originales[i] for i in otras]
        if all(origen_a) and all(origen_b):
            rutas_a, rutas_b = origen_a, origen_b
        elif _mismoNPZProcesado(fuente_a, fuente_b):
            rutas_a = [referencia.rutas_procesadas[i] for i in filas]
            rutas_b = [candidato.rutas_procesadas[i] for i in otras]
        else:
            raise ValueError(f"Fold {fold}: faltan rutas originales y una referencia común al NPZ preprocesado")
        por_ruta = dict(zip(rutas_b, otras, strict=True))
        if len(set(rutas_a)) != len(filas) or set(rutas_a) != por_ruta.keys() or len(por_ruta) != len(otras):
            raise ValueError(f"Fold {fold}: las imágenes difieren o su identidad es ambigua")
        orden[filas] = [por_ruta[ruta] for ruta in rutas_a]
        for i, j in zip(filas, orden[filas], strict=True):
            original_a, original_b = referencia.rutas_originales[i], candidato.rutas_originales[j]
            if original_a and original_b and original_a != original_b:
                raise ValueError(f"Fold {fold}: rutas originales incompatibles")
        for campo in ("id_paciente", "etiquetas_originales", "etiquetas_reales"):
            if not np.array_equal(referencia.arrays[campo][filas], candidato.arrays[campo][orden[filas]]):
                raise ValueError(f"Fold {fold}: valores incompatibles en {campo} para las mismas imágenes")
    return orden


def alinearProbabilidades(
    datos: PrediccionesOOF, filas: np.ndarray, vocabulario: tuple[str, ...],
) -> np.ndarray:
    """Reordena las filas y columnas. Las etiquetas se toman de la referencia ya validada."""
    columnas = [datos.vocabulario.index(clase) for clase in vocabulario]
    return datos.probabilidades[np.ix_(filas, columnas)]


def validarEvidenciasCohorte(alineados: dict[str, tuple[PrediccionesOOF, np.ndarray]]) -> None:
    """Comprueba la evidencia entre candidatos cuando la referencia tiene datos parciales de origen."""
    huellas, origenes, rutas = {}, {}, {}
    for id_, (datos, filas) in alineados.items():
        for fold, fuente in datos.origen_folds.items():
            huella = _hashOrigen(fuente)
            if huella and huellas.setdefault(fold, huella) != huella:
                raise ValueError(f"{id_}, fold {fold}: SHA-256 incompatibles para el NPZ original")
            if raiz := _raizOrigen(fuente):
                origenes.setdefault(fold, {}).setdefault(raiz, set()).add(huella)
        for i, fila in enumerate(filas):
            if (ruta := datos.rutas_originales[fila]) and rutas.setdefault(i, ruta) != ruta:
                raise ValueError(f"{id_}: evidencia contradictoria de la identidad de la imagen en la fila {i}")
    if len(rutas) != len(set(rutas.values())):
        raise ValueError("La procedencia alineada identifica la misma imagen original en varias filas")
    for fold, raices in origenes.items():
        if len(raices) > 1 and not (set.intersection(*raices.values()) - {None}):
            raise ValueError(f"Fold {fold}: raíces originales distintas sin un SHA-256 común")
