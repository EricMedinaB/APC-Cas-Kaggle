"""
Created on 27/11/2026
@author: Eric Medina

Construye particiones reproducibles a partir de un inventario de imágenes.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import re
import stat
import time
from collections import Counter, defaultdict
from datetime import date, datetime
from itertools import combinations
from math import ceil, floor
from pathlib import Path, PurePosixPath
from typing import get_args

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from models.mod_artefactos import Artefacto, ErrorArtefacto, EspecificacionArtefacto
from models.mod_experimentos import (
    CODIGOS_AUDITORIA_CALIDAD,
    ENTRADAS_GENERAR_PARTICIONES,
    ParametrosGenerarParticiones,
    validarEntradasGenerarParticiones,
)
from models.mod_pipeline import ParametrosPipeline
from models.mod_resultados import ResultadosGenerarParticiones
from models.modelos import Diagnostico1, MapeoClases, esNombreSubtipo
from src.experimentos.analisis_BD.auditoria_calidad import (
    COLUMNAS_INCIDENCIAS,
    COLUMNAS_INVENTARIO,
    FORMATOS_POR_EXTENSION,
)
from src.experimentos.analisis_BD.estadisticas_bd import _filasDistribucion, _porCategoria, _resumenNumerico
from src.experimentos.contexto_experimento import ContextoExperimento
from src.experimentos.experimento_base import ExperimentoBase
from src.utils.archivos import guardarCSV, guardarTexto
from src.utils.importacion_artefactos import sha256Recurso
from src.utils.utils_dataset import (
    CAMPOS_NPZ, CLASES_EXPERIMENTALES, MARCADORES_AUSENCIA,
    DIAGNOSTICOS_AUSENTES as _DIAGNOSTICOS_AUSENTES,
    EQUIVALENCIAS_DIAGNOSTICO1 as _EQUIVALENCIAS_DIAGNOSTICO1,
    SEXOS as _SEXOS,
    convertirArrayATexto,
    edadPorPaciente,
    guardarNPZ as _guardarNPZ,
    interpretarFecha,
    leerArraysNPZCanonico,
    leerClasesExperimentales,
    normalizarPeloAfro,
    rutaRelativa as _rutaRelativa,
)


_DIAGNOSTICOS_PRINCIPALES = frozenset(get_args(Diagnostico1))
_SEVERIDADES = ("", "informativa", "advertencia", "critica")
_EXCLUSIONES_OBLIGATORIAS = frozenset({
    "archivo_vacio", "imagen_corrupta", "archivo_inaccesible", "enlace_simbolico",
    "diagnostico_1_desconocido", "diagnostico_2_desconocido", "id_paciente_invalido",
    "duplicado_entre_pacientes", "archivo_fuera_estructura", "carpeta_inesperada",
})
_CODIGOS_DUPLICADOS = frozenset({
    "duplicado_entre_pacientes", "duplicado_diagnosticos_diferentes", "duplicado_mismo_paciente",
})
_COLUMNAS_EXCLUSION = (
    "ruta_imagen", "id_paciente", "diagnostico1", "diagnostico2", "motivos_exclusion",
    "severidad_maxima", "origen_decision", "imagen_conservada",
)
_COLUMNAS_ASIGNACION = ("ruta_imagen", "id_paciente", "particion", "advertencias")
_CAMPOS_PACIENTE = ("id_paciente", "sexo", "fecha_nacimiento", "centro", "fototipo", "pelo_afro")
_CAMPOS_IMAGEN = ("imagen", "id_paciente", "fecha_imagen", "dispositivo")
_CAMPOS_IDENTIFICACION = ("id_paciente", "diagnostico1", "diagnostico2")
_CAMPOS_INVARIANTES_PACIENTE = ("sexo", "fototipo", "pelo_afro")
_CAMPOS_RESUMEN_METADATOS = ("centro", "dispositivo", *_CAMPOS_INVARIANTES_PACIENTE, "edad")
_ADVERTENCIAS_AUDITORIA = "advertencias_auditoria"
_LOGGER = logging.getLogger(__name__)


def _registrarExclusion(
    fila: dict, razones: set[str], origen: str, severidad: str = "", conservada: str = "",
) -> dict:
    return {
        "ruta_imagen": fila["rutas_imagenes"], "id_paciente": fila["id_paciente"],
        "diagnostico1": fila["diagnostico1"], "diagnostico2": fila["diagnostico2"],
        "motivos_exclusion": json.dumps(sorted(razones), ensure_ascii=False),
        "severidad_maxima": severidad, "origen_decision": origen, "imagen_conservada": conservada,
    }


def _texto(valor: str) -> str:
    limpio = valor.strip()
    return "" if limpio.casefold() in MARCADORES_AUSENCIA else limpio


def _leerCSV(ruta: Path, campos: tuple[str, ...] | list[str]) -> list[dict[str, str]]:
    """Preserva identificadores textuales y rechaza cabeceras o filas ambiguas."""
    try:
        with ruta.open(encoding="utf-8-sig", newline="") as fichero:
            lector = csv.reader(fichero, strict=True)
            cabecera = next(lector, [])
            faltantes = set(campos) - set(cabecera)
            if faltantes or len(cabecera) != len(set(cabecera)):
                raise ValueError(f"Esquema CSV inválido en {ruta.name}. Columnas faltantes: {sorted(faltantes)}")
            filas = []
            for valores in lector:
                if not valores:
                    continue
                if len(valores) != len(cabecera):
                    raise ValueError(f"Número de columnas incorrecto en {ruta.name}, línea {lector.line_num}")
                filas.append(dict(zip(cabecera, valores)))
            return filas
    except (csv.Error, UnicodeError) as exc:
        raise ValueError(f"CSV mal formado o sin codificación UTF-8: {ruta.name}") from exc


def _normalizarMetadato(campo: str, valor: str, referencia: str) -> str:
    if campo == "pelo_afro":
        categoria = normalizarPeloAfro(valor)
        if categoria is None:
            raise ValueError(f"Valor booleano no admitido en pelo_afro, {referencia}")
        return categoria
    limpio = _texto(valor)
    if not limpio:
        return ""
    if campo == "id_paciente" and (limpio != valor or any(c in valor for c in "/\\\x00\r\n")):
        raise ValueError(f"Identificador de paciente inválido en {referencia}")
    if campo == "sexo" and limpio not in _SEXOS:
        raise ValueError(f"Categoría de sexo no admitida en {referencia}")
    if campo == "fototipo":
        coincidencia = re.fullmatch(r"([1-6])(?:\.0+)?", limpio)
        if not coincidencia:
            raise ValueError(f"Fototipo fuera de las categorías 1 a 6 en {referencia}")
        return coincidencia[1]
    if campo in ("fecha_imagen", "fecha_nacimiento"):
        try:
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", limpio):
                return date.fromisoformat(limpio).isoformat()
            if campo == "fecha_imagen" and re.fullmatch(r"\d{4}-\d{2}-\d{2}[T ][0-9].*", limpio):
                return datetime.fromisoformat(limpio).isoformat()
        except ValueError:
            pass
        raise ValueError(f"Fecha ISO inválida en {campo}, {referencia}")
    if campo in ("diagnostico1", "diagnostico2"):
        if limpio.casefold() in _DIAGNOSTICOS_AUSENTES:
            return ""
        if campo == "diagnostico1":
            return _EQUIVALENCIAS_DIAGNOSTICO1.get(valor, valor)
        if not esNombreSubtipo(valor):
            raise ValueError(f"Subtipo diagnóstico inválido en {referencia}")
        return valor
    return limpio


def _anadirMetadato(fila: dict, campo: str, nuevo: str, fuente: str) -> None:
    actual = fila.get(campo, "")
    if not nuevo or actual == nuevo:
        return
    # Si coinciden el día y una fuente carece de hora, se conserva la más precisa.
    if actual and campo == "fecha_imagen" and actual[:10] == nuevo[:10] and min(len(actual), len(nuevo)) == 10:
        fila[campo] = max((actual, nuevo), key=len)
    elif actual:
        raise ValueError(f"Conflicto en {campo} para {fila['rutas_imagenes']} al incorporar {fuente}")
    else:
        fila[campo] = nuevo


class ExperimentoGenerarParticiones(ExperimentoBase):
    """Selecciona y asigna imágenes sin inspeccionar sus píxeles ni calcular sus hashes."""

    def __init__(self, parametros: ParametrosGenerarParticiones) -> None:
        if not isinstance(parametros, ParametrosGenerarParticiones):
            raise TypeError("Se requieren ParametrosGenerarParticiones")
        super().__init__(parametros)
        self.parametros: ParametrosGenerarParticiones = parametros

    def obtenerSalidasPrevistas(self) -> dict[str, EspecificacionArtefacto]:
        salidas = {p.nombre: EspecificacionArtefacto(tipo="npz") for p in self.parametros.particiones}
        if self.parametros.generar_dataset_completo:
            salidas["dataset_completo"] = EspecificacionArtefacto(tipo="npz")
        salidas["imagenes_excluidas"] = EspecificacionArtefacto(tipo="csv")
        salidas["asignaciones_particiones"] = EspecificacionArtefacto(tipo="csv")
        salidas["resumen_particiones"] = EspecificacionArtefacto(tipo="json")
        return salidas

    def _resolverEntradas(self, contexto: ContextoExperimento) -> tuple[Path, Path, dict[str, dict]]:
        parametros = self.parametros
        validarEntradasGenerarParticiones(parametros, set(contexto.entradas))
        raiz_contexto = Path(contexto.ruta_dataset).resolve()
        archivos = {
            alias: {"ruta": str(artefacto.ruta), "referencia": alias}
            for alias, artefacto in contexto.entradas.items()
        }
        for alias, artefacto in contexto.entradas.items():
            if artefacto.tipo != ENTRADAS_GENERAR_PARTICIONES[alias]:
                raise ValueError(f"Tipo incorrecto para {alias}, se esperaba {ENTRADAS_GENERAR_PARTICIONES[alias]}")
        for alias, ruta in (
            ("dataset_npz", parametros.ruta_origen if parametros.origen == "npz" else None),
            ("csv_pacientes", parametros.ruta_csv_pacientes),
            ("csv_imagenes", parametros.ruta_csv_imagenes),
        ):
            if ruta is not None:
                archivos[alias] = {"ruta": str(ruta)}

        raiz = raiz_contexto
        if parametros.origen == "carpeta":
            raiz = parametros.ruta_origen or raiz_contexto
            origen = raiz
        else:
            if "dataset_npz" not in archivos:
                raise ValueError("El origen NPZ requiere ruta_origen o un artefacto dataset_npz")
            origen = Path(archivos["dataset_npz"]["ruta"])
            artefacto_npz = contexto.entradas.get("dataset_npz")
            raiz_publicada = artefacto_npz.metadata.get("raiz_imagenes") if artefacto_npz else None
            if raiz_publicada is not None:
                if not isinstance(raiz_publicada, str) or not Path(raiz_publicada).is_absolute():
                    raise ValueError("El artefacto dataset_npz tiene metadatos de raíz inválidos")
                raiz = Path(raiz_publicada).resolve()
        if not raiz.is_dir():
            raise NotADirectoryError(f"La raíz del dataset no existe o no es un directorio: {raiz}")
        if "inventario_auditado" in archivos and raiz != raiz_contexto:
            raise ValueError("La raíz de las imágenes debe coincidir con el dataset de la auditoría")

        for alias, info in archivos.items():
            ruta = Path(info["ruta"])
            if not ruta.is_file():
                raise FileNotFoundError(f"No existe el archivo de entrada {alias}: {ruta}")
            info["sha256"] = sha256Recurso(ruta)
            artefacto = contexto.entradas.get(alias)
            if artefacto and artefacto.metadata.get("sha256") not in (None, info["sha256"]):
                raise ValueError(f"El SHA-256 de {alias} no coincide con el artefacto publicado")
        return origen, raiz, archivos

    def _cargarNPZ(self, ruta: Path, raiz: Path) -> dict[str, dict]:
        columnas = [convertirArrayATexto(array) for array in leerArraysNPZCanonico(ruta).values()]
        inventario = {}
        for valores in zip(*columnas):
            fila = dict(zip(CAMPOS_NPZ, valores))
            relativa = _rutaRelativa(fila["rutas_imagenes"], raiz)
            if relativa in inventario:
                raise ValueError(f"Ruta de imagen duplicada en el NPZ: {relativa}")
            fila["rutas_imagenes"] = relativa
            inventario[relativa] = fila
        return inventario

    def _cargarCarpeta(self, raiz: Path) -> dict[str, dict]:
        def errorRecorrido(error: OSError) -> None:
            raise error

        inventario = {}
        for directorio, subdirectorios, archivos in os.walk(raiz, onerror=errorRecorrido):
            for nombre in subdirectorios:
                ruta = Path(directorio) / nombre
                if ruta.is_symlink() or (os.name == "nt" and ruta.resolve() != ruta):
                    raise ValueError(f"Directorio enlazado dentro del dataset: {ruta.relative_to(raiz)}")
            for nombre in archivos:
                ruta = Path(directorio) / nombre
                if ruta.suffix.lower() in FORMATOS_POR_EXTENSION:
                    relativa = ruta.relative_to(raiz).as_posix()
                    if _rutaRelativa(relativa, raiz) != relativa:
                        raise ValueError(f"Ruta de archivo incompatible con la representación POSIX: {relativa}")
                    inventario[relativa] = dict.fromkeys(CAMPOS_NPZ, "")
                    inventario[relativa].update(rutas_imagenes=relativa, edad=np.nan)
        return inventario

    def _metadatosPorImagen(
        self, ruta: Path, inventario: dict[str, dict], raiz: Path,
    ) -> dict[str, dict[str, str]]:
        nombres = defaultdict(list)
        for relativa in inventario:
            nombres[PurePosixPath(relativa).name].append(relativa)

        registros = {}
        for fila in _leerCSV(ruta, _CAMPOS_IMAGEN):
            imagen = fila["imagen"]
            relativa = _rutaRelativa(imagen, raiz)
            if "/" not in imagen.replace("\\", "/"):
                coincidencias = nombres[relativa]
                if len(coincidencias) != 1:
                    problema = "ambigua" if coincidencias else "sin correspondencia"
                    raise ValueError(f"Imagen {problema} en {ruta.name}: {imagen!r}")
                relativa = coincidencias[0]
            if relativa not in inventario or relativa in registros:
                raise ValueError(f"Imagen fuera del inventario o repetida en {ruta.name}: {relativa}")
            registros[relativa] = fila
        return registros

    def _interpretarCarpeta(
        self, fila: dict, metadatos: dict[str, str], carpetas_subtipo: set[PurePosixPath],
    ) -> None:
        relativa = fila["rutas_imagenes"]
        ruta = PurePosixPath(relativa)
        partes = list(ruta.parts[:-1])
        if self.parametros.estructura_directorios == "por_centro" and partes:
            fila["centro"] = partes.pop(0)
        if partes:
            fila["diagnostico1"] = partes.pop(0)
        if len(partes) > 2:
            raise ValueError(f"Imagen fuera de la estructura de carpetas configurada: {relativa}")
        if len(partes) == 2:
            fila["diagnostico2"], fila["id_paciente"] = partes
        if len(partes) == 1:
            valor = partes[0]
            nivel = self.parametros.nivel_directorio_incompleto
            paciente = _normalizarMetadato("id_paciente", metadatos.get("id_paciente", ""), relativa)
            es_paciente = paciente == valor
            es_subtipo = (
                ruta.parent in carpetas_subtipo or metadatos.get("diagnostico2") == valor
                or bool(paciente and not es_paciente)
            )
            if nivel is None:
                if es_subtipo == es_paciente and _normalizarMetadato("diagnostico2", valor, relativa):
                    raise ValueError(
                        f"Directorio ambiguo entre subtipo y paciente en {relativa}. "
                        "Indica nivel_directorio_incompleto o aporta el CSV de imágenes"
                    )
                nivel = "paciente" if es_paciente and not es_subtipo else "subtipo"
            campo = "id_paciente" if nivel == "paciente" else "diagnostico2"
            fila[campo] = valor

    def _cargarPacientes(self, ruta: Path) -> dict[str, list[dict[str, str]]]:
        pacientes = defaultdict(list)
        campos_requeridos = tuple(campo for campo in _CAMPOS_PACIENTE if campo != "pelo_afro")
        for fila in _leerCSV(ruta, campos_requeridos):
            fila.setdefault("pelo_afro", "")
            paciente = _normalizarMetadato("id_paciente", fila["id_paciente"], ruta.name)
            if not paciente:
                raise ValueError(f"Identificador de paciente ausente en {ruta.name}")
            pacientes[paciente].append(fila)
        return pacientes

    def _incorporarPaciente(self, fila: dict, paciente: dict[str, str], avisos: set[str]) -> None:
        if not fila["centro"]:
            fila["centro"] = paciente.get("centro", "")
        elif paciente.get("centro") and fila["centro"] != paciente["centro"]:
            avisos.add("centro_paciente_distinto")
        if paciente.get("fecha_nacimiento") and fila["fecha_imagen"]:
            nacimiento = date.fromisoformat(paciente["fecha_nacimiento"])
            adquisicion = date.fromisoformat(fila["fecha_imagen"][:10])
            edad = adquisicion.year - nacimiento.year - (
                (adquisicion.month, adquisicion.day) < (nacimiento.month, nacimiento.day)
            )
            if not 0 <= edad <= 120:
                avisos.add("fecha_imagen_anterior_nacimiento" if edad < 0 else "edad_fuera_intervalo")
                fila["edad"] = np.nan
            elif not np.isnan(fila["edad"]) and fila["edad"] != edad:
                raise ValueError(f"Conflicto en edad para {fila['rutas_imagenes']} al combinar los CSV y el NPZ")
            else:
                fila["edad"] = edad

    def _validarIdentidad(
        self, inventario: dict[str, dict], pacientes: dict[str, list[dict[str, str]]],
    ) -> dict[str, dict[str, str]]:
        """Contrasta la identidad y recoge los valores invariantes conocidos."""
        variantes = defaultdict(set)
        categorias = defaultdict(set)

        def registrar(paciente: str, fila: dict, campos: tuple[str, ...]) -> None:
            variantes[paciente.casefold()].add(paciente)
            for campo in campos:
                try:
                    valor = _normalizarMetadato(campo, fila[campo], paciente)
                except ValueError:
                    # Los valores mal formados se validan en los registros que se exportarán.
                    continue
                if valor:
                    categorias[paciente, campo].add(valor)

        for paciente, filas in pacientes.items():
            for fila in filas:
                registrar(paciente, fila, (*_CAMPOS_INVARIANTES_PACIENTE, "fecha_nacimiento"))
        for fila in inventario.values():
            if fila["id_paciente"]:
                registrar(fila["id_paciente"], fila, _CAMPOS_INVARIANTES_PACIENTE)
        for formas in variantes.values():
            if len(formas) > 1:
                raise ValueError(f"Posible colisión de identidad por variantes del ID: {sorted(formas)}")
        invariantes = defaultdict(dict)
        for (paciente, campo), valores in categorias.items():
            if len(valores) > 1:
                raise ValueError(f"Conflicto de identidad en {campo} para el paciente {paciente}: registros contradictorios")
            if campo in _CAMPOS_INVARIANTES_PACIENTE:
                invariantes[paciente][campo] = next(iter(valores))
        return invariantes

    def _cargarAuditoria(
        self, archivos: dict[str, dict], raiz: Path,
    ) -> tuple[dict[str, dict], dict[tuple[str, str], list[dict]], list[dict]]:
        if "inventario_auditado" not in archivos:
            return {}, {}, []

        auditadas = {}
        for fila in _leerCSV(Path(archivos["inventario_auditado"]["ruta"]), COLUMNAS_INVENTARIO):
            ruta = _rutaRelativa(fila["ruta_imagen"], raiz)
            if ruta in auditadas or not fila["id_imagen"]:
                raise ValueError(f"Ruta duplicada o sin ID de imagen en el inventario auditado: {ruta}")
            for campo in ("imagen_legible", "duplicado_exacto", "requiere_revision"):
                if fila[campo].casefold() not in ("true", "false"):
                    raise ValueError(f"Valor booleano inválido de {campo} en el inventario auditado: {ruta}")
                fila[campo] = fila[campo].casefold() == "true"
            if not re.fullmatch(r"[0-9]+", fila["numero_incidencias"]):
                raise ValueError(f"Número de incidencias inválido en el inventario auditado: {ruta}")
            # pandas puede serializar los tamaños enteros como flotantes si falta algún tamaño.
            if fila["tamano_bytes"] and not re.fullmatch(r"[0-9]+(?:\.0+)?", fila["tamano_bytes"]):
                raise ValueError(f"Tamaño inválido en el inventario auditado: {ruta}")
            if fila["sha256"] and not re.fullmatch(r"[a-f0-9]{64}", fila["sha256"]):
                raise ValueError(f"SHA-256 inválido en el inventario auditado: {ruta}")
            if fila["duplicado_exacto"] and not fila["sha256"]:
                raise ValueError(f"Duplicado exacto sin SHA-256 en el inventario auditado: {ruta}")
            auditadas[ruta] = fila

        por_ruta = defaultdict(list)
        globales = []
        for fila in _leerCSV(Path(archivos["incidencias_calidad"]["ruta"]), COLUMNAS_INCIDENCIAS):
            alcance, codigo, severidad = (fila[c] for c in ("alcance", "codigo_incidencia", "severidad"))
            if alcance not in ("imagen", "carpeta", "dataset") or severidad not in _SEVERIDADES[1:] or not codigo:
                raise ValueError("Alcance, código o severidad inválidos en incidencias_calidad")
            if fila["requiere_revision"].casefold() not in ("true", "false"):
                raise ValueError("Valor requiere_revision inválido en incidencias_calidad")
            fila["requiere_revision"] = fila["requiere_revision"].casefold() == "true"
            ruta = _rutaRelativa(fila["ruta_afectada"], raiz, admitir_raiz=alcance != "imagen")
            fila["ruta_afectada"] = ruta
            if codigo == "directorio_inaccesible":
                raise ValueError(f"Cobertura de auditoría incompleta: {codigo} en {ruta}")
            if alcance == "dataset":
                if ruta != "." or fila["ruta_imagen"]:
                    raise ValueError("Una incidencia de dataset debe afectar a la raíz")
                if codigo == "dataset_sin_imagenes" or severidad == "critica":
                    raise ValueError(f"Incidencia global bloqueante de auditoría: {codigo} en {ruta}")
                globales.append(fila)
                continue
            if codigo not in CODIGOS_AUDITORIA_CALIDAD and severidad == "critica":
                raise ValueError(f"Incidencia crítica desconocida de auditoría: {codigo} en {ruta}")
            if alcance == "imagen":
                if _rutaRelativa(fila["ruta_imagen"], raiz) != ruta:
                    raise ValueError(f"Rutas incompatibles en la incidencia de imagen: {ruta}")
                auditada = auditadas.get(ruta)
                if codigo in _CODIGOS_DUPLICADOS and (not auditada or not auditada["duplicado_exacto"]):
                    raise ValueError(f"Incidencia de duplicado sin grupo verificable en el inventario: {ruta}")
                for campo in ("id_imagen", "id_paciente"):
                    if fila[campo] and (not auditada or auditada[campo] != fila[campo]):
                        raise ValueError(f"Inventario e incidencias incompatibles en {campo}: {ruta}")
            elif fila["ruta_imagen"]:
                raise ValueError(f"Incidencia de carpeta con ruta de imagen: {ruta}")
            por_ruta[alcance, ruta].append(fila)
        return auditadas, por_ruta, globales

    def _relacionarAuditoria(
        self, raiz: Path, inventario: dict[str, dict], excluidos: set[str], auditadas: dict[str, dict],
        por_ruta: dict[tuple[str, str], list[dict]], globales: list[dict],
    ) -> dict[str, list[dict]]:
        for ruta in inventario:
            if ruta not in excluidos and len(PurePosixPath(ruta).parts) > 4:
                raise ValueError(f"Ruta fuera de la estructura canónica de la auditoría: {ruta}")
        enlaces = {
            ruta for (alcance, ruta), incidencias in por_ruta.items()
            if alcance == "imagen" and any(i["codigo_incidencia"] == "enlace_simbolico" for i in incidencias)
        }
        faltantes = inventario.keys() - auditadas.keys() - excluidos - enlaces
        sobrantes = auditadas.keys() - inventario.keys()
        if faltantes or (sobrantes and not self.parametros.permitir_subconjunto_auditado):
            raise ValueError(
                "El inventario auditado no corresponde a las imágenes candidatas. "
                f"Sin auditar: {sorted(faltantes)[:5]}. Solo en auditoría: {sorted(sobrantes)[:5]}"
            )
        if any(not (raiz / ruta).is_file() for ruta in sobrantes):
            raise ValueError("El inventario auditado contiene rutas ajenas a la raíz de imágenes")

        asociadas = {}
        for ruta in sorted(inventario.keys() | auditadas.keys()):
            padres = PurePosixPath(ruta).parents
            aplicables = list(por_ruta.get(("imagen", ruta), []))
            for padre in padres:
                aplicables.extend(por_ruta.get(("carpeta", padre.as_posix()), []))
            auditada = auditadas.get(ruta)
            if auditada:
                total = len(aplicables) + len(globales)
                # La auditoría actual puede contar dos veces las incidencias de raíz.
                raiz_incidente = len(globales) + len(por_ruta.get(("carpeta", "."), []))
                if int(auditada["numero_incidencias"]) not in (total, total + raiz_incidente):
                    raise ValueError(f"El inventario y las incidencias no coinciden para {ruta}")
                if auditada["requiere_revision"] != any(i["requiere_revision"] for i in aplicables + globales):
                    raise ValueError(f"Indicador requiere_revision incoherente para {ruta}")
            asociadas[ruta] = aplicables
        return asociadas

    def _relacionarMetadatos(
        self, inventario: dict[str, dict], imagenes: dict[str, dict[str, str]],
        auditadas: dict[str, dict], directorios_excluidos: set[str],
    ) -> Counter[str]:
        """Concilia identidad y etiquetas antes de aplicar las exclusiones de auditoría."""
        sustituciones = Counter()
        carpetas_subtipo: set[PurePosixPath] = set()
        if self.parametros.origen == "carpeta" and self.parametros.nivel_directorio_incompleto is None:
            profundidad = 5 if self.parametros.estructura_directorios == "por_centro" else 4
            for ruta in map(PurePosixPath, inventario.keys() - directorios_excluidos):
                if len(ruta.parts) == profundidad:
                    carpetas_subtipo.add(ruta.parent.parent)
        for ruta, fila in inventario.items():
            metadatos = imagenes.get(ruta, {})
            if self.parametros.origen == "carpeta" and ruta not in directorios_excluidos:
                self._interpretarCarpeta(fila, metadatos, carpetas_subtipo)
            for fuente, registro in (
                (self.parametros.origen, fila), ("CSV de imágenes", metadatos),
                ("inventario auditado", auditadas.get(ruta, {})),
            ):
                for campo in _CAMPOS_IDENTIFICACION:
                    original = registro.get(campo, "")
                    valor = _normalizarMetadato(campo, original, f"{fuente}, imagen {ruta}")
                    if campo == "diagnostico1" and original in _EQUIVALENCIAS_DIAGNOSTICO1:
                        sustituciones[fuente] += 1
                    if registro is fila:
                        fila[campo] = valor
                    else:
                        _anadirMetadato(fila, campo, valor, fuente)
        return sustituciones

    def _completarMetadatos(
        self, aceptadas: dict[str, dict], imagenes: dict[str, dict[str, str]],
        pacientes: dict[str, list[dict[str, str]]], invariantes: dict[str, dict[str, str]], avisos: dict[str, set[str]],
    ) -> None:
        """Valida los valores opcionales de las imágenes que se escribirán en los NPZ."""
        vinculados = {}
        for paciente in sorted({fila["id_paciente"] for fila in aceptadas.values()} & pacientes.keys()):
            conocidos = vinculados[paciente] = {}
            for fila in pacientes[paciente]:
                for campo in _CAMPOS_PACIENTE[1:]:
                    valor = _normalizarMetadato(campo, fila[campo], f"CSV de pacientes, ID {paciente}")
                    if not valor or campo in _CAMPOS_INVARIANTES_PACIENTE:
                        continue
                    if conocidos.setdefault(campo, valor) != valor:
                        raise ValueError(f"Registros de paciente contradictorios en el CSV: {paciente}, campo {campo}")
        for ruta, fila in aceptadas.items():
            if self.parametros.origen == "npz":
                referencia = f"NPZ, imagen {ruta}"
                for campo in (*_CAMPOS_INVARIANTES_PACIENTE, "centro", "fecha_imagen", "dispositivo"):
                    fila[campo] = _normalizarMetadato(campo, fila[campo], referencia)
                try:
                    edad = float(fila["edad"]) if _texto(fila["edad"]) else np.nan
                except ValueError as exc:
                    raise ValueError(f"Edad inválida en {referencia}") from exc
                if not np.isnan(edad) and not 0 <= edad <= 120:
                    raise ValueError(f"Edad fuera del intervalo 0 a 120 en {referencia}")
                fila["edad"] = edad
            fila.update(invariantes.get(fila["id_paciente"], {}))
            metadatos = imagenes.get(ruta, {})
            for campo in ("centro", "fecha_imagen", "dispositivo"):
                valor = _normalizarMetadato(campo, metadatos.get(campo, ""), f"CSV de imágenes, imagen {ruta}")
                if (campo == "centro" and valor and fila[campo] and fila[campo] != valor
                        and self.parametros.origen == "carpeta"):
                    avisos[ruta].add("centro_carpeta_distinto")
                    fila[campo] = valor
                    continue
                _anadirMetadato(fila, campo, valor, "CSV de imágenes")
            paciente = vinculados.get(fila["id_paciente"])
            if paciente:
                self._incorporarPaciente(fila, paciente, avisos[ruta])

    def _incidenciaResuelta(self, incidencia: dict, fila: dict) -> bool:
        codigo = incidencia["codigo_incidencia"]
        if codigo == "id_imagen_duplicado":
            # La identidad de la imagen es la ruta completa, aunque se repita el nombre base.
            return True
        if codigo == "archivo_fuera_estructura":
            return len(PurePosixPath(fila["rutas_imagenes"]).parts) < 4
        if codigo in ("diagnostico_1_desconocido", "diagnostico_2_desconocido"):
            ruta = PurePosixPath(incidencia["ruta_afectada"])
            campo = "diagnostico1" if codigo == "diagnostico_1_desconocido" else "diagnostico2"
            etiqueta = _normalizarMetadato(campo, ruta.name, incidencia["ruta_afectada"])
            if campo == "diagnostico1":
                return len(ruta.parts) == 1 and (
                    not etiqueta or (ruta.name in _EQUIVALENCIAS_DIAGNOSTICO1 and fila[campo] == etiqueta)
                )
            return len(ruta.parts) == 2 and (
                not etiqueta or (len(PurePosixPath(fila["rutas_imagenes"]).parts) == 3 and fila["id_paciente"] == ruta.name)
            )
        return False

    def _seleccionarImagenes(
        self, inventario: dict[str, dict], auditadas: dict[str, dict], asociadas: dict[str, list[dict]],
        avisos: dict[str, set[str]], directorios_excluidos: set[str], raiz: Path,
    ) -> tuple[dict[str, dict], list[dict]]:
        motivos = defaultdict(set)
        severidades = defaultdict(set)
        estructurales = defaultdict(set)
        adicionales = set(self.parametros.excluir_codigos_adicionales)
        estricta = self.parametros.politica_incidencias == "excluir_con_revision"
        archivos_reales = set()
        for ruta, fila in inventario.items():
            imagen = raiz / ruta
            if ruta in directorios_excluidos:
                estructurales[ruta].add("directorio_excluido")
            clave = os.path.normcase(str(imagen))
            if clave in archivos_reales:
                raise ValueError(f"Ruta de imagen duplicada en el inventario: {ruta}")
            archivos_reales.add(clave)
            motivos[ruta].update(avisos[ruta] & adicionales)

            for incidencia in asociadas.get(ruta, []):
                codigo = incidencia["codigo_incidencia"]
                if codigo in ("duplicado_mismo_paciente", "duplicado_diagnosticos_diferentes") and codigo not in adicionales:
                    continue  # El grupo de SHA-256 se evalúa con las etiquetas normalizadas.
                severidades[ruta].add(incidencia["severidad"])
                if codigo in adicionales:
                    motivos[ruta].add(codigo)
                elif codigo == "id_paciente_duplicado":
                    # La validación global de identidad ya ha descartado contradicciones.
                    avisos[ruta].add(codigo)
                elif not self._incidenciaResuelta(incidencia, fila) and (
                    codigo in _EXCLUSIONES_OBLIGATORIAS
                    or (estricta and incidencia["requiere_revision"] and codigo in CODIGOS_AUDITORIA_CALIDAD)
                ):
                    motivos[ruta].add(codigo)
                else:
                    avisos[ruta].add(codigo)

            if ruta in auditadas and not auditadas[ruta]["imagen_legible"]:
                severidades[ruta].add("critica")
                motivos[ruta].add("imagen_no_legible")

            if not estructurales[ruta]:
                if imagen.resolve() != imagen or imagen.is_symlink():
                    estructurales[ruta].add("ruta_enlazada")
                    continue
                try:
                    datos_archivo = imagen.stat()
                except OSError as exc:
                    if motivos[ruta]:
                        continue
                    raise ValueError(f"No se puede verificar la existencia de la imagen del inventario: {ruta}") from exc
                if not stat.S_ISREG(datos_archivo.st_mode):
                    raise ValueError(f"La ruta del inventario no es un archivo: {ruta}")
                tamano_auditado = auditadas.get(ruta, {}).get("tamano_bytes")
                if tamano_auditado and int(tamano_auditado.partition(".")[0]) != datos_archivo.st_size:
                    raise ValueError(f"El archivo actual difiere del inventario auditado en tamaño: {ruta}")

        conservadas = self._resolverDuplicados(inventario, auditadas, motivos, estructurales, severidades)
        aceptadas = {}
        exclusiones = []
        for ruta, fila in inventario.items():
            razones = motivos[ruta] | estructurales[ruta]
            if not razones:
                aceptadas[ruta] = fila
                continue
            origenes = []
            if motivos[ruta]:
                origenes.append("auditoria")
            if estructurales[ruta]:
                origenes.append("validacion_estructural")
            exclusiones.append(_registrarExclusion(
                fila, razones, "+".join(origenes),
                max(severidades[ruta], key=_SEVERIDADES.index, default=""), conservadas.get(ruta, ""),
            ))
        return aceptadas, exclusiones

    def _filtrarPacientes(self, aceptadas: dict[str, dict]) -> tuple[dict[str, dict], list[dict]]:
        filtros = {campo: set(valores) for campo, valores in self.parametros.filtros.items()}
        # Basta una fila no elegible para excluir el grupo completo de ese paciente.
        pacientes_excluidos = {
            fila["id_paciente"] for fila in aceptadas.values()
            if not all(fila[campo] in valores for campo, valores in filtros.items())
        }
        elegibles = {}
        exclusiones = []
        for ruta, fila in aceptadas.items():
            paciente = fila["id_paciente"]
            if paciente and paciente not in pacientes_excluidos:
                elegibles[ruta] = fila
            else:
                motivo = "criterios_elegibilidad" if paciente else "id_paciente_ausente_para_elegibilidad"
                exclusiones.append(_registrarExclusion(fila, {motivo}, "elegibilidad"))
        if not elegibles:
            raise ValueError("Los filtros de elegibilidad no dejan pacientes elegibles")
        return elegibles, exclusiones

    def _resolverDuplicados(
        self, inventario: dict[str, dict], auditadas: dict[str, dict], motivos: dict[str, set[str]],
        estructurales: dict[str, set[str]], severidades: dict[str, set[str]],
    ) -> dict[str, str]:
        por_hash = defaultdict(list)
        for ruta, fila in auditadas.items():
            if fila["sha256"]:
                por_hash[fila["sha256"]].append(ruta)

        conservadas = {}
        for rutas in por_hash.values():
            candidatas = sorted(set(rutas) & inventario.keys())
            if not candidatas:
                continue
            if len(rutas) < 2:
                if auditadas[rutas[0]]["duplicado_exacto"]:
                    raise ValueError(f"Inventario auditado incompleto para el duplicado {rutas[0]}")
                continue
            if any(not auditadas[ruta]["duplicado_exacto"] for ruta in rutas):
                raise ValueError(f"Indicadores incoherentes en el grupo de duplicados de {rutas[0]}")
            filas = [inventario.get(ruta, auditadas[ruta]) for ruta in rutas]
            pacientes = {fila["id_paciente"] for fila in filas}
            etiquetas = {
                tuple(_normalizarMetadato(campo, fila[campo], ruta) for campo in _CAMPOS_IDENTIFICACION[1:])
                for ruta, fila in zip(rutas, filas)
            }
            conflictos = set()
            if len(pacientes - {""}) > 1:
                conflictos.add("duplicado_entre_pacientes")
            if "" in pacientes:
                conflictos.add("duplicado_identidad_no_verificable")
            if len(etiquetas) > 1:
                conflictos.add("duplicado_diagnosticos_diferentes")
            for ruta in candidatas:
                if conflictos:
                    motivos[ruta].update(conflictos)
                    severidades[ruta].add("critica")
            disponibles = [ruta for ruta in candidatas if not motivos[ruta] and not estructurales[ruta]]
            if disponibles:
                elegida = disponibles[0]
                for ruta in candidatas:
                    if ruta == elegida:
                        continue
                    motivos[ruta].add("duplicado_mismo_paciente")
                    severidades[ruta].add("advertencia")
                    conservadas[ruta] = elegida
        return conservadas

    def _prepararUnidades(self, aceptadas: dict[str, dict]) -> dict[str, list[str]]:
        unidades = defaultdict(list)
        for ruta, fila in aceptadas.items():
            unidad = fila["id_paciente"] if self.parametros.separar_por_paciente else ruta
            if not unidad:
                raise ValueError(f"No se puede separar por paciente: falta un identificador fiable para {ruta}")
            unidades[unidad].append(ruta)
        if len(unidades) < len(self.parametros.particiones):
            raise ValueError(
                f"Unidades insuficientes: {len(unidades)} unidades para {len(self.parametros.particiones)} particiones"
            )
        return unidades

    def _obtenerEstratos(
        self, unidades: dict[str, list[str]], aceptadas: dict[str, dict], clases: MapeoClases,
    ) -> dict[str, str]:
        campo = self.parametros.estratificar_por
        mapeo = clases.get(campo, {})
        estratos = {}
        for unidad, rutas in unidades.items():
            if campo == "ninguno":
                estratos[unidad] = ""
                continue
            etiquetas = {aceptadas[ruta][campo] for ruta in rutas} - {""}
            if campo == "diagnostico1":
                if etiquetas - _DIAGNOSTICOS_PRINCIPALES:
                    raise ValueError(f"Diagnóstico principal no reconocido para {unidad}: {sorted(etiquetas)}")
                # Se conserva la prioridad clínica del estrato principal antes de nombrar su clase.
                etiqueta = "cicatricial" if "cicatricial" in etiquetas else next(iter(etiquetas), "")
                estratos[unidad] = mapeo.get(etiqueta, etiqueta)
            else:
                etiquetas = {mapeo.get(etiqueta, etiqueta) for etiqueta in etiquetas}
                if len(etiquetas) > 1:
                    raise ValueError(f"No se puede estratificar por diagnostico2: {unidad} tiene varios subtipos")
                estratos[unidad] = next(iter(etiquetas), "")
        return estratos

    @staticmethod
    def _cuotasEnteras(total: int, proporciones: list[float]) -> list[int]:
        """Redondea por restos mayores y reserva una unidad para cada partición."""
        objetivos = [total * proporcion for proporcion in proporciones]
        cuotas = [int(objetivo) for objetivo in objetivos]
        orden = sorted(range(len(cuotas)), key=lambda i: -(objetivos[i] - cuotas[i]))
        for indice in orden[:total - sum(cuotas)]:
            cuotas[indice] += 1
        for indice in range(len(cuotas)):
            if cuotas[indice] == 0:
                donante = max((i for i in orden if cuotas[i] > 1), key=lambda i: cuotas[i] - objetivos[i])
                cuotas[donante] -= 1
                cuotas[indice] = 1
        return cuotas

    @staticmethod
    def _cuotasPorEstrato(tamanos: list[int], cuotas: list[int], proporciones: list[float]) -> np.ndarray:
        """Resuelve un transporte con márgenes enteros y coste marginal por celda."""
        if len(tamanos) == 1:
            return np.array([cuotas])
        ancho = len(cuotas)
        elegibles = [n >= ancho for n in tamanos]
        reserva = elegibles if min(cuotas) >= sum(elegibles) else [False] * len(tamanos)
        matriz = np.repeat(np.array(reserva, dtype=int)[:, None], ancho, axis=1)
        pendientes = np.r_[tamanos - matriz.sum(axis=1), cuotas - matriz.sum(axis=0)]
        if not pendientes.any():
            return matriz

        filas, columnas, capacidades, costes = [], [], [], []
        for i, tamano in enumerate(tamanos):
            for j, cuota in enumerate(cuotas):
                objetivo = tamano * proporciones[j]
                base, tope = matriz[i, j], min(tamano, cuota)
                limites = sorted({base, tope, *(min(tope, max(base, x)) for x in (1, floor(objetivo), ceil(objetivo)))})
                for inicio, fin in zip(limites, limites[1:]):
                    filas.append(i)
                    columnas.append(j)
                    capacidades.append((0, fin - inicio))
                    # Se premia levemente la primera unidad, sin sacrificar cuotas por cobertura marginal.
                    mejora_cobertura = 0.25 if inicio == 0 else 0
                    costes.append((abs(fin - objetivo) - abs(inicio - objetivo) - mejora_cobertura) / (fin - inicio))

        # Cada variable consume una unidad de su estrato y una plaza de su partición.
        indices = np.arange(len(costes))
        restricciones = coo_matrix(
            (np.ones(2 * len(costes)), (np.r_[filas, np.array(columnas) + len(tamanos)], np.tile(indices, 2))),
            shape=(len(pendientes), len(costes)),
        ).tocsr()
        resultado = linprog(costes, A_eq=restricciones, b_eq=pendientes, bounds=capacidades, method="highs-ds")
        if not resultado.success or not np.allclose(resultado.x, np.rint(resultado.x), atol=1e-7, rtol=0):
            raise ValueError(f"No se pudieron calcular cuotas enteras por estrato: {resultado.message}")
        np.add.at(matriz, (filas, columnas), np.rint(resultado.x).astype(int))
        if matriz.sum(axis=1).tolist() != tamanos or matriz.sum(axis=0).tolist() != cuotas:
            raise ValueError("Las cuotas por estrato no cuadran con las cuotas globales")
        return matriz

    def _repartirPesos(
        self, orden: list[str], estratos: dict[str, str], pesos: dict[str, int],
        pesos_estrato: Counter, cantidades_estrato: Counter, proporciones: list[float],
    ) -> dict[str, int]:
        indices = range(len(proporciones))
        total = sum(pesos.values())
        estratificar = self.parametros.estratificar_por != "ninguno"
        pendientes_estrato = cantidades_estrato.copy()
        orden.sort(key=lambda u: (cantidades_estrato[estratos[u]], estratos[u], -pesos[u]))
        carga = [0] * len(indices)
        recuentos = [0] * len(indices)
        carga_estrato = {estrato: [0] * len(indices) for estrato in pesos_estrato}
        unidades_estrato = {estrato: Counter() for estrato in pesos_estrato}

        def cambio(i: int, variaciones: dict[str, int]) -> float:
            def delta(actual: int, total_peso: int, peso: int) -> float:
                return peso * (2 * (actual - proporciones[i] * total_peso) + peso) / total_peso

            global_ = delta(carga[i], total, sum(variaciones.values()))
            if not estratificar:
                return global_
            return global_ + sum(delta(carga_estrato[e][i], pesos_estrato[e], p) for e, p in variaciones.items())

        def mover(i: int, unidad: str, signo: int) -> None:
            estrato = estratos[unidad]
            peso = signo * pesos[unidad]
            carga[i] += peso
            carga_estrato[estrato][i] += peso
            recuentos[i] += signo
            unidades_estrato[estrato][i] += signo

        destinos = {}
        for posicion, unidad in enumerate(orden):
            estrato = estratos[unidad]
            validos = indices
            vacias = [i for i in indices if not recuentos[i]]
            if len(orden) - posicion == len(vacias):
                validos = vacias
            elif estratificar and cantidades_estrato[estrato] >= len(indices):
                sin_estrato = [i for i in validos if not unidades_estrato[estrato][i]]
                if pendientes_estrato[estrato] == len(sin_estrato):
                    validos = sin_estrato
            destino = min(validos, key=lambda i: (round(cambio(i, {estrato: pesos[unidad]}), 12), i))
            mover(destino, unidad, 1)
            pendientes_estrato[estrato] -= 1
            destinos[unidad] = destino

        def conservaCobertura(estrato: str, origen: int, destino: int) -> bool:
            return unidades_estrato[estrato][origen] > 1 or not unidades_estrato[estrato][destino]

        # Los intercambios pueden mejorar repartos en los que ningún movimiento individual ayuda.
        for _ in range(5):
            for unidad, origen in destinos.items():
                if recuentos[origen] == 1:
                    continue
                estrato, peso = estratos[unidad], pesos[unidad]
                validos = [i for i in indices if i != origen and conservaCobertura(estrato, origen, i)]
                destino = min(validos, key=lambda i: cambio(i, {estrato: peso}), default=origen)
                if destino != origen and cambio(origen, {estrato: -peso}) + cambio(destino, {estrato: peso}) < -1e-9:
                    mover(origen, unidad, -1)
                    mover(destino, unidad, 1)
                    destinos[unidad] = destino
            representantes = {}
            for unidad, destino in destinos.items():
                representantes.setdefault((destino, estratos[unidad], pesos[unidad]), unidad)
            mejor, mejora = None, -1e-9
            for (i, a, peso_a), (j, b, peso_b) in combinations(representantes, 2):
                if i == j or (a == b and peso_a == peso_b):
                    continue
                if a != b and not (conservaCobertura(a, i, j) and conservaCobertura(b, j, i)):
                    continue
                variaciones = {a: peso_b - peso_a} if a == b else {a: -peso_a, b: peso_b}
                coste = cambio(i, variaciones) + cambio(j, {e: -p for e, p in variaciones.items()})
                if coste < mejora:
                    mejora = coste
                    mejor = (i, j, representantes[i, a, peso_a], representantes[j, b, peso_b])
            if mejor is None:
                break
            i, j, primera, segunda = mejor
            mover(i, primera, -1)
            mover(j, segunda, -1)
            mover(j, primera, 1)
            mover(i, segunda, 1)
            destinos[primera], destinos[segunda] = j, i
        return destinos

    def _proporciones(self) -> list[float]:
        suma = sum(p.proporcion for p in self.parametros.particiones)
        return [p.proporcion / suma for p in self.parametros.particiones]

    def _generarAsignaciones(
        self, unidades: dict[str, list[str]], estratos: dict[str, str], semilla: int,
    ) -> tuple[dict[str, str], dict]:
        particiones = self.parametros.particiones
        proporciones = self._proporciones()
        ancho = len(particiones)
        por_imagenes = self.parametros.unidad_proporcion == "imagenes"
        pesos = {unidad: len(rutas) if por_imagenes else 1 for unidad, rutas in unidades.items()}
        pesos_estrato = Counter()
        for unidad, estrato in estratos.items():
            pesos_estrato[estrato] += pesos[unidad]
        rng = np.random.default_rng(semilla)
        orden = rng.permutation(sorted(unidades)).tolist()
        por_estrato = defaultdict(list)
        for unidad in orden:
            por_estrato[estratos[unidad]].append(unidad)
        etiquetas = sorted(por_estrato)
        cantidades = Counter({e: len(por_estrato[e]) for e in etiquetas})
        cuotas = self._cuotasEnteras(len(unidades), proporciones) if len(set(pesos.values())) == 1 else None
        if cuotas is not None:
            # Permutar las columnas evita resolver siempre los empates en el mismo conjunto.
            columnas = rng.permutation(ancho).tolist()
            matriz = self._cuotasPorEstrato(
                [cantidades[e] for e in etiquetas], [cuotas[i] for i in columnas], [proporciones[i] for i in columnas],
            )
            destinos = {}
            for estrato, fila in zip(etiquetas, matriz.tolist()):
                indices = [i for i, n in zip(columnas, fila) for _ in range(n)]
                destinos.update(zip(por_estrato[estrato], indices, strict=True))
            unidades_estrato = {e: dict(zip(columnas, fila)) for e, fila in zip(etiquetas, matriz.tolist())}
            peso_comun = next(iter(pesos.values()))
            carga_estrato = {e: {i: n * peso_comun for i, n in recuentos.items()} for e, recuentos in unidades_estrato.items()}
        else:
            destinos = self._repartirPesos(orden, estratos, pesos, pesos_estrato, cantidades, proporciones)
            unidades_estrato = {e: Counter() for e in etiquetas}
            carga_estrato = {e: Counter() for e in etiquetas}
            for unidad, i in destinos.items():
                estrato = estratos[unidad]
                unidades_estrato[estrato][i] += 1
                carga_estrato[estrato][i] += pesos[unidad]

        asignaciones = {
            ruta: particiones[destinos[unidad]].nombre for unidad, rutas in unidades.items() for ruta in rutas
        }
        detalle = {
            "cuotas_enteras": {p.nombre: cuotas[i] for i, p in enumerate(particiones)} if cuotas else None,
            "estratos": [],
        }
        if self.parametros.estratificar_por != "ninguno":
            cobertura_conjunta = cuotas is None or min(cuotas) >= sum(n >= ancho for n in cantidades.values())
            for estrato in etiquetas:
                detalle["estratos"].append({
                    "etiqueta": estrato or None, "unidades": cantidades[estrato],
                    "cobertura_completa_posible_por_recuento": cobertura_conjunta and cantidades[estrato] >= ancho,
                    "particiones_sin_estrato": [p.nombre for i, p in enumerate(particiones) if not unidades_estrato[estrato][i]],
                    "por_particion": {
                        p.nombre: {"unidades": unidades_estrato[estrato][i],
                                   "peso_real": carga_estrato[estrato][i],
                                   "peso_objetivo": pesos_estrato[estrato] * proporciones[i]}
                        for i, p in enumerate(particiones)
                    },
                })
        return asignaciones, detalle

    def _validarParticiones(
        self, aceptadas: dict[str, dict], asignadas: dict[str, str], exclusiones: list[dict],
        unidades: dict[str, list[str]], estratos: dict[str, str], detalle: dict,
    ) -> tuple[dict[str, list[dict]], int]:
        excluidas = {fila["ruta_imagen"] for fila in exclusiones}
        if asignadas.keys() != aceptadas.keys() or excluidas & asignadas.keys():
            raise ValueError("Asignación inválida: la cobertura de imágenes aceptadas no es exclusiva")
        por_particion = {p.nombre: [] for p in self.parametros.particiones}
        pacientes = defaultdict(set)
        for ruta in sorted(asignadas):
            fila, particion = aceptadas[ruta], asignadas[ruta]
            if particion not in por_particion:
                raise ValueError(f"Partición desconocida en las asignaciones: {particion}")
            por_particion[particion].append(fila)
            if fila["id_paciente"]:
                pacientes[fila["id_paciente"]].add(particion)
        compartidos = sum(len(particiones) > 1 for particiones in pacientes.values())
        if self.parametros.separar_por_paciente and compartidos:
            raise ValueError("Hay pacientes compartidos entre particiones")
        if any(not filas for filas in por_particion.values()):
            raise ValueError("El reparto contiene particiones vacías")
        self._validarCuotas(unidades, estratos, asignadas, detalle)
        return por_particion, compartidos

    def _validarCuotas(
        self, unidades: dict[str, list[str]], estratos: dict[str, str], asignadas: dict[str, str], detalle: dict,
    ) -> None:
        recuentos, pesos = Counter(), Counter()
        por_imagenes = self.parametros.unidad_proporcion == "imagenes"
        for unidad, rutas in unidades.items():
            particion = asignadas[rutas[0]]
            clave = (estratos[unidad], particion)
            recuentos[clave] += 1
            pesos[clave] += len(rutas) if por_imagenes else 1

        nombres = [p.nombre for p in self.parametros.particiones]
        cantidades = Counter(estratos.values())
        pesos_iguales = not por_imagenes or len({len(rutas) for rutas in unidades.values()}) == 1
        cobertura_conjunta = True
        if pesos_iguales:
            cuotas = self._cuotasEnteras(len(unidades), self._proporciones())
            reales = Counter(asignadas[rutas[0]] for rutas in unidades.values())
            if [reales[n] for n in nombres] != cuotas or detalle["cuotas_enteras"] != dict(zip(nombres, cuotas)):
                raise ValueError("El reparto incumple las cuotas globales enteras")
            cobertura_conjunta = min(cuotas) >= sum(n >= len(nombres) for n in cantidades.values())

        if self.parametros.estratificar_por == "ninguno":
            return
        planes = {e["etiqueta"] or "": e["por_particion"] for e in detalle["estratos"]}
        if planes.keys() != cantidades.keys():
            raise ValueError("El reparto no informa de todos los estratos")
        for estrato, cantidad in cantidades.items():
            for nombre in nombres:
                clave = (estrato, nombre)
                plan = planes[estrato][nombre]
                if plan["unidades"] != recuentos[clave] or plan["peso_real"] != pesos[clave]:
                    raise ValueError(f"El reparto incumple las cuotas por estrato en {nombre}")
                if cobertura_conjunta and cantidad >= len(nombres) and not recuentos[clave]:
                    raise ValueError(f"El reparto deja sin cubrir un estrato viable en {nombre}")

    @staticmethod
    def _arraysNPZ(filas: list[dict]) -> dict[str, np.ndarray]:
        arrays = {
            campo: np.asarray([fila[campo] for fila in filas], dtype=float if campo == "edad" else str)
            for campo in CAMPOS_NPZ
        }
        if any(array.shape != (len(filas),) or array.dtype.hasobject for array in arrays.values()):
            raise ValueError("Los datos a exportar incumplen el contrato NPZ")
        return arrays

    @staticmethod
    def _estadisticasDiagnostico(filas: list[dict], campo: str, mapeo: dict[str, str] | None = None) -> dict:
        mapeo = mapeo or {}
        registros = [(mapeo.get(fila[campo], fila[campo]), fila["id_paciente"]) for fila in filas]
        categorias = Counter(categoria for categoria, _ in registros)
        pacientes = {(categoria, paciente) for categoria, paciente in registros if paciente}
        conocidas = Counter(paciente for categoria, paciente in pacientes if categoria)
        return {
            "imagen": dict(sorted(categorias.items())),
            "paciente": dict(sorted(Counter(categoria for categoria, _ in pacientes).items())),
            "imagenes_desconocidas": categorias[""],
            "pacientes_con_varias_categorias_conocidas": sum(n > 1 for n in conocidas.values()),
        }

    def _resumenSeleccion(
        self, inventario: dict[str, dict], aceptadas: dict[str, dict], exclusiones: list[dict],
        avisos: dict[str, set[str]], globales: list[dict],
    ) -> dict:
        razones = {fila["ruta_imagen"]: set(json.loads(fila["motivos_exclusion"])) for fila in exclusiones}
        duplicados = _CODIGOS_DUPLICADOS | {"duplicado_identidad_no_verificable"}
        conflictos = duplicados - {"duplicado_mismo_paciente"}
        return {
            "imagenes_candidatas": len(inventario),
            "pacientes_candidatos": len({fila["id_paciente"] for fila in inventario.values()} - {""}),
            "imagenes_aceptadas": len(aceptadas),
            "pacientes_aceptados": len({fila["id_paciente"] for fila in aceptadas.values()} - {""}),
            "imagenes_excluidas": len(exclusiones),
            "imagenes_aceptadas_con_advertencias": sum(bool(avisos[ruta]) for ruta in aceptadas),
            "excluidas_por_motivo": dict(sorted(Counter(codigo for codigos in razones.values() for codigo in codigos).items())),
            "excluidas_por_diagnostico": {
                campo: dict(sorted(Counter(fila[campo] for fila in exclusiones).items()))
                for campo in ("diagnostico1", "diagnostico2")
            },
            "advertencias_conservadas": dict(sorted(Counter(c for ruta in aceptadas for c in avisos[ruta]).items())),
            "incidencias_globales": dict(sorted(Counter(i["codigo_incidencia"] for i in globales).items())),
            "duplicados_exactos_descartados": sum(bool(codigos & duplicados) for codigos in razones.values()),
            "conflictos_detectados": len(
                {ruta for ruta, codigos in razones.items() if codigos & conflictos}
                | {ruta for ruta, codigos in avisos.items() if codigos & {
                    "centro_paciente_distinto", "centro_carpeta_distinto", "fecha_imagen_anterior_nacimiento", "edad_fuera_intervalo",
                }}
            ),
            "pacientes_con_varios_diagnosticos_principales": self._estadisticasDiagnostico(
                list(aceptadas.values()), "diagnostico1",
            )["pacientes_con_varias_categorias_conocidas"],
            "metadatos_ausentes_en_aceptadas": {
                campo: sum(bool(np.isnan(fila[campo])) if campo == "edad" else not fila[campo] for fila in aceptadas.values())
                for campo in CAMPOS_NPZ if campo != "rutas_imagenes"
            },
            "criterio_recuentos": "Una imagen puede contribuir a varios motivos o advertencias. "
            "Los conflictos cuentan imágenes afectadas por duplicados incompatibles o discrepancias de metadatos.",
        }

    @staticmethod
    def _resumenMetadatos(filas: list[dict], pacientes: int) -> dict:
        campos = ("id_paciente", "fecha_imagen", *_CAMPOS_RESUMEN_METADATOS)
        datos = pd.DataFrame.from_records(filas, columns=campos)
        datos = datos.mask(datos.eq(""))
        datos["fecha_imagen"] = datos["fecha_imagen"].map(interpretarFecha, na_action="ignore")
        edades_pacientes = edadPorPaciente(datos)
        distribuciones = {campo: _porCategoria(datos, campo, pacientes) for campo in _CAMPOS_RESUMEN_METADATOS[:-1]}
        distribuciones["edad"] = {
            unidad: _filasDistribucion(edades.dropna().astype(int).value_counts().sort_index(), int(edades.count()))
            for unidad, edades in (("imagen", datos["edad"]), ("paciente", edades_pacientes))
        }
        return {
            "distribuciones_metadatos": distribuciones,
            "disponibilidad_metadatos": {
                campo: {
                    "imagenes_sin_dato": int(datos[campo].isna().sum()),
                    "pacientes_sin_dato": pacientes - datos.loc[datos[campo].notna(), "id_paciente"].nunique(),
                }
                for campo in _CAMPOS_RESUMEN_METADATOS
            },
            "imagenes_sin_id_paciente": int(datos["id_paciente"].isna().sum()),
            "imagenes_por_paciente": _resumenNumerico(
                datos["id_paciente"].value_counts(), "imagenes_por_paciente", "imágenes", "paciente", (),
            ),
        }

    def _resumenParticiones(
        self, grupos: dict[str, list[dict]], total_imagenes: int, total_pacientes: int, clases: MapeoClases,
    ) -> dict:
        resumen = {}
        peso_pacientes = self.parametros.unidad_proporcion == "pacientes"
        for particion in self.parametros.particiones:
            filas = grupos[particion.nombre]
            pacientes = len({fila["id_paciente"] for fila in filas} - {""})
            imagenes = len(filas)
            proporcion_imagenes = imagenes / total_imagenes
            proporcion_pacientes = pacientes / total_pacientes if total_pacientes else None
            proporcion_real = proporcion_pacientes if peso_pacientes else proporcion_imagenes
            total_peso = total_pacientes if peso_pacientes else total_imagenes
            peso = pacientes if peso_pacientes else imagenes
            resumen[particion.nombre] = {
                "nombre": particion.nombre,
                "proporcion_solicitada": particion.proporcion,
                "imagenes": imagenes,
                "pacientes": pacientes,
                "proporcion_real_imagenes": proporcion_imagenes,
                "proporcion_real_pacientes": proporcion_pacientes,
                "desviacion_proporcion": proporcion_real - particion.proporcion,
                "cuota_objetivo": total_peso * particion.proporcion,
                "desviacion_cuota": peso - total_peso * particion.proporcion,
                "diagnostico1": self._estadisticasDiagnostico(filas, "diagnostico1"),
                "diagnostico2": self._estadisticasDiagnostico(filas, "diagnostico2"),
                **self._resumenMetadatos(filas, pacientes),
            }
            if clases:
                resumen[particion.nombre][CLASES_EXPERIMENTALES] = {
                    campo: self._estadisticasDiagnostico(filas, campo, mapeo) for campo, mapeo in clases.items()
                }
        return resumen

    def _guardarArtefactos(
        self, directorio: Path, raiz: Path, arrays: dict[str, dict[str, np.ndarray]],
        exclusiones: list[dict], asignaciones: list[dict], resumen: dict, clases: MapeoClases,
        advertencias_auditoria: dict[str, list[str]] | None,
    ) -> tuple[dict[str, Artefacto], dict[str, ErrorArtefacto]]:
        publicados = {}
        fallidos = {}
        salidas = self.obtenerSalidasPrevistas()
        for clave, salida in salidas.items():
            tipo = salida.tipo
            ruta = directorio / f"{clave}.{tipo}"
            metadata = {}
            try:
                if tipo == "npz":
                    _guardarNPZ(arrays[clave], ruta)
                    metadata = {"raiz_imagenes": str(raiz), "rutas_relativas": True}
                    if clases:
                        metadata[CLASES_EXPERIMENTALES] = clases
                    if advertencias_auditoria is not None:
                        metadata[_ADVERTENCIAS_AUDITORIA] = {
                            ruta: advertencias_auditoria[ruta] for ruta in arrays[clave]["rutas_imagenes"].tolist()
                            if ruta in advertencias_auditoria
                        }
                elif clave == "imagenes_excluidas":
                    guardarCSV(pd.DataFrame(exclusiones, columns=_COLUMNAS_EXCLUSION), ruta)
                elif clave == "asignaciones_particiones":
                    guardarCSV(pd.DataFrame(asignaciones, columns=_COLUMNAS_ASIGNACION), ruta)
                else:
                    resumen["artefactos_disponibles"] = [*publicados, clave]
                    resumen["artefactos_fallidos"] = {k: v.model_dump() for k, v in fallidos.items()}
                    guardarTexto(json.dumps(resumen, ensure_ascii=False, indent=4, allow_nan=False) + "\n", ruta)
            except (OSError, TypeError, ValueError) as exc:
                fallidos[clave] = ErrorArtefacto(tipo=tipo, error=f"{ruta.name}: {type(exc).__name__}: {exc}")
            else:
                publicados[clave] = Artefacto(tipo=tipo, ruta=ruta, metadata=metadata)
        return publicados, fallidos

    def _advertenciasHeredadas(self, fuente: Artefacto | None) -> dict[str, list[str]] | None:
        datos = fuente.metadata.get(_ADVERTENCIAS_AUDITORIA) if fuente is not None else None
        if datos is None:
            _LOGGER.warning("El NPZ carece de información de auditoría recuperable. Sus advertencias son desconocidas.")
        elif not isinstance(datos, dict) or any(
            not isinstance(codigos, list) or not all(isinstance(codigo, str) and codigo for codigo in codigos)
            for codigos in datos.values()
        ):
            raise ValueError("Metadatos de advertencias de auditoría inválidos")
        if self.parametros.excluir_codigos_adicionales:
            alcance = (
                "Solo se comprueban los códigos de las advertencias heredadas" if datos is not None
                else "No se han podido comprobar los códigos solicitados"
            )
            _LOGGER.warning("excluir_codigos_adicionales sin auditoría directa. %s.", alcance)
        if self.parametros.politica_incidencias == "excluir_con_revision":
            _LOGGER.warning("Sin auditoría directa no se puede volver a comprobar qué incidencias requieren revisión.")
        return datos

    def ejecutar(self, contexto: ContextoExperimento) -> ResultadosGenerarParticiones:
        inicio = time.perf_counter()
        parametros = self.parametros
        origen, raiz, archivos = self._resolverEntradas(contexto)
        fuente_npz = contexto.entradas.get("dataset_npz")
        clases_origen = leerClasesExperimentales(fuente_npz.metadata) if fuente_npz is not None else {}
        clases = clases_origen | parametros.mapeoClases()
        auditadas, por_ruta, globales = self._cargarAuditoria(archivos, raiz)
        inventario = self._cargarCarpeta(raiz) if parametros.origen == "carpeta" else self._cargarNPZ(origen, raiz)
        inventario = dict(sorted(inventario.items()))
        directorios = set(parametros.directorios_excluidos)
        excluidos = {ruta for ruta in inventario if directorios.intersection(PurePosixPath(ruta).parts[:-1])}
        incidencias = {}
        if "inventario_auditado" in archivos:
            incidencias = self._relacionarAuditoria(raiz, inventario, excluidos, auditadas, por_ruta, globales)
        imagenes = {}
        pacientes = {}
        if "csv_imagenes" in archivos:
            imagenes = self._metadatosPorImagen(Path(archivos["csv_imagenes"]["ruta"]), inventario, raiz)
        if "csv_pacientes" in archivos:
            pacientes = self._cargarPacientes(Path(archivos["csv_pacientes"]["ruta"]))
        sustituciones = self._relacionarMetadatos(inventario, imagenes, auditadas, excluidos)
        invariantes = self._validarIdentidad(inventario, pacientes)
        avisos: dict[str, set[str]] = defaultdict(set)
        auditoria_directa = "inventario_auditado" in archivos
        heredadas = None
        if not auditoria_directa and parametros.origen == "npz":
            heredadas = self._advertenciasHeredadas(fuente_npz)
            for ruta in inventario.keys() & (heredadas or {}).keys():
                avisos[ruta].update(heredadas[ruta])
        elif not auditoria_directa and parametros.excluir_codigos_adicionales:
            _LOGGER.warning("excluir_codigos_adicionales: no se han podido comprobar los códigos solicitados sin auditoría.")
        aceptadas, exclusiones = self._seleccionarImagenes(inventario, auditadas, incidencias, avisos, excluidos, raiz)
        advertencias_auditoria = (
            {ruta: sorted(avisos[ruta]) for ruta in aceptadas if avisos[ruta]}
            if auditoria_directa or heredadas is not None else None
        )
        seleccion_elegibilidad = {}
        if parametros.filtros:
            elegibles, excluidas_por_filtros = self._filtrarPacientes(aceptadas)
            seleccion_elegibilidad = {
                "imagenes_excluidas_antes_del_filtro": len(exclusiones),
                "pacientes_excluidos_antes_del_filtro": len(
                    {fila["id_paciente"] for fila in inventario.values()}
                    - {fila["id_paciente"] for fila in aceptadas.values()} - {""}
                ),
                "imagenes_excluidas_por_filtros": len(excluidas_por_filtros),
                "pacientes_excluidos_por_filtros": len({fila["id_paciente"] for fila in excluidas_por_filtros} - {""}),
            }
            aceptadas = elegibles
            exclusiones = sorted(exclusiones + excluidas_por_filtros, key=lambda fila: fila["ruta_imagen"])
        self._completarMetadatos(aceptadas, imagenes, pacientes, invariantes, avisos)
        # fijarSemilla() publica aquí la semilla efectiva antes de ejecutar cada paso.
        semilla = parametros.seed_especifica
        if semilla is None:
            heredada = os.environ.get("PYTHONHASHSEED", "")
            semilla = int(heredada) if heredada.isascii() and heredada.isdecimal() else ParametrosPipeline.model_fields["global_seed"].default
        hay_particiones = bool(parametros.particiones)
        grupos = {}
        asignadas = {}
        detalle = {"cuotas_enteras": None, "estratos": None}
        compartidos = None
        unidad_reparto = None
        if hay_particiones:
            unidades = self._prepararUnidades(aceptadas)
            estratos = self._obtenerEstratos(unidades, aceptadas, clases)
            asignadas, detalle = self._generarAsignaciones(unidades, estratos, semilla)
            grupos, compartidos = self._validarParticiones(aceptadas, asignadas, exclusiones, unidades, estratos, detalle)
            unidad_reparto = "pacientes" if parametros.separar_por_paciente else "imagenes"
        elif not aceptadas:
            raise ValueError("No hay imágenes aceptadas para generar dataset_completo.npz")

        arrays = {nombre: self._arraysNPZ(filas) for nombre, filas in grupos.items()}
        if parametros.generar_dataset_completo:
            arrays["dataset_completo"] = self._arraysNPZ(list(aceptadas.values()))
        asignaciones = [
            {"ruta_imagen": ruta, "id_paciente": fila["id_paciente"], "particion": asignadas[ruta],
             "advertencias": json.dumps(sorted(avisos[ruta]), ensure_ascii=False)}
            for ruta, fila in (aceptadas.items() if hay_particiones else ())
        ]
        seleccion = self._resumenSeleccion(inventario, aceptadas, exclusiones, avisos, globales)
        seleccion.update(seleccion_elegibilidad)
        contexto_raiz = Path(contexto.ruta_dataset).resolve()
        resumen = {
            "id_experimento": parametros.id,
            "origen": parametros.origen,
            "ruta_origen": str(origen),
            "raiz_imagenes": str(raiz),
            "criterio_rutas": "Rutas POSIX relativas a raiz_imagenes en el resumen y en los metadatos del artefacto.",
            "estructura_directorios": parametros.estructura_directorios,
            "nivel_directorio_incompleto": parametros.nivel_directorio_incompleto,
            "directorios_excluidos": parametros.directorios_excluidos,
            "seed": semilla,
            "unidad_reparto": unidad_reparto,
            "separar_por_paciente": parametros.separar_por_paciente if hay_particiones else None,
            "unidad_proporcion": parametros.unidad_proporcion if hay_particiones else None,
            "estratificar_por": parametros.estratificar_por if hay_particiones else None,
            "csv_pacientes_utilizado": "csv_pacientes" in archivos,
            "csv_imagenes_utilizado": "csv_imagenes" in archivos,
            "auditoria_utilizada": "inventario_auditado" in archivos,
            "permitir_subconjunto_auditado": parametros.permitir_subconjunto_auditado,
            "politica_incidencias": parametros.politica_incidencias,
            "excluir_codigos_adicionales": parametros.excluir_codigos_adicionales,
            "filtros": parametros.filtros,
            CLASES_EXPERIMENTALES: clases,
            "normalizacion_diagnostico1": {
                "equivalencias": dict(_EQUIVALENCIAS_DIAGNOSTICO1),
                "registros_normalizados_por_fuente": dict(sorted(sustituciones.items())),
            },
            "criterio_identidad_paciente": (
                "Un ID literal se trata como global si los datos de identidad disponibles son compatibles. "
                "La coincidencia por sí sola no verifica la identidad clínica. Las repeticiones señaladas por la "
                "auditoría quedan registradas como advertencias si se conservan las imágenes."
            ),
            "criterio_diagnostico_por_paciente": (
                "Para el estrato del paciente se prioriza cicatricial. Las etiquetas principales reconocidas "
                "se publican como cicatricial y no_cicatricial. Los estratos utilizan las clases experimentales cuando hay un mapping. "
                "Para subtipo se exige una única clase conocida. Los marcadores desconocido y "
                "no_aplicable indican ausencia. Un estrato JSON null indica "
                "diagnóstico desconocido. En las distribuciones, la clave vacía indica valor ausente y un paciente "
                "puede contarse una vez por cada categoría en la que aparece."
            ) if hay_particiones else None,
            "advertencia_independencia": None if not hay_particiones or parametros.separar_por_paciente else (
                "El reparto por imagen permite que un paciente aparezca en varias particiones."
            ),
            "reproducibilidad": {
                "archivos_entrada": archivos,
                "raiz_manifiesto_pipeline": str(contexto_raiz),
                "imagenes_dentro_de_raiz_manifiesto": raiz.is_relative_to(contexto_raiz),
                "numpy": np.__version__,
                "desempate": (
                    "Rutas ordenadas, permutación NumPy con la semilla y orden de particiones del JSON. "
                    if hay_particiones else ""
                ) + "En duplicados compatibles se conserva la primera ruta elegible en orden lexicográfico.",
            },
            "seleccion": seleccion,
            "particiones": self._resumenParticiones(
                grupos, len(aceptadas), seleccion["pacientes_aceptados"], clases,
            ) if hay_particiones else {},
            "verificaciones": {
                "imagenes_asignadas": len(asignadas) if hay_particiones else None,
                "imagenes_aceptadas": len(aceptadas),
                "cobertura_completa": True if hay_particiones else None,
                "sin_imagenes_compartidas": True if hay_particiones else None,
                "sin_pacientes_compartidos": compartidos == 0 if hay_particiones else None,
                "pacientes_compartidos": compartidos,
                "contrato_npz_valido": True,
                "limitaciones_estratificacion": (
                    [e for e in detalle["estratos"] if e["particiones_sin_estrato"] or any(
                        abs(p["peso_real"] - p["peso_objetivo"]) >= 1 - 1e-9
                        for p in e["por_particion"].values()
                    )] if hay_particiones else None
                ),
                **detalle,
            },
        }
        artefactos, fallidos = self._guardarArtefactos(
            Path(contexto.directorio).resolve(), raiz, arrays, exclusiones, asignaciones, resumen, clases,
            advertencias_auditoria,
        )
        return ResultadosGenerarParticiones(
            duracion=time.perf_counter() - inicio, artefactos=artefactos, artefactos_fallidos=fallidos,
        )

