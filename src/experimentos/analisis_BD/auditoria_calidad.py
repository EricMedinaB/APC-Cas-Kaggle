"""
Created on 25/11/2026
@author: Eric Medina

Auditoría no destructiva de la estructura, integridad y calidad del dataset.
"""

from __future__ import annotations

import os
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

from models.mod_artefactos import Artefacto, EspecificacionArtefacto
from models.mod_experimentos import ParametrosAuditoriaCalidad
from models.mod_resultados import ResumenAuditoriaCalidad, ResultadosAuditoriaCalidad
from models.modelos import esNombreSubtipo
from src.experimentos.contexto_experimento import ContextoExperimento
from src.experimentos.experimento_base import ExperimentoBase
from src.utils.archivos import guardarCSV, guardarJSON
from src.utils.importacion_artefactos import sha256Recurso


# =======================
# CONTRATO DE LA AUDITORÍA
# =======================

COLUMNAS_INVENTARIO = [
    "id_imagen", "id_paciente", "diagnostico1", "diagnostico2", "ruta_imagen",
    "ancho", "alto", "formato", "modo_color", "tamano_bytes", "sha256",
    "imagen_legible", "duplicado_exacto", "brillo_medio", "varianza_laplaciano",
    "numero_incidencias", "requiere_revision",
]

COLUMNAS_INCIDENCIAS = [
    "id_imagen", "id_paciente", "ruta_imagen", "ruta_afectada", "alcance",
    "categoria", "codigo_incidencia", "severidad", "descripcion", "requiere_revision",
]

FORMATOS_POR_EXTENSION = {
    ".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG",
    ".tif": "TIFF", ".tiff": "TIFF",
}

# Umbrales orientativos y NO validados clínicamente. Solo se usan si se
# activa explícitamente la comprobación visual opcional.
RESOLUCION_MINIMA_VISUAL = 128
LUMINANCIA_MINIMA_VISUAL = 30.0
LUMINANCIA_MAXIMA_VISUAL = 225.0
VARIANZA_LAPLACIANA_MINIMA = 20.0


class ExperimentoAuditoriaCalidad(ExperimentoBase):
    """Audita el formato canónico sin cambiar ni excluir archivos del dataset.

    Una incidencia del dataset NO es un fallo de ejecución. El estado de
    calidad se guarda en resumen_auditoria.json y la política del pipeline
    solo se aplica a errores reales al producir los tres artefactos.
    """

    def __init__(self, parametros: ParametrosAuditoriaCalidad) -> None:
        if not isinstance(parametros, ParametrosAuditoriaCalidad):
            raise TypeError("Se requieren ParametrosAuditoriaCalidad")
        super().__init__(parametros)
        self.parametros: ParametrosAuditoriaCalidad = parametros

    def obtenerSalidasPrevistas(self) -> dict[str, EspecificacionArtefacto]:
        return {
            "inventario_auditado": EspecificacionArtefacto(tipo="csv"),
            "incidencias_calidad": EspecificacionArtefacto(tipo="csv"),
            "resumen_auditoria": EspecificacionArtefacto(tipo="json"),
        }

    # ==============================
    # 1. AUDITORÍA DE LA ESTRUCTURA
    # ==============================

    def _auditarEstructura(self, ruta_dataset: Path, incidencias: list[dict]) -> tuple[list[Path], dict[str, list[Path]]]:
        """Primera pasada: estructura, diagnósticos y unicidad de pacientes."""
        rutas_imagenes: list[Path] = []
        ubicaciones_pacientes: dict[str, list[Path]] = defaultdict(list)
        diagnosticos_1 = set(self.parametros.diagnosticos_1_permitidos)
        permitidos = self.parametros.diagnosticos_2_permitidos
        diagnosticos_2 = set(permitidos) if permitidos is not None else None
        extensiones = set(self.parametros.extensiones_permitidas)

        def errorLectura(exc: OSError) -> None:
            ruta = Path(exc.filename) if exc.filename else ruta_dataset
            relativa = ruta.relative_to(ruta_dataset).as_posix() if ruta.is_relative_to(ruta_dataset) else "."
            self._anadirIncidencia(incidencias, "estructura", "directorio_inaccesible", "critica",
                                   f"No se puede recorrer el directorio: {exc}", relativa, "carpeta")

        for directorio_actual, carpetas, archivos in os.walk(
            ruta_dataset, topdown=True, followlinks=False, onerror=errorLectura
        ):
            directorio = Path(directorio_actual)
            relativa_directorio = directorio.relative_to(ruta_dataset)
            partes = relativa_directorio.parts
            profundidad = len(partes)
            carpetas.sort()
            archivos.sort()

            # Prohibir enlaces simbólicos: tampoco se recorren los de directorios.
            for nombre in list(carpetas):
                ruta = directorio / nombre
                if ruta.is_symlink():
                    self._anadirIncidencia(incidencias, "estructura", "enlace_simbolico", "critica",
                                           "No se permiten carpetas enlazadas simbólicamente", ruta.relative_to(ruta_dataset).as_posix(), "carpeta")
                    carpetas.remove(nombre)

            if profundidad == 1 and partes[0] not in diagnosticos_1:
                self._anadirIncidencia(incidencias, "estructura", "diagnostico_1_desconocido", "critica",
                                       f"Diagnóstico 1 no permitido: '{partes[0]}'", relativa_directorio.as_posix(), "carpeta")
            if profundidad == 2 and (
                not esNombreSubtipo(partes[1]) or (diagnosticos_2 is not None and partes[1] not in diagnosticos_2)
            ):
                self._anadirIncidencia(incidencias, "estructura", "diagnostico_2_desconocido", "critica",
                                       f"Diagnóstico 2 no permitido: '{partes[1]}'", relativa_directorio.as_posix(), "carpeta")
            if profundidad == 3:
                id_paciente = partes[2]
                if not id_paciente.strip() or id_paciente != id_paciente.strip():
                    self._anadirIncidencia(incidencias, "identificadores", "id_paciente_invalido", "critica",
                                           "Identificador de paciente vacío o con espacios en los extremos", relativa_directorio.as_posix(), "carpeta")
                ubicaciones_pacientes[id_paciente.casefold()].append(relativa_directorio)
            elif profundidad > 3:
                self._anadirIncidencia(incidencias, "estructura", "carpeta_inesperada", "critica",
                                       "Carpeta por debajo del nivel de paciente", relativa_directorio.as_posix(), "carpeta")

            if profundidad == 3 and not archivos and not carpetas:
                self._anadirIncidencia(incidencias, "estructura", "carpeta_paciente_vacia", "advertencia",
                                       "El paciente no contiene imágenes", relativa_directorio.as_posix(), "carpeta")

            for nombre in archivos:
                ruta = directorio / nombre
                relativa = ruta.relative_to(ruta_dataset).as_posix()
                if ruta.is_symlink():
                    self._anadirIncidencia(incidencias, "estructura", "enlace_simbolico", "critica",
                                           "No se permiten archivos enlazados simbólicamente", relativa, "imagen")
                    continue
                if profundidad != 3:
                    self._anadirIncidencia(incidencias, "estructura", "archivo_fuera_estructura", "critica",
                                           "Archivo fuera de Diagnostico1/Diagnostico2/id_paciente/", relativa, "imagen")
                if ruta.suffix.lower() not in extensiones:
                    self._anadirIncidencia(incidencias, "archivos", "extension_no_permitida", "advertencia",
                                           f"Extensión no admitida: '{ruta.suffix}'", relativa, "imagen")
                    continue
                rutas_imagenes.append(ruta)

        # Un ID de paciente puede existir en una sola carpeta en todo el dataset.
        for ubicaciones in ubicaciones_pacientes.values():
            if len(ubicaciones) > 1:
                for ubicacion in ubicaciones:
                    self._anadirIncidencia(
                        incidencias, "identificadores", "id_paciente_duplicado", "critica",
                        "Un mismo ID de paciente aparece en varias carpetas: "
                        + ", ".join(r.as_posix() for r in ubicaciones),
                        ubicacion.as_posix(), "carpeta",
                    )
        if not rutas_imagenes:
            self._anadirIncidencia(incidencias, "estructura", "dataset_sin_imagenes", "critica",
                                   "No se encontraron imágenes con extensiones admitidas", ".", "dataset")
        return rutas_imagenes, ubicaciones_pacientes

    # ===============================
    # 2. AUDITORÍA DE LAS IMÁGENES
    # ===============================

    @staticmethod
    def _anadirIncidencia(
        incidencias: list[dict], categoria: str, codigo: str, severidad: str,
        descripcion: str, ruta_afectada: str, alcance: str,
        *, id_imagen: str | None = None, id_paciente: str | None = None,
    ) -> None:
        incidencias.append({
            "id_imagen": id_imagen, "id_paciente": id_paciente,
            "ruta_imagen": ruta_afectada if alcance == "imagen" else None,
            "ruta_afectada": ruta_afectada, "alcance": alcance,
            "categoria": categoria, "codigo_incidencia": codigo,
            "severidad": severidad, "descripcion": descripcion,
            "requiere_revision": severidad in ("advertencia", "critica"),
        })

    def _datosImagen(self, ruta: Path, incidencias: list[dict], fila: dict) -> None:
        """Comprueba tamaño, decodificación, formato y hash de una imagen."""
        relativa = fila["ruta_imagen"]

        def incidencia(codigo: str, severidad: str, descripcion: str) -> None:
            self._anadirIncidencia(incidencias, "archivos", codigo, severidad,
                                   descripcion, relativa, "imagen",
                                   id_imagen=fila["id_imagen"], id_paciente=fila["id_paciente"])

        try:
            fila["tamano_bytes"] = ruta.stat().st_size
            if fila["tamano_bytes"] == 0:
                incidencia("archivo_vacio", "critica", "El archivo está vacío")
                return
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(ruta) as imagen:
                    fila["ancho"], fila["alto"] = imagen.size
                    fila["formato"] = imagen.format
                    fila["modo_color"] = imagen.mode
                    imagen.load()  # Fuerza la decodificación completa, no solo la cabecera.
                    fila["imagen_legible"] = True
                    esperado = FORMATOS_POR_EXTENSION.get(ruta.suffix.lower())
                    if esperado and imagen.format != esperado:
                        incidencia("formato_extension_inconsistente", "advertencia",
                                   f"Extensión '{ruta.suffix}' con contenido '{imagen.format}'")
                    if self.parametros.comprobar_calidad_visual:
                        self._auditarCalidadVisual(imagen, fila, incidencias)
        except (
            OSError, ValueError, UnidentifiedImageError,
            Image.DecompressionBombWarning, Image.DecompressionBombError,
        ) as exc:
            incidencia("imagen_corrupta", "critica", f"No se puede descodificar: {type(exc).__name__}: {exc}")

        if self.parametros.comprobar_duplicados_exactos:
            try:
                fila["sha256"] = sha256Recurso(ruta)
            except (OSError, ValueError) as exc:
                incidencia("archivo_inaccesible", "critica", f"No se puede calcular SHA-256: {exc}")

    def _auditarCalidadVisual(self, imagen: Image.Image, fila: dict, incidencias: list[dict]) -> None:
        """Indicadores heurísticos opcionales; NO equivalen a calidad clínica."""
        luminancia = imagen.convert("L")
        luminancia.thumbnail((512, 512))
        valores = np.asarray(luminancia, dtype=np.float32)
        media = float(valores.mean())
        fila["brillo_medio"] = round(media, 3)
        relativa = fila["ruta_imagen"]

        def advertencia(codigo: str, descripcion: str) -> None:
            self._anadirIncidencia(
                incidencias, "calidad_visual", codigo, "advertencia",
                descripcion + " (umbral heurístico, requiere revisión humana)",
                relativa, "imagen", id_imagen=fila["id_imagen"], id_paciente=fila["id_paciente"],
            )

        if min(imagen.size) < RESOLUCION_MINIMA_VISUAL:
            advertencia("resolucion_baja", f"Dimensiones {imagen.width}x{imagen.height}")
        if media < LUMINANCIA_MINIMA_VISUAL or media > LUMINANCIA_MAXIMA_VISUAL:
            advertencia("exposicion_sospechosa", f"Luminancia media {media:.1f}")

        if min(valores.shape) >= 3:
            laplaciano = (-4 * valores[1:-1, 1:-1] + valores[:-2, 1:-1]
                          + valores[2:, 1:-1] + valores[1:-1, :-2] + valores[1:-1, 2:])
            varianza = float(laplaciano.var())
            fila["varianza_laplaciano"] = round(varianza, 3)
            if varianza < VARIANZA_LAPLACIANA_MINIMA:
                advertencia("posible_desenfoque", f"Varianza del Laplaciano {varianza:.1f}")

    def _auditarImagenes(self, ruta_dataset: Path, rutas: list[Path], incidencias: list[dict]) -> tuple[list[dict], int]:
        filas: list[dict] = []
        imagenes_por_id: dict[tuple[str, str], list[int]] = defaultdict(list)
        imagenes_por_hash: dict[str, list[int]] = defaultdict(list)

        for ruta in sorted(rutas, key=lambda p: p.relative_to(ruta_dataset).as_posix()):
            relativa = ruta.relative_to(ruta_dataset)
            partes = relativa.parts
            id_paciente = partes[2] if len(partes) == 4 else None
            id_imagen = (f"{id_paciente}/{ruta.stem}" if id_paciente is not None
                         else relativa.with_suffix("").as_posix())
            fila = {
                "id_imagen": id_imagen, "id_paciente": id_paciente,
                "diagnostico1": partes[0] if len(partes) == 4 else None,
                "diagnostico2": partes[1] if len(partes) == 4 else None,
                "ruta_imagen": relativa.as_posix(), "ancho": None, "alto": None,
                "formato": None, "modo_color": None, "tamano_bytes": None,
                "sha256": None, "imagen_legible": False,
                "duplicado_exacto": False, "brillo_medio": None,
                "varianza_laplaciano": None, "numero_incidencias": 0,
                "requiere_revision": False,
            }
            self._datosImagen(ruta, incidencias, fila)
            indice = len(filas)
            filas.append(fila)
            if id_paciente is not None:
                imagenes_por_id[(id_paciente.casefold(), ruta.stem.casefold())].append(indice)
            if fila["sha256"] is not None:
                imagenes_por_hash[fila["sha256"]].append(indice)

        # Mismo nombre base con varias extensiones o carpetas para un paciente.
        for indices in imagenes_por_id.values():
            if len(indices) > 1:
                for indice in indices:
                    fila = filas[indice]
                    self._anadirIncidencia(
                        incidencias, "identificadores", "id_imagen_duplicado", "critica",
                        f"ID de imagen repetido dentro del paciente: {fila['id_imagen']}",
                        fila["ruta_imagen"], "imagen", id_imagen=fila["id_imagen"],
                        id_paciente=fila["id_paciente"],
                    )

        grupos_duplicados = 0
        for indices in imagenes_por_hash.values():
            if len(indices) < 2:
                continue
            grupos_duplicados += 1
            pacientes = {filas[indice]["id_paciente"] for indice in indices}
            diagnosticos = {(filas[indice]["diagnostico1"], filas[indice]["diagnostico2"])
                            for indice in indices}
            codigo = ("duplicado_entre_pacientes" if len(pacientes) > 1
                      else "duplicado_mismo_paciente")
            severidad = "critica" if len(pacientes) > 1 else "advertencia"
            for indice in indices:
                fila = filas[indice]
                fila["duplicado_exacto"] = True
                self._anadirIncidencia(
                    incidencias, "duplicados", codigo, severidad,
                    f"Contenido idéntico en {len(indices)} imágenes",
                    fila["ruta_imagen"], "imagen", id_imagen=fila["id_imagen"],
                    id_paciente=fila["id_paciente"],
                )
                if len(diagnosticos) > 1:
                    self._anadirIncidencia(
                        incidencias, "duplicados", "duplicado_diagnosticos_diferentes", "critica",
                        "El mismo contenido aparece con etiquetas diferentes",
                        fila["ruta_imagen"], "imagen", id_imagen=fila["id_imagen"],
                        id_paciente=fila["id_paciente"],
                    )
        return filas, grupos_duplicados

    # =========================
    # 3. RESUMEN Y PERSISTENCIA
    # =========================

    @staticmethod
    def _asignarIncidencias(filas: list[dict], incidencias: list[dict]) -> None:
        """Las incidencias de carpeta afectan también a sus imágenes descendientes."""
        directas: dict[str, list[dict]] = defaultdict(list)
        heredadas: dict[str, list[dict]] = defaultdict(list)
        for incidencia in incidencias:
            if incidencia["alcance"] == "imagen":
                directas[incidencia["ruta_afectada"]].append(incidencia)
            else:
                heredadas[incidencia["ruta_afectada"]].append(incidencia)
        for fila in filas:
            ruta = Path(fila["ruta_imagen"])
            asociadas = list(directas[fila["ruta_imagen"]]) + heredadas.get(".", [])
            for padre in ruta.parents:
                asociadas.extend(heredadas.get(padre.as_posix(), []))
            fila["numero_incidencias"] = len(asociadas)
            fila["requiere_revision"] = any(i["requiere_revision"] for i in asociadas)

    def _crearResumen(self, filas: list[dict], incidencias: list[dict], grupos_duplicados: int, total_pacientes: int) -> ResumenAuditoriaCalidad:
        por_severidad = Counter(i["severidad"] for i in incidencias)
        por_codigo = Counter(i["codigo_incidencia"] for i in incidencias)
        por_categoria = Counter(i["categoria"] for i in incidencias)
        if por_severidad["critica"]:
            estado = "no_apto"
        elif por_severidad["advertencia"]:
            estado = "requiere_revision"
        else:
            estado = "apto"

        imagenes_d1 = Counter(fila["diagnostico1"] for fila in filas if fila["diagnostico1"] is not None)
        imagenes_d2 = Counter(fila["diagnostico2"] for fila in filas if fila["diagnostico2"] is not None)
        pacientes_d1: dict[str, set[str]] = defaultdict(set)
        pacientes_d2: dict[str, set[str]] = defaultdict(set)
        img_por_paciente = Counter(fila["id_paciente"] for fila in filas if fila["id_paciente"] is not None)
        for fila in filas:
            if fila["id_paciente"] is not None:
                if fila["diagnostico1"] is not None:
                    pacientes_d1[fila["diagnostico1"]].add(fila["id_paciente"])
                if fila["diagnostico2"] is not None:
                    pacientes_d2[fila["diagnostico2"]].add(fila["id_paciente"])
        cantidades = list(img_por_paciente.values())
        resumen_cantidades = ({
            "minimo": float(min(cantidades)), "maximo": float(max(cantidades)),
            "media": float(np.mean(cantidades)), "mediana": float(np.median(cantidades)),
            "desviacion_estandar": float(np.std(cantidades)),
        } if cantidades else {clave: 0.0 for clave in (
            "minimo", "maximo", "media", "mediana", "desviacion_estandar"
        )})

        return ResumenAuditoriaCalidad(
            estado_calidad=estado,
            total_imagenes=len(filas), total_pacientes=total_pacientes,
            imagenes_legibles=sum(bool(fila["imagen_legible"]) for fila in filas),
            imagenes_requieren_revision=sum(bool(fila["requiere_revision"]) for fila in filas),
            porcentaje_imagenes_requieren_revision=(
                100 * sum(bool(fila["requiere_revision"]) for fila in filas) / len(filas)
                if filas else 0.0
            ),
            incidencias_totales=len(incidencias),
            incidencias_por_severidad={k: por_severidad[k] for k in ("informativa", "advertencia", "critica")},
            incidencias_por_categoria=dict(sorted(por_categoria.items())),
            incidencias_por_codigo=dict(sorted(por_codigo.items())),
            imagenes_por_diagnostico_1=dict(sorted(imagenes_d1.items())),
            imagenes_por_diagnostico_2=dict(sorted(imagenes_d2.items())),
            imagenes_por_formato=dict(sorted(Counter(
                fila["formato"] for fila in filas if fila["formato"] is not None
            ).items())),
            pacientes_por_diagnostico_1={k: len(v) for k, v in sorted(pacientes_d1.items())},
            pacientes_por_diagnostico_2={k: len(v) for k, v in sorted(pacientes_d2.items())},
            imagenes_por_paciente=resumen_cantidades,
            grupos_duplicados_exactos=grupos_duplicados,
            comprobaciones={
                "estructura": True, "identificadores": True, "diagnosticos": True,
                "decodificacion": True,
                "duplicados_exactos": self.parametros.comprobar_duplicados_exactos,
                "calidad_visual": self.parametros.comprobar_calidad_visual,
            },
        )

    def ejecutar(self, contexto: ContextoExperimento) -> ResultadosAuditoriaCalidad:
        inicio = time.perf_counter()
        ruta_dataset = Path(contexto.ruta_dataset).expanduser().resolve()
        if not ruta_dataset.is_dir():
            raise NotADirectoryError(f"El dataset no es un directorio: {ruta_dataset}")

        incidencias: list[dict] = []
        rutas_imagenes, ubicaciones_pacientes = self._auditarEstructura(ruta_dataset, incidencias)
        filas, grupos_duplicados = self._auditarImagenes(ruta_dataset, rutas_imagenes, incidencias)
        self._asignarIncidencias(filas, incidencias)
        resumen = self._crearResumen(filas, incidencias, grupos_duplicados, len(ubicaciones_pacientes))

        directorio = Path(contexto.directorio).resolve()
        directorio.mkdir(parents=True, exist_ok=True)
        rutas = {
            "inventario_auditado": directorio / "inventario_auditado.csv",
            "incidencias_calidad": directorio / "incidencias_calidad.csv",
            "resumen_auditoria": directorio / "resumen_auditoria.json",
        }
        guardarCSV(pd.DataFrame(filas, columns=COLUMNAS_INVENTARIO), rutas["inventario_auditado"])
        guardarCSV(pd.DataFrame(incidencias, columns=COLUMNAS_INCIDENCIAS), rutas["incidencias_calidad"])
        guardarJSON(resumen, rutas["resumen_auditoria"])

        artefactos = {
            clave: Artefacto(
                tipo="json" if clave == "resumen_auditoria" else "csv",
                ruta=ruta,
                metadata={"sha256": sha256Recurso(ruta)},
            )
            for clave, ruta in rutas.items()
        }
        print(
            f"[Auditoría] {resumen.total_imagenes} imágenes, {resumen.total_pacientes} pacientes, "
            f"{resumen.incidencias_totales} incidencias. Calidad: {resumen.estado_calidad}",
            flush=True,
        )
        return ResultadosAuditoriaCalidad(
            duracion=time.perf_counter() - inicio,
            artefactos=artefactos,
        )
