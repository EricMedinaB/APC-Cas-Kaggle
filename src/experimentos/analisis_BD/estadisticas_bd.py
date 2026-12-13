"""
Created on 26/11/2026
@author: Eric Medina

Estadísticas descriptivas de imágenes y pacientes a partir de un artefacto NPZ.
"""

from __future__ import annotations

import json
import time
from bisect import bisect_right
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from textwrap import fill

import numpy as np
import pandas as pd

from models.mod_artefactos import Artefacto, ErrorArtefacto, EspecificacionArtefacto
from models.mod_experimentos import ParametrosEstadisticasBD
from models.mod_resultados import ResultadosEstadisticasBD
from src.experimentos.contexto_experimento import ContextoExperimento
from src.experimentos.experimento_base import ExperimentoBase
from src.utils.archivos import guardarTexto
from src.utils.utils_dataset import (
    CAMPOS_NPZ, CATEGORIAS_PELO_AFRO, FOTOTIPOS, MARCADORES_AUSENCIA, SEXOS, edadPorPaciente,
    interpretarFecha as _interpretarFecha, normalizarPeloAfro,
)


# ============================
# CONTRATO DE ENTRADA Y SALIDA
# ============================

SALIDAS_POR_BLOQUE = {
    "calcular_estadisticas_generales": ("generales", "estadisticas_generales"),
    "calcular_distribuciones_diagnosticos": ("diagnosticos", "distribuciones_diagnosticos"),
    "calcular_estadisticas_demograficas": ("demograficas", "estadisticas_demograficas"),
    "calcular_estadisticas_centros_dispositivos": ("centros_dispositivos", "estadisticas_centros_dispositivos"),
    "calcular_estadisticas_temporales": ("temporales", "estadisticas_temporales"),
    "calcular_completitud_metadatos": ("completitud_metadatos", "completitud_metadatos"),
}
UNIDADES = {"imagen": "Imágenes", "paciente": "Pacientes"}
CATEGORIAS_DEMOGRAFICAS = {"sexo": tuple(sorted(SEXOS)), "fototipo": FOTOTIPOS, "pelo_afro": CATEGORIAS_PELO_AFRO}
ANCHO_ETIQUETA = 42
ALTO_MAXIMO_DISTRIBUCION = 14
INDICADORES_HISTORICOS_SEXO = {
    "Pacientes sin sexo registrado": "Pacientes sin dato de sexo registrado",
    "Pacientes con sexo contradictorio": "Pacientes con valores contradictorios de sexo",
}
TITULOS_BLOQUES = {
    "generales": "Resumen de imágenes y pacientes",
    "diagnosticos": "Cobertura y multiplicidad de diagnósticos",
    "demograficas": "Disponibilidad y consistencia de edad y sexo",
    "centros_dispositivos": "Cobertura de centros y dispositivos",
    "temporales": "Disponibilidad y multiplicidad de fechas",
    "completitud_metadatos": "Variación de metadatos por paciente",
}
TITULOS_DISTRIBUCIONES = {
    "imagenes_por_paciente": "Número de imágenes por paciente",
    "frecuencia_por_paciente": "Pacientes con una o varias imágenes",
    "diagnostico1": "Diagnóstico 1",
    "diagnostico2": "Diagnóstico 2",
    "combinaciones_diagnosticos": "Combinaciones de diagnósticos",
    "edad_cumplida": "Distribución de edad en años cumplidos",
    "intervalos_edad": "Distribución de edad por intervalos",
    "sexo": "Distribución del sexo registrado",
    "fototipo": "Distribución de fototipos",
    "pelo_afro": "Distribución de pelo afro",
    "centro": "Distribución por centro",
    "dispositivo": "Distribución por dispositivo",
    "periodo": "Adquisiciones por periodo",
}


# =================
# PREPARAR LOS DATOS
# =================

def _cargarDataset(ruta: Path) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Valida los tipos del NPZ y conserva el texto de las categorías presentes."""
    contenido = np.load(ruta, allow_pickle=False)
    if isinstance(contenido, np.ndarray):
        raise ValueError("dataset_npz debe ser un archivo NPZ")

    columnas = {}
    invalidos = {}
    with contenido as npz:
        faltantes = sorted(set(CAMPOS_NPZ) - set(npz.files))
        if faltantes:
            raise ValueError(f"Faltan arrays en dataset_npz: {', '.join(faltantes)}")
        if len(set(npz.files)) != len(npz.files):
            raise ValueError("dataset_npz contiene nombres de arrays duplicados")

        longitud = None
        for campo in CAMPOS_NPZ:
            try:
                array = npz[campo]
            except ValueError as exc:
                raise ValueError(f"No se puede cargar el array '{campo}': {exc}") from exc
            if array.ndim != 1:
                raise ValueError(f"El array '{campo}' debe ser unidimensional")
            if longitud is None:
                longitud = len(array)
            elif len(array) != longitud:
                raise ValueError(f"El array '{campo}' tiene {len(array)} filas, se esperaban {longitud}")

            clase = array.dtype.kind
            tipos = "US"
            if campo == "fecha_imagen":
                tipos = "USM"
            elif campo in ("edad", "fototipo"):
                tipos = "USiuf"
            if clase not in tipos:
                raise ValueError(f"Tipo no admitido para '{campo}': {array.dtype}")

            try:
                texto = np.char.decode(array, "utf-8") if clase == "S" else array.astype(str)
            except UnicodeDecodeError as exc:
                raise ValueError(f"El array '{campo}' contiene cadenas que no son UTF-8") from exc
            valores = pd.Series(texto, dtype="string")
            if campo == "fototipo":
                columnas[campo] = valores
                continue
            recortados = valores.str.strip()
            ausentes = recortados.str.casefold().isin(MARCADORES_AUSENCIA)
            # El recorte facilita la lectura de edades y fechas. Las categorías
            # e identificadores presentes se cuentan por su valor literal.
            if campo in ("edad", "fecha_imagen"):
                valores = recortados
            valores = valores.mask(ausentes)
            if clase == "f":
                invalidos[campo] = pd.Series(np.isinf(array), index=valores.index)
                valores = valores.mask(invalidos[campo])
            columnas[campo] = valores

    return pd.DataFrame(columnas), invalidos


def _validarMetadato(
    datos: pd.DataFrame, invalidos: dict[str, pd.Series], campo: str, valores: pd.Series
) -> None:
    mascara = datos[campo].notna() & valores.isna()
    if campo in invalidos:
        mascara |= invalidos[campo]
    invalidos[campo] = mascara
    datos[campo] = valores


def _contarEstado(datos: pd.DataFrame, invalidos: dict[str, pd.Series], campo: str) -> dict:
    presentes = int(datos[campo].count())
    numero_invalidos = int(invalidos[campo].sum()) if campo in invalidos else 0
    return {
        "presentes": presentes,
        "ausentes": len(datos) - presentes - numero_invalidos,
        "invalidos": numero_invalidos,
    }


# =========================
# OPERACIONES DE RECUENTO
# =========================

def _porcentaje(recuento: int, total: int) -> float | None:
    return 100 * recuento / total if total else None


def _filasDistribucion(recuentos, total: int) -> list[dict]:
    return [
        {"categoria": str(categoria), "recuento": int(numero), "porcentaje": _porcentaje(int(numero), total)}
        for categoria, numero in recuentos.items()
    ]


def _porCategoria(datos: pd.DataFrame, campo: str, total_pacientes: int) -> dict:
    por_imagen = datos[campo].value_counts(sort=False).sort_index()
    por_paciente = datos.groupby(campo, sort=False)["id_paciente"].nunique()
    por_paciente = por_paciente.reindex(por_imagen.index, fill_value=0)
    return {
        "imagen": _filasDistribucion(por_imagen, len(datos)),
        "paciente": _filasDistribucion(por_paciente, total_pacientes),
    }


def _pacientesConMultiples(datos: pd.DataFrame, campo: str) -> pd.Index:
    recuentos = datos.groupby("id_paciente", sort=False)[campo].nunique()
    return recuentos.index[recuentos.gt(1)]


def _pacientesConMultiplesDiagnosticos(datos: pd.DataFrame) -> int:
    pacientes_d1 = _pacientesConMultiples(datos, "diagnostico1")
    pacientes_d2 = _pacientesConMultiples(datos, "diagnostico2")
    return len(pacientes_d1.union(pacientes_d2, sort=False))


def _resumenNumerico(
    valores: pd.Series, variable: str, unidad_medida: str, unidad_analisis: str,
    percentiles: tuple[int, ...],
) -> dict:
    numero = len(valores)
    resumen = {
        "variable": variable,
        "unidad_analisis": unidad_analisis,
        "unidad_medida": unidad_medida,
        "observaciones_validas": numero,
    }
    for campo in ("media", "mediana", "desviacion_tipica", "minimo", "maximo"):
        resumen[campo] = None
    resumen.update({f"p{p}": None for p in percentiles})
    if numero:
        # La ordenación fija también el orden de las operaciones en coma flotante.
        serie = valores.sort_values()
        resumen.update(
            media=float(serie.mean()),
            mediana=float(serie.median()),
            desviacion_tipica=float(serie.std(ddof=1)) if numero > 1 else None,
            minimo=float(serie.iloc[0]),
            maximo=float(serie.iloc[-1]),
        )
        cuantiles = serie.quantile([p / 100 for p in percentiles])
        resumen.update({f"p{p}": float(valor) for p, valor in zip(percentiles, cuantiles)})
    return resumen

# Implementacion de la clase

class ExperimentoEstadisticasBD(ExperimentoBase):
    """Describe el conjunto recibido, con una fila del NPZ por imagen.

    Usa un directorio nuevo en cada ejecución manual. Un directorio reutilizado
    puede conservar JSON y gráficos de ejecuciones anteriores.
    """

    def __init__(self, parametros: ParametrosEstadisticasBD) -> None:
        if not isinstance(parametros, ParametrosEstadisticasBD):
            raise TypeError("Se requieren ParametrosEstadisticasBD")
        super().__init__(parametros)
        self.parametros: ParametrosEstadisticasBD = parametros

    def obtenerSalidasPrevistas(self) -> dict[str, EspecificacionArtefacto]:
        return {clave: EspecificacionArtefacto(tipo="json") for clave in self._salidasActivas()}

    def _salidasActivas(self) -> dict[str, str | None]:
        salidas = {
            clave: bloque
            for parametro, (bloque, clave) in SALIDAS_POR_BLOQUE.items()
            if getattr(self.parametros, parametro)
        }
        # El resumen se escribe al final para enumerar los JSON guardados.
        salidas["resumen_estadisticas"] = None
        return salidas

    # ============================
    # ESTADÍSTICAS DESCRIPTIVAS
    # ============================

    def _calcularGenerales(self, datos: pd.DataFrame, total_pacientes: int) -> dict:
        por_paciente = datos["id_paciente"].value_counts(sort=False)
        una_imagen = int(por_paciente.eq(1).sum())
        return {
            "criterio": "Una fila por imagen. Los análisis por paciente requieren un identificador presente.",
            "indicadores": {
                "Total de imágenes": len(datos),
                "Total de pacientes identificados": total_pacientes,
                "Imágenes sin identificador de paciente": len(datos) - int(por_paciente.sum()),
            },
            "distribuciones": {
                "imagenes_por_paciente": {
                    "paciente": _filasDistribucion(por_paciente.value_counts().sort_index(), total_pacientes),
                },
                "frecuencia_por_paciente": {
                    "paciente": _filasDistribucion(
                        {"Una imagen": una_imagen, "Varias imágenes": total_pacientes - una_imagen},
                        total_pacientes,
                    ),
                },
            },
            "estadisticas_numericas": [
                _resumenNumerico(por_paciente, "imagenes_por_paciente", "imágenes", "paciente", (25, 75, 90, 95)),
            ],
        }

    def _calcularDiagnosticos(self, datos: pd.DataFrame, total_pacientes: int) -> dict:
        distribuciones = {}
        indicadores = {
            "Pacientes con múltiples diagnósticos": _pacientesConMultiplesDiagnosticos(datos),
        }
        desbalance = []

        completos = datos[["id_paciente", "diagnostico1", "diagnostico2"]].dropna(
            subset=["diagnostico1", "diagnostico2"]
        )
        pares = completos[["diagnostico1", "diagnostico2"]].itertuples(index=False, name=None)
        categorias = [json.dumps(par, ensure_ascii=False) for par in pares]
        combinaciones = pd.DataFrame({"id_paciente": datos["id_paciente"]})
        combinaciones["combinaciones_diagnosticos"] = pd.Series(categorias, index=completos.index, dtype="string")

        for campo, origen in (
            ("diagnostico1", datos), ("diagnostico2", datos), ("combinaciones_diagnosticos", combinaciones),
        ):
            por_unidad = _porCategoria(origen, campo, total_pacientes)
            distribuciones[campo] = por_unidad
            titulo = TITULOS_DISTRIBUCIONES[campo]
            sin_dato = origen[campo].isna()
            indicadores[f"Imágenes sin categoría ({titulo})"] = int(sin_dato.sum())
            pacientes_con_dato = origen.loc[~sin_dato, "id_paciente"].nunique()
            indicadores[f"Pacientes sin categoría ({titulo})"] = total_pacientes - int(pacientes_con_dato)

            for unidad, filas in por_unidad.items():
                observadas = [fila for fila in filas if fila["recuento"] > 0]
                recuentos = [fila["recuento"] for fila in observadas]
                minimo = min(recuentos, default=None)
                maximo = max(recuentos, default=None)
                desbalance.append({
                    "variable": campo,
                    "unidad_analisis": unidad,
                    "minoritarias": [fila for fila in observadas if fila["recuento"] == minimo],
                    "mayoritarias": [fila for fila in observadas if fila["recuento"] == maximo],
                    "ratio_mayor_menor": maximo / minimo if len(observadas) >= 2 else None,
                })

        return {
            "criterio": (
                "Porcentajes sobre todas las imágenes o todos los pacientes identificados. "
                "Cada paciente cuenta una vez por categoría y puede aparecer en varias, "
                "por lo que los porcentajes por paciente pueden superar el 100 % en total. "
                "Las combinaciones requieren ambos diagnósticos en una misma imagen. "
                "Un paciente tiene múltiples diagnósticos cuando varía alguno de los dos campos "
                "entre sus valores disponibles. El desbalance incluye todos los empates en los extremos "
                "y su ratio requiere al menos dos clases observadas."
            ),
            "indicadores": indicadores,
            "distribuciones": distribuciones,
            "desbalance": desbalance,
        }

    def _distribuirEdad(self, edades: pd.Series) -> list[dict]:
        limites = self.parametros.intervalos_edad
        intervalos = [
            f"[{inferior}, {superior}{']' if posicion == len(limites) - 2 else ')'}"
            for posicion, (inferior, superior) in enumerate(zip(limites, limites[1:]))
        ]

        def intervaloEdad(edad: float) -> str:
            if edad < limites[0] or edad > limites[-1]:
                return "Fuera de los intervalos"
            posicion = min(bisect_right(limites, edad) - 1, len(intervalos) - 1)
            return intervalos[posicion]

        recuentos = edades.map(intervaloEdad).value_counts()
        orden = intervalos + ["Fuera de los intervalos"]
        return _filasDistribucion(recuentos.reindex(orden, fill_value=0), len(edades))

    def _resumirCategoriaDemografica(
        self, datos: pd.DataFrame, invalidos: dict[str, pd.Series],
        total_pacientes: int, campo: str, conflictos: pd.Index,
    ) -> tuple[dict, dict, dict]:
        registros = datos[["id_paciente", campo]].dropna().drop_duplicates()
        asignados = registros.loc[~registros["id_paciente"].isin(conflictos), campo]
        incidencias = invalidos[campo]
        con_registro = datos.loc[datos[campo].notna() | incidencias, "id_paciente"].nunique()
        estado = _contarEstado(datos, invalidos, campo)
        nombre = campo.replace("_", " ")
        registro = nombre if campo == "fototipo" else f"dato de {nombre}"
        contradiccion = "fototipos contradictorios" if campo == "fototipo" else f"valores contradictorios de {nombre}"
        indicadores = {
            f"Imágenes con {registro} válido": estado["presentes"],
            f"Imágenes con {registro} ausente": estado["ausentes"],
            f"Imágenes con {registro} inválido": estado["invalidos"],
            f"Pacientes con {registro} válido": len(asignados),
            f"Pacientes sin {registro} registrado": total_pacientes - int(con_registro),
            f"Pacientes con {registro} inválido": int(datos.loc[incidencias, "id_paciente"].nunique()),
            f"Pacientes con {contradiccion}": len(conflictos),
        }
        distribuciones = {
            unidad: _filasDistribucion(valores.value_counts().reindex(CATEGORIAS_DEMOGRAFICAS[campo], fill_value=0), total)
            for unidad, valores, total in (
                ("imagen", datos[campo], len(datos)),
                ("paciente", asignados, total_pacientes),
            )
        }
        extremos = {}
        for unidad, filas in distribuciones.items():
            observadas = [fila for fila in filas if fila["recuento"] > 0]
            recuentos = [fila["recuento"] for fila in observadas]
            mayor = max(recuentos, default=0)
            menor = min(recuentos, default=0)
            extremos[unidad] = {
                "mayoritarias": [fila for fila in observadas if fila["recuento"] == mayor] or None,
                "minoritarias": (
                    [fila for fila in observadas if fila["recuento"] == menor] if len(observadas) > 1 else None
                ),
                "ratio_mayor_menor": mayor / menor if len(observadas) > 1 else None,
            }
        return indicadores, distribuciones, extremos

    def _calcularDemografia(
        self, datos: pd.DataFrame, invalidos: dict[str, pd.Series],
        total_pacientes: int, conflictos: dict[str, pd.Index],
    ) -> dict:
        edades_imagenes = datos["edad"].dropna()
        edades_pacientes = edadPorPaciente(datos)
        ids_edades_invalidas = pd.Index(datos.loc[invalidos["edad"], "id_paciente"].dropna().unique())
        pacientes_edad_invalida = len(ids_edades_invalidas.difference(edades_pacientes.index))

        estado_edad = _contarEstado(datos, invalidos, "edad")
        bloque = {
            "criterio": (
                "La edad corresponde al momento de la adquisición y se admite entre 0 y 120 años, inclusive. "
                "Por paciente se toma la edad válida del primer día de adquisición con fecha válida. "
                "En empates o si ninguna edad válida tiene fecha válida, se elige la menor edad válida. "
                "Si no hay edad válida, el paciente cuenta como inválido si tiene algún registro inválido "
                "y como ausente en el resto de casos. Las distribuciones de edad usan las edades válidas "
                "de su unidad de análisis, con años cumplidos y con los intervalos configurados. "
                "Los porcentajes de sexo, fototipo y pelo afro usan todas las imágenes o todos los pacientes identificados. "
                "Por paciente se asigna una categoría si hay un único valor válido en el campo. "
                "Varios valores válidos distintos cuentan como contradicción y excluyen la asignación. "
                "Un paciente sin el campo registrado tiene todos sus valores ausentes. "
                "Los pacientes con algún valor inválido se cuentan una vez como incidencia, que puede "
                "coexistir con una asignación o con una contradicción. Las frecuencias extremas conservan "
                "los empates y se limitan a categorías observadas. La mínima y la razón entre "
                "la frecuencia máxima y la mínima requieren dos o más categorías observadas."
            ),
            "indicadores": {
                "Edades válidas en imágenes": estado_edad["presentes"],
                "Edades ausentes en imágenes": estado_edad["ausentes"],
                "Edades inválidas en imágenes": estado_edad["invalidos"],
                "Pacientes con edad válida": len(edades_pacientes),
                "Pacientes con edad ausente": total_pacientes - len(edades_pacientes) - pacientes_edad_invalida,
                "Pacientes con edad inválida": pacientes_edad_invalida,
            },
            "distribuciones": {
                "edad_cumplida": {
                    unidad: _filasDistribucion(edades.astype(int).value_counts().sort_index(), len(edades))
                    for unidad, edades in (("imagen", edades_imagenes), ("paciente", edades_pacientes))
                },
                "intervalos_edad": {
                    "imagen": self._distribuirEdad(edades_imagenes),
                    "paciente": self._distribuirEdad(edades_pacientes),
                },
            },
            "totales": {"imagen": len(datos), "paciente": total_pacientes},
            "estadisticas_numericas": [
                _resumenNumerico(edades_imagenes, "edad", "años", "imagen", (25, 75)),
                _resumenNumerico(edades_pacientes, "edad", "años", "paciente", (25, 75)),
            ],
        }
        for campo, pacientes_con_conflictos in conflictos.items():
            indicadores, distribuciones, extremos = self._resumirCategoriaDemografica(
                datos, invalidos, total_pacientes, campo, pacientes_con_conflictos,
            )
            bloque["indicadores"].update(indicadores)
            bloque["distribuciones"][campo] = distribuciones
            bloque[f"frecuencias_extremas_{campo}"] = extremos
        indicadores = bloque["indicadores"]
        for anterior, actual in INDICADORES_HISTORICOS_SEXO.items():
            indicadores[anterior] = indicadores[actual]
        return bloque

    def _calcularCentrosDispositivos(
        self, datos: pd.DataFrame, invalidos: dict[str, pd.Series], total_pacientes: int
    ) -> dict:
        centros = _porCategoria(datos, "centro", total_pacientes)
        dispositivos = _porCategoria(datos, "dispositivo", total_pacientes)
        estado_centro = _contarEstado(datos, invalidos, "centro")
        estado_dispositivo = _contarEstado(datos, invalidos, "dispositivo")
        return {
            "criterio": (
                "Cada paciente identificado cuenta una vez por centro y dispositivo. "
                "Los porcentajes usan todas las imágenes o todos los pacientes identificados, "
                "y por paciente pueden sumar más del 100 % por solapamiento."
            ),
            "indicadores": {
                "Centros distintos": len(centros["imagen"]),
                "Dispositivos distintos": len(dispositivos["imagen"]),
                "Pacientes en varios centros": len(_pacientesConMultiples(datos, "centro")),
                "Pacientes con varios dispositivos": len(_pacientesConMultiples(datos, "dispositivo")),
                "Imágenes con centro ausente": estado_centro["ausentes"],
                "Imágenes con dispositivo ausente": estado_dispositivo["ausentes"],
            },
            "distribuciones": {"centro": centros, "dispositivo": dispositivos},
        }

    def _calcularTemporales(
        self, datos: pd.DataFrame, invalidos: dict[str, pd.Series], total_pacientes: int
    ) -> dict:
        fecha = datos["fecha_imagen"]
        fechas_validas = fecha.dropna()
        longitud_periodo = 4 if self.parametros.granularidad_temporal == "anyo" else 7
        grupos = datos[["id_paciente"]].assign(
            periodo=fecha.map(lambda valor: valor.isoformat()[:longitud_periodo], na_action="ignore")
        )
        estado = _contarEstado(datos, invalidos, "fecha_imagen")
        return {
            "criterio": (
                "Se usan fechas ISO completas y el día local de las marcas horarias. "
                "Cada paciente identificado cuenta una vez por periodo. Los porcentajes usan todas las "
                "imágenes o todos los pacientes identificados, con posible solapamiento entre periodos."
            ),
            "granularidad_temporal": self.parametros.granularidad_temporal,
            "primera_fecha": fechas_validas.min().isoformat() if estado["presentes"] else None,
            "ultima_fecha": fechas_validas.max().isoformat() if estado["presentes"] else None,
            "indicadores": {
                "Fechas válidas": estado["presentes"],
                "Fechas ausentes": estado["ausentes"],
                "Fechas inválidas": estado["invalidos"],
                "Pacientes con adquisiciones en varias fechas": len(_pacientesConMultiples(datos, "fecha_imagen")),
            },
            "distribuciones": {"periodo": _porCategoria(grupos, "periodo", total_pacientes)},
        }

    def _calcularCompletitud(
        self, datos: pd.DataFrame, invalidos: dict[str, pd.Series], conflictos: dict[str, pd.Index],
    ) -> dict:
        campos = [{"campo": campo, **_contarEstado(datos, invalidos, campo)} for campo in CAMPOS_NPZ]
        for campo in campos:
            campo.update(
                porcentaje_completitud=_porcentaje(campo["presentes"], len(datos)),
                porcentaje_ausentes=_porcentaje(campo["ausentes"], len(datos)),
                porcentaje_invalidos=_porcentaje(campo["invalidos"], len(datos)),
            )
        return {
            "criterio": (
                "Los valores presentes son los utilizables, los ausentes incluyen los marcadores de ausencia "
                "como NaN y NaT, y los inválidos se registran por separado. La completitud divide los "
                "valores utilizables entre todas las filas. Los recuentos por paciente exigen un identificador. "
                "En sexo, fototipo y pelo afro se consideran múltiples únicamente las categorías válidas distintas."
            ),
            "campos": campos,
            "indicadores": {
                **{
                    f"Pacientes con múltiples valores de {campo.replace('_', ' ')}": len(pacientes)
                    for campo, pacientes in conflictos.items()
                },
                "Pacientes con múltiples diagnósticos": _pacientesConMultiplesDiagnosticos(datos),
                "Pacientes en varios centros": len(_pacientesConMultiples(datos, "centro")),
                "Pacientes con varios dispositivos": len(_pacientesConMultiples(datos, "dispositivo")),
            },
        }

    # ======================
    # EJECUCIÓN Y ARTEFACTOS
    # ======================

    def ejecutar(self, contexto: ContextoExperimento) -> ResultadosEstadisticasBD:
        inicio = time.perf_counter()
        if set(contexto.entradas) != {"dataset_npz"}:
            raise ValueError("Se requiere una única entrada con el alias 'dataset_npz'")
        entrada = contexto.entradas["dataset_npz"]
        if entrada.tipo != "npz":
            raise ValueError(f"Tipo de 'dataset_npz': se esperaba 'npz', se recibió '{entrada.tipo}'")

        datos, invalidos = _cargarDataset(entrada.ruta)
        parametros = self.parametros
        conflictos = {}
        if parametros.calcular_estadisticas_demograficas or parametros.calcular_completitud_metadatos:
            edades = pd.to_numeric(datos["edad"], errors="coerce")
            edades = edades.where(edades.between(0, 120))
            _validarMetadato(datos, invalidos, "edad", edades)
            sexo = datos["sexo"]
            _validarMetadato(datos, invalidos, "sexo", sexo.where(sexo.isin(SEXOS)))
            texto_fototipo = datos["fototipo"].str.strip()
            datos["fototipo"] = texto_fototipo.mask(texto_fototipo.str.casefold().isin(MARCADORES_AUSENCIA))
            # Reconoce enteros y decimales con fracción nula sin redondear.
            fototipos = datos["fototipo"].str.extract(r"\A([1-6])(?:\.0+)?\Z", expand=False)
            _validarMetadato(datos, invalidos, "fototipo", fototipos)
            pelo_afro = datos["pelo_afro"].map(normalizarPeloAfro, na_action="ignore")
            _validarMetadato(datos, invalidos, "pelo_afro", pelo_afro)
            conflictos = {campo: _pacientesConMultiples(datos, campo) for campo in CATEGORIAS_DEMOGRAFICAS}
        if (
            parametros.calcular_estadisticas_temporales
            or parametros.calcular_estadisticas_demograficas
            or parametros.calcular_completitud_metadatos
        ):
            fechas = {valor: _interpretarFecha(valor) for valor in datos["fecha_imagen"].dropna().unique()}
            _validarMetadato(datos, invalidos, "fecha_imagen", datos["fecha_imagen"].map(fechas))

        bloques = {}
        # Comparten el denominador de pacientes identificados cuando hay cálculos por paciente.
        calcular_por_paciente = any((
            parametros.calcular_estadisticas_generales,
            parametros.calcular_distribuciones_diagnosticos,
            parametros.calcular_estadisticas_demograficas,
            parametros.calcular_estadisticas_centros_dispositivos,
            parametros.calcular_estadisticas_temporales,
        ))
        total_pacientes = int(datos["id_paciente"].nunique()) if calcular_por_paciente else 0
        if parametros.calcular_estadisticas_generales:
            bloques["generales"] = self._calcularGenerales(datos, total_pacientes)
        if parametros.calcular_distribuciones_diagnosticos:
            bloques["diagnosticos"] = self._calcularDiagnosticos(datos, total_pacientes)
        if parametros.calcular_estadisticas_demograficas:
            bloques["demograficas"] = self._calcularDemografia(datos, invalidos, total_pacientes, conflictos)
        if parametros.calcular_estadisticas_centros_dispositivos:
            bloques["centros_dispositivos"] = self._calcularCentrosDispositivos(datos, invalidos, total_pacientes)
        if parametros.calcular_estadisticas_temporales:
            bloques["temporales"] = self._calcularTemporales(datos, invalidos, total_pacientes)
        if parametros.calcular_completitud_metadatos:
            bloques["completitud_metadatos"] = self._calcularCompletitud(datos, invalidos, conflictos)

        directorio = Path(contexto.directorio).resolve()
        artefactos, fallidos = self._guardarArtefactos(bloques, directorio)
        if parametros.generar_graficos and bloques:
            self._generarGraficos(bloques, directorio / "graficos", contexto.mostrar_imagenes)
        return ResultadosEstadisticasBD(
            duracion=time.perf_counter() - inicio,
            artefactos=artefactos,
            artefactos_fallidos=fallidos,
        )

    def _guardarArtefactos(
        self, bloques: dict, directorio: Path
    ) -> tuple[dict[str, Artefacto], dict[str, ErrorArtefacto]]:
        parametros = self.parametros
        salidas = self._salidasActivas()
        artefactos: dict[str, Artefacto] = {}
        fallidos: dict[str, ErrorArtefacto] = {}
        for clave, bloque in salidas.items():
            if bloque is None:
                contenido = {
                    "nombre_conjunto": parametros.nombre_conjunto,
                    "bloques_activados": [nombre for nombre in salidas.values() if nombre is not None],
                    "bloques_desactivados": [
                        nombre for nombre, salida in SALIDAS_POR_BLOQUE.values() if salida not in salidas
                    ],
                    "configuracion": {
                        "intervalos_edad": parametros.intervalos_edad,
                        "granularidad_temporal": parametros.granularidad_temporal,
                        "generar_graficos": parametros.generar_graficos,
                        "formato_graficos": parametros.formato_graficos,
                    },
                    "artefactos_previstos": list(salidas),
                    "artefactos_disponibles": [*artefactos, clave],
                    "criterio": (
                        "Cada fila del NPZ representa una imagen. Los análisis por paciente requieren "
                        "un identificador presente. Los valores categóricos distintos se cuentan por separado. "
                        "Cada bloque documenta sus criterios de cómputo. Los indicadores no calculables "
                        "se representan con null. Las claves disponibles identifican los JSON guardados en disco."
                    ),
                }
            else:
                contenido = {"nombre_conjunto": parametros.nombre_conjunto, "bloque": bloque, **bloques[bloque]}

            ruta = directorio / f"{clave}.json"
            try:
                texto = json.dumps(contenido, ensure_ascii=False, indent=4, allow_nan=False)
            except (TypeError, ValueError) as exc:
                fallidos[clave] = ErrorArtefacto(
                    tipo="json", error=f"Error de serialización en '{ruta.name}': {type(exc).__name__}: {exc}",
                )
                continue

            try:
                guardarTexto(texto + "\n", ruta)
            except UnicodeEncodeError as exc:
                fallidos[clave] = ErrorArtefacto(
                    tipo="json", error=f"Error de codificación UTF-8 en '{ruta.name}': {exc}",
                )
            except OSError as exc:
                fallidos[clave] = ErrorArtefacto(tipo="json", error=f"{type(exc).__name__}: {exc}")
            else:
                artefactos[clave] = Artefacto(tipo="json", ruta=ruta)
        return artefactos, fallidos

    # ============================
    # FIGURAS DEL EXPERIMENTO
    # ============================

    def _generarGraficos(self, bloques: dict, directorio: Path, mostrar: bool) -> None:
        try:
            import matplotlib.pyplot as plt
        except (ImportError, OSError, RuntimeError) as exc:
            raise RuntimeError(f"No se pudo cargar matplotlib para generar los gráficos: {exc}") from exc

        try:
            directorio.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeError(f"No se pudo preparar el directorio de gráficos '{directorio}': {exc}") from exc
        formato = self.parametros.formato_graficos

        @contextmanager
        def figura(nombre, titulo, alto, columnas=1):
            ruta = directorio / f"{nombre}.{formato}"
            fig = None
            operacion = "preparar"
            try:
                fig = plt.figure(figsize=(8.5 * columnas, alto), layout="constrained")
                ejes = fig.subplots(1, columnas, squeeze=False)
                fig.suptitle(titulo)
                operacion = "dibujar"
                yield ejes[0]
                operacion = "guardar"
                opciones = {"metadata": {"Date": None}} if formato == "svg" else {}
                fig.savefig(ruta, dpi=140, **opciones)
                if mostrar:
                    operacion = "mostrar"
                    plt.show(block=True)
            except Exception as exc:
                raise RuntimeError(f"No se pudo {operacion} la figura '{ruta.name}': {exc}") from exc
            finally:
                if fig is not None:
                    plt.close(fig)

        with plt.rc_context({"svg.hashsalt": "estadisticas_bd", "text.parse_math": False}):
            for nombre, bloque in bloques.items():
                for variable, por_unidad in bloque.get("distribuciones", {}).items():
                    if not any(fila["recuento"] > 0 for filas in por_unidad.values() for fila in filas):
                        continue
                    titulo = TITULOS_DISTRIBUCIONES[variable]
                    if variable == "periodo":
                        periodo = "año" if bloque["granularidad_temporal"] == "anyo" else "mes"
                        titulo = f"Adquisiciones por {periodo}"
                    nombre_figura = f"{nombre}_{variable}"
                    if variable == "edad_cumplida":
                        with figura(nombre_figura, titulo, 4.3, 2) as ejes:
                            self._graficarEdades(ejes, por_unidad)
                    elif variable == "imagenes_por_paciente":
                        with figura(nombre_figura, titulo, 4.6) as (eje,):
                            self._graficarImagenesPorPaciente(eje, por_unidad["paciente"])
                    else:
                        if variable in CATEGORIAS_DEMOGRAFICAS:
                            extremos = bloque[f"frecuencias_extremas_{variable}"]
                        else:
                            extremos = {
                                fila["unidad_analisis"]: fila for fila in bloque.get("desbalance", [])
                                if fila["variable"] == variable
                            }
                        self._graficarDistribucion(figura, nombre_figura, titulo, por_unidad, extremos)

                for estadistico in bloque.get("estadisticas_numericas", []):
                    if not estadistico["observaciones_validas"]:
                        continue
                    unidad = estadistico["unidad_analisis"]
                    variable = estadistico["variable"]
                    titulo = f"Estadísticos de {variable.replace('_', ' ')}"
                    if variable == "edad":
                        titulo = "Estadísticos de edad"
                    with figura(f"{nombre}_estadisticos_{unidad}", titulo, 5) as (eje,):
                        self._graficarEstadisticos(eje, estadistico)

                indicadores = bloque["indicadores"]
                if nombre == "demograficas":
                    for campo in CATEGORIAS_DEMOGRAFICAS:
                        etiqueta_campo = campo.replace("_", " ")
                        calidad = {
                            etiqueta: valor for etiqueta, valor in indicadores.items()
                            if etiqueta_campo in etiqueta and etiqueta not in INDICADORES_HISTORICOS_SEXO
                        }
                        indicadores = {etiqueta: valor for etiqueta, valor in indicadores.items() if etiqueta not in calidad}
                        titulo = f"Disponibilidad y consistencia del {etiqueta_campo}"
                        with figura(f"demograficas_calidad_{campo}", titulo, 4.6, 2) as ejes:
                            for eje, unidad in zip(ejes, UNIDADES.values()):
                                eje.set_title(unidad)
                                recuentos = {
                                    etiqueta: valor for etiqueta, valor in calidad.items() if etiqueta.startswith(unidad)
                                }
                                _dibujarRecuentos(eje, list(recuentos), list(recuentos.values()), unidad=unidad)
                with figura(f"{nombre}_indicadores", TITULOS_BLOQUES[nombre], 4.6) as (eje,):
                    _dibujarRecuentos(eje, list(indicadores), list(indicadores.values()))

                if nombre == "diagnosticos" and any(fila["mayoritarias"] for fila in bloque["desbalance"]):
                    with figura("diagnosticos_desbalance", "Desbalance entre clases observadas", 5.6, 2) as ejes:
                        self._graficarDesbalance(ejes, bloque["desbalance"])
                elif nombre == "temporales" and bloque["primera_fecha"] is not None:
                    with figura("temporales_intervalo", "Intervalo de adquisición", 2.5) as (eje,):
                        self._graficarIntervalo(eje, bloque["primera_fecha"], bloque["ultima_fecha"])
                elif nombre == "completitud_metadatos":
                    with figura("completitud_metadatos_campos", "Completitud por campo", 5.8, 2) as ejes:
                        self._graficarCompletitud(ejes, bloque["campos"])

    def _graficarDistribucion(
        self, figura, nombre: str, titulo: str, por_unidad: dict, extremos_por_unidad: dict,
    ) -> None:
        maximos = {unidad: max((fila["recuento"] for fila in filas), default=0) for unidad, filas in por_unidad.items()}
        etiquetas_por_unidad = {}
        for unidad, filas in por_unidad.items():
            if not maximos[unidad]:
                continue
            extremos = extremos_por_unidad.get(unidad, {})
            menores = {fila["categoria"] for fila in extremos.get("minoritarias") or ()}
            mayores = {fila["categoria"] for fila in extremos.get("mayoritarias") or ()}
            etiquetas_por_unidad[unidad] = [
                categoria + (" [mín.]" if categoria in menores else "") + (" [máx.]" if categoria in mayores else "")
                for categoria in (fila["categoria"] for fila in filas)
            ]

        # Cada posición reserva espacio para la etiqueta más alta de sus paneles.
        alturas = [0.0] * max(map(len, etiquetas_por_unidad.values()))
        for etiquetas in etiquetas_por_unidad.values():
            for posicion, etiqueta in enumerate(etiquetas):
                lineas_extra = fill(etiqueta, ANCHO_ETIQUETA).count("\n")
                alturas[posicion] = max(alturas[posicion], 0.39 + 0.19 * lineas_extra)

        paginas = []
        inicio, altura_fila = 0, 0.0
        for posicion, altura in enumerate(alturas):
            mayor_altura = max(altura_fila, altura)
            if posicion > inicio and 1.7 + (posicion - inicio + 1) * mayor_altura > ALTO_MAXIMO_DISTRIBUCION:
                paginas.append((inicio, posicion, 1.7 + (posicion - inicio) * altura_fila))
                inicio, mayor_altura = posicion, altura
            altura_fila = mayor_altura
        paginas.append((inicio, len(alturas), 1.7 + (len(alturas) - inicio) * altura_fila))

        for pagina, (inicio, fin, alto) in enumerate(paginas, start=1):
            sufijo = f"_{pagina}" if len(paginas) > 1 else ""
            titulo_pagina = f"{titulo} ({pagina}/{len(paginas)})" if sufijo else titulo
            alto = max(3, min(ALTO_MAXIMO_DISTRIBUCION, alto))
            with figura(nombre + sufijo, titulo_pagina, alto, len(por_unidad)) as ejes:
                for eje, (unidad, filas) in zip(ejes, por_unidad.items()):
                    eje.set_title(UNIDADES[unidad])
                    if not maximos[unidad]:
                        _sinDatos(eje, f"Sin datos para el análisis por {unidad}")
                        continue
                    filas = filas[inicio:fin]
                    if not filas:
                        _sinDatos(eje, "Sin categorías adicionales en esta página")
                        continue
                    recuentos = [fila["recuento"] for fila in filas]
                    anotaciones = [_etiquetaRecuento(n, fila["porcentaje"]) for n, fila in zip(recuentos, filas)]
                    _dibujarRecuentos(
                        eje, etiquetas_por_unidad[unidad][inicio:fin], recuentos, anotaciones,
                        unidad=UNIDADES[unidad], maximo=maximos[unidad],
                    )

    def _graficarImagenesPorPaciente(self, eje, filas: list[dict]) -> None:
        from matplotlib.ticker import MaxNLocator

        posiciones = [int(fila["categoria"]) for fila in filas]
        recuentos = [fila["recuento"] for fila in filas]
        eje.vlines(posiciones, 0, recuentos, color="#246387")
        eje.scatter(posiciones, recuentos, color="#246387", s=18, zorder=3)
        if len(posiciones) <= 12:
            eje.set_xticks(posiciones)
        else:
            eje.xaxis.set_major_locator(MaxNLocator(nbins=12, integer=True))
        eje.set_ylim(bottom=0)
        eje.set_xlabel("Imágenes por paciente")
        eje.set_ylabel("Pacientes")
        eje.grid(axis="y", alpha=0.2)
        total = sum(recuentos)
        porcentaje = eje.secondary_yaxis("right", functions=(lambda n: n * 100 / total, lambda p: p * total / 100))
        porcentaje.set_ylabel("Porcentaje de pacientes (%)")

    def _graficarEdades(self, ejes, por_unidad: dict) -> None:
        for eje, (unidad, filas) in zip(ejes, por_unidad.items()):
            eje.set_title(UNIDADES[unidad])
            if not filas:
                _sinDatos(eje, "Sin edades válidas")
                continue
            edades = [int(fila["categoria"]) for fila in filas]
            recuentos = [fila["recuento"] for fila in filas]
            eje.bar(edades, recuentos, color="#246387")
            minimo, maximo = min(edades), max(edades)
            paso = max(1, (maximo - minimo) // 10)
            eje.set_xticks(sorted({*range(minimo, maximo + 1, paso), maximo}))
            eje.set_xlabel("Edad (años cumplidos)")
            eje.set_ylabel(UNIDADES[unidad])
            total = sum(recuentos)
            proporciones = eje.secondary_yaxis(
                "right", functions=(lambda n, total=total: 100 * n / total, lambda p, total=total: p * total / 100),
            )
            proporciones.set_ylabel("Porcentaje (%)")

    def _graficarEstadisticos(self, eje, estadistico: dict) -> None:
        etiquetas = {
            "media": "Media", "mediana": "Mediana", "desviacion_tipica": "Desviación típica muestral",
            "minimo": "Mínimo", "maximo": "Máximo", "p25": "P25", "p75": "P75", "p90": "P90", "p95": "P95",
        }
        numero = estadistico["observaciones_validas"]
        eje.set_title(f"{UNIDADES[estadistico['unidad_analisis']]} · {numero} observaciones válidas")
        if not numero:
            _sinDatos(eje, "Sin observaciones válidas para calcular los estadísticos")
            return
        campos = [campo for campo in etiquetas if campo in estadistico]
        valores = [estadistico[campo] for campo in campos]
        posiciones = [i for i, valor in enumerate(valores) if valor is not None]
        eje.scatter([valores[i] for i in posiciones], posiciones, color="#246387", zorder=3)
        eje.set_yticks(range(len(campos)), [etiquetas[campo] for campo in campos])
        eje.invert_yaxis()
        eje.margins(x=0.25)
        eje.set_xlabel(estadistico["unidad_medida"].capitalize())
        for i, valor in enumerate(valores):
            if valor is None:
                eje.text(0.03, i, "No calculable", transform=eje.get_yaxis_transform(), va="center")
            else:
                eje.annotate(f"{valor:.6g}", (valor, i), xytext=(7, 0), textcoords="offset points", va="center")
        eje.grid(axis="x", alpha=0.2)

    def _graficarDesbalance(self, ejes, desbalance: list[dict]) -> None:
        extremos, ratios = ejes
        etiquetas = [
            f"{TITULOS_DISTRIBUCIONES[fila['variable']]} · {UNIDADES[fila['unidad_analisis']]}"
            for fila in desbalance
        ]
        for clave, etiqueta, color, marcador, desplazamiento in (
            ("minoritarias", "Mínimo", "#246387", "o", -0.16),
            ("mayoritarias", "Máximo", "#ae6128", "s", 0.16),
        ):
            for i, fila in enumerate(desbalance):
                if fila[clave]:
                    clase = fila[clave][0]
                    porcentaje = clase["porcentaje"]
                    extremos.scatter(porcentaje, i + desplazamiento, color=color, marker=marcador)
                    extremos.annotate(
                        str(clase["recuento"]), (porcentaje, i + desplazamiento),
                        xytext=(6, 0), textcoords="offset points", va="center", fontsize=8,
                    )
            extremos.scatter([], [], color=color, marker=marcador, label=etiqueta)
        for i, fila in enumerate(desbalance):
            if not fila["minoritarias"]:
                extremos.text(2, i, "Sin clases observadas", va="center")
            ratio = fila["ratio_mayor_menor"]
            if ratio is None:
                ratios.text(0.03, i, "No calculable", transform=ratios.get_yaxis_transform(), va="center")
            else:
                ratios.scatter(ratio, i, color="#246387")
                ratios.annotate(f"{ratio:.6g}", (ratio, i), xytext=(7, 0), textcoords="offset points", va="center")
        extremos.set_xlim(0, 115)
        extremos.set_xticks(range(0, 101, 20))
        extremos.set_xlabel("Porcentaje de la unidad de análisis (%)")
        extremos.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
        ratios.set_xlabel("Ratio de la clase mayoritaria a la minoritaria")
        ratios.margins(x=0.3)
        if all(fila["ratio_mayor_menor"] is None for fila in desbalance):
            ratios.set_xticks([])
        for eje in ejes:
            eje.set_yticks(range(len(etiquetas)), [fill(etiqueta, 40) for etiqueta in etiquetas])
            eje.set_ylim(len(etiquetas) - 0.5, -0.5)
            eje.grid(axis="x", alpha=0.2)

    def _graficarIntervalo(self, eje, primera: str | None, ultima: str | None) -> None:
        if primera is None:
            _sinDatos(eje, "Sin fechas válidas")
            return
        fechas = [date.fromisoformat(fecha) for fecha in sorted({primera, ultima})]
        eje.plot(fechas, [0] * len(fechas), marker="o", color="#246387")
        eje.set_xticks(fechas, [fecha.isoformat() for fecha in fechas])
        eje.set_yticks([])
        eje.set_xlabel("Fecha de adquisición")
        eje.margins(x=0.12)

    def _graficarCompletitud(self, ejes, campos: list[dict]) -> None:
        porcentaje, recuento = ejes
        etiquetas = [fila["campo"] for fila in campos]
        if campos[0]["porcentaje_completitud"] is None:
            _sinDatos(porcentaje, "Sin imágenes para calcular la completitud")
        else:
            valores = [fila["porcentaje_completitud"] for fila in campos]
            _dibujarRecuentos(porcentaje, etiquetas, valores, [f"{p:.2f} %" for p in valores], unidad="Completitud (%)")
            porcentaje.set_xlim(0, 120)
            porcentaje.set_xticks(range(0, 101, 20))

        posiciones = np.arange(len(campos))
        for clave, clave_porcentaje, etiqueta, color, desplazamiento in (
            ("presentes", "porcentaje_completitud", "Presentes", "#246387", -0.24),
            ("ausentes", "porcentaje_ausentes", "Ausentes", "#ae6128", 0),
            ("invalidos", "porcentaje_invalidos", "Inválidos", "#76487d", 0.24),
        ):
            barras = recuento.barh(
                posiciones + desplazamiento, [fila[clave] for fila in campos],
                height=0.22, color=color, label=etiqueta,
            )
            etiquetas_recuento = [_etiquetaRecuento(fila[clave], fila[clave_porcentaje]) for fila in campos]
            recuento.bar_label(barras, labels=etiquetas_recuento, padding=3, fontsize=8)
        recuento.set_yticks(posiciones, etiquetas)
        recuento.invert_yaxis()
        recuento.set_xlabel("Imágenes")
        recuento.margins(x=0.26)
        recuento.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3)


def _etiquetaRecuento(recuento: int, porcentaje: float | None) -> str:
    return str(recuento) if porcentaje is None else f"{recuento} ({porcentaje:.2f} %)"


def _dibujarRecuentos(eje, categorias, valores, anotaciones=None, *, unidad="Recuento", maximo=None) -> None:
    posiciones = range(len(categorias))
    barras = eje.barh(posiciones, valores, color="#246387")
    eje.set_yticks(posiciones, [fill(categoria, ANCHO_ETIQUETA) for categoria in categorias])
    eje.invert_yaxis()
    eje.set_xlim(0, max(1, max(valores) if maximo is None else maximo) * 1.24)
    eje.set_xlabel(unidad)
    eje.set_axisbelow(True)
    eje.grid(axis="x", alpha=0.2)
    eje.bar_label(barras, labels=anotaciones, padding=4, fontsize=9)


def _sinDatos(eje, mensaje: str) -> None:
    eje.text(0.5, 0.5, mensaje, transform=eje.transAxes, ha="center", va="center")
    eje.set_axis_off()
