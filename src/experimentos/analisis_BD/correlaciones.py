"""
Created on 27/11/2026
@author: Eric Medina

Asociaciones bivariantes entre metadatos y diagnósticos de un NPZ canónico.
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from math import ceil, comb, factorial
from pathlib import Path
from textwrap import fill

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats.contingency import expected_freq

from models.mod_artefactos import Artefacto, ErrorArtefacto, EspecificacionArtefacto
from models.mod_experimentos import (
    ATRIBUTOS_CORRELACIONES,
    DIAGNOSTICOS_CORRELACIONES,
    ParametrosCorrelaciones,
    crearMapeoClases,
)
from models.mod_resultados import ResultadosCorrelaciones
from models.modelos import MapeoClases
from src.experimentos.analisis_BD.estadisticas_bd import (
    _porcentaje,
    _resumenNumerico,
)
from src.experimentos.contexto_experimento import ContextoExperimento
from src.experimentos.experimento_base import ExperimentoBase
from src.utils.archivos import guardarTexto
from src.utils.utils_dataset import CATEGORIAS_FIJAS, cargarDataset, leerClasesExperimentales, ordenarClasesDiagnosticas
from src.utils.utils_entrenamiento import obtenerSemillaEfectiva


VARIABLES = ATRIBUTOS_CORRELACIONES + DIAGNOSTICOS_CORRELACIONES
GRUPOS_EDAD_BINARIOS = {"diagnostico1": ("cicatricial", "no_cicatricial"), "pelo_afro": ("true", "false")}
ESTADOS_DATO = ("ausente", "invalido", "ambiguo")
ESTADOS_ANALISIS = ("calculado", "solo_descriptivo", "no_calculable")
CLAVE_RESUMEN = "resumen_correlaciones"
N_PERMUTACIONES = 9999
SEMILLA_PERMUTACIONES = 0
AVISO_CAUSALIDAD = "Las asociaciones bivariantes no implican causalidad."
AVISO_SELECCION = (
    "Excluir pacientes con varios centros o dispositivos puede introducir sesgo de selección."
)
REGLA_EDAD = (
    "Se toma la edad de la fecha válida más temprana entre las observaciones con edad válida. "
    "En caso de empate o de ausencia de fechas válidas se toma la menor edad válida. "
    "Para fechas con hora se conserva el día local."
)


def _prepararPacientes(
    datos: pd.DataFrame, calidad: pd.DataFrame, *, prioridad_clinica: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    identificadas = datos[datos["id_paciente"].notna()]
    por_paciente = identificadas.groupby("id_paciente", sort=True)
    recuentos = por_paciente[list(VARIABLES)].nunique()
    pacientes = por_paciente[list(VARIABLES)].first()
    invalidos = calidad.loc[identificadas.index, list(VARIABLES)].eq("invalido")
    invalidos = invalidos.groupby(identificadas["id_paciente"], sort=True).any()
    estados = pd.DataFrame(
        np.select([recuentos.gt(0), invalidos], ["valido", "invalido"], default="ausente"),
        index=pacientes.index, columns=pacientes.columns,
    )
    edades = identificadas[identificadas["edad"].notna()].sort_values(["fecha_imagen", "edad"])
    pacientes["edad"] = edades.drop_duplicates("id_paciente").set_index("id_paciente")["edad"]
    campos_unicos = ("sexo", "fototipo", "pelo_afro", "centro", "dispositivo", "diagnostico2")
    if prioridad_clinica:
        cicatriciales = identificadas["diagnostico1"].eq("cicatricial").fillna(False)
        pacientes.loc[identificadas.loc[cicatriciales, "id_paciente"].unique(), "diagnostico1"] = "cicatricial"
    else:
        campos_unicos += ("diagnostico1",)
    for campo in campos_unicos:
        ambiguos = recuentos[campo].gt(1)
        estados.loc[ambiguos, campo] = "ambiguo"
        pacientes.loc[ambiguos, campo] = pd.NA
    return pacientes, estados


def _seleccionarPoblacion(datos: pd.DataFrame, calidad: pd.DataFrame, filtros: dict) -> tuple[pd.Series, dict]:
    elegibles = pd.Series(True, index=datos.index)
    motivos = {}
    for campo, categorias in filtros.items():
        coincide = datos[campo].isin(categorias)
        motivos[campo] = {
            **{estado: int(calidad[campo].eq(estado).sum()) for estado in ESTADOS_DATO},
            "fuera_de_categorias": int((~coincide & calidad[campo].eq("valido")).sum()),
        }
        elegibles &= coincide
    return elegibles, motivos


def _tipoVariable(variable: str, clases: MapeoClases) -> str:
    if variable in GRUPOS_EDAD_BINARIOS:
        if variable == "diagnostico1" and len(ordenarClasesDiagnosticas(variable, (), clases.get(variable, {}))) == 1:
            return "nominal"
        return "binaria"
    return {"edad": "cuantitativa", "fototipo": "ordinal"}.get(variable, "nominal")


def _cobertura(calidad: pd.DataFrame, variables: tuple[str, str], validas: int, unidad: str) -> dict:
    motivos = {
        campo: {estado: int(calidad[campo].eq(estado).sum()) for estado in ESTADOS_DATO}
        for campo in variables
    }
    return {
        "unidad_analisis": unidad,
        "observaciones_potenciales": len(calidad),
        "observaciones_validas": validas,
        "observaciones_excluidas": len(calidad) - validas,
        "porcentaje_valido": _porcentaje(validas, len(calidad)),
        "pacientes_ambiguos_excluidos": int(calidad[list(variables)].eq("ambiguo").any(axis=1).sum()),
        "motivos_exclusion": motivos,
    }


def _categorias(valores: pd.Series, filtros: dict, clases: MapeoClases) -> list:
    campo = valores.name
    observadas = set(valores.dropna().tolist())
    solicitadas = filtros.get(campo)
    visibles = observadas | set(solicitadas or ())
    if campo in DIAGNOSTICOS_CORRELACIONES:
        orden = ordenarClasesDiagnosticas(campo, visibles, clases.get(campo, {}))
    else:
        fijas = dict(CATEGORIAS_FIJAS).get(campo)
        orden = list(fijas) if fijas is not None else sorted(visibles)
    return orden if solicitadas is None else [c for c in orden if c in visibles]


def _porcentajesTabla(tabla: np.ndarray, totales: np.ndarray) -> list[list[float | None]]:
    porcentajes = np.divide(100.0 * tabla, totales, out=np.zeros(tabla.shape), where=totales != 0)
    return np.where(totales != 0, porcentajes, None).tolist()


def _describirPareja(
    datos: pd.DataFrame, completas: pd.DataFrame, variables: tuple[str, str], unidad: str, filtros: dict, clases: MapeoClases,
) -> dict:
    a, b = variables
    columnas = _categorias(datos[b], filtros, clases)
    if a == "edad":
        grupos = []
        for categoria in columnas:
            edades = completas.loc[completas[b].eq(categoria), a]
            resumen = _resumenNumerico(edades, a, "años", unidad, (25, 75))
            grupos.append({
                "categoria": categoria, **resumen,
                "distribucion_edad": [
                    {"edad": float(edad), "recuento": int(n)}
                    for edad, n in edades.value_counts().sort_index().items()
                ],
            })
        return {"categorias": columnas, "grupos": grupos}
    filas = _categorias(datos[a], filtros, clases)
    tabla = pd.crosstab(completas[a], completas[b]).reindex(index=filas, columns=columnas, fill_value=0)
    recuentos = tabla.to_numpy(dtype=int)
    por_fila = recuentos.sum(axis=1)
    por_columna = recuentos.sum(axis=0)
    return {
        "categorias_filas": filas, "categorias_columnas": columnas,
        "tabla_contingencia": recuentos.tolist(),
        "totales_fila": por_fila.tolist(), "totales_columna": por_columna.tolist(),
        "porcentajes_fila": _porcentajesTabla(recuentos, por_fila[:, None]),
        "porcentajes_columna": _porcentajesTabla(recuentos, por_columna[None, :]),
        "frecuencias_esperadas": expected_freq(recuentos).tolist() if len(completas) else None,
    }


def _efecto(nombre: str, valor: float, convencion: str) -> dict:
    return {"nombre": nombre, "valor": float(valor), "convencion": convencion}


def _prueba(nombre: str, estadistico: float, p_valor: float, metodo: str) -> dict:
    return {
        "prueba": nombre,
        "estadistico": float(estadistico) if np.isfinite(estadistico) else None,
        "p_valor": float(p_valor) if np.isfinite(p_valor) else None,
        "metodo_valor_p": metodo,
    }


def _analizarCategoricas(descripcion: dict, ordinal: bool, independencia: bool, semilla: int) -> dict:
    """Calcula V de Cramér con el χ² de Pearson sin corrección de continuidad."""
    filas = np.asarray(descripcion["totales_fila"]) > 0
    columnas = np.asarray(descripcion["totales_columna"]) > 0
    if min(filas.sum(), columnas.sum()) < 2:
        return {"motivo": "Una variable tiene una sola categoría observada"}
    tabla = np.asarray(descripcion["tabla_contingencia"])[np.ix_(filas, columnas)]
    esperadas = np.asarray(descripcion["frecuencias_esperadas"])[np.ix_(filas, columnas)]
    n = int(tabla.sum())
    chi2 = ((tabla - esperadas) ** 2 / esperadas).sum()
    binaria = tabla.shape == (2, 2)
    fraccion_adecuada = float(np.mean(esperadas >= 5))
    chi2_apto = fraccion_adecuada == 1 if binaria else esperadas.min() >= 1 and fraccion_adecuada >= 0.8
    resultado = {
        "tamano_efecto": _efecto(
            "V de Cramér", np.sqrt(chi2 / (n * (min(tabla.shape) - 1))),
            "Raíz de χ² de Pearson sin corrección dividido por n × (mínimo de filas y columnas − 1). "
            "Usa solo márgenes observados. Entre 0 y 1, expresa magnitud sin dirección.",
        ),
        "supuestos_comprobados": {
            "dimensiones_con_margen_positivo": list(tabla.shape),
            "frecuencia_esperada_minima": float(esperadas.min()),
            "proporcion_esperadas_al_menos_5": fraccion_adecuada,
            "frecuencias_adecuadas_para_chi2": bool(chi2_apto),
        },
        "advertencias": [],
    }
    if binaria and not ordinal:
        alineadas = (tabla / n)
        determinante = alineadas[0, 0] * alineadas[1, 1] - alineadas[0, 1] * alineadas[1, 0]
        resultado["phi"] = _efecto(
            "Phi", np.copysign(resultado["tamano_efecto"]["valor"], determinante),
            "Positivo cuando predominan las celdas de la diagonal frente a la diagonal inversa "
            "según este orden de categorías. Su magnitud coincide con V de Cramér en 2×2.",
        )
        resultado["phi"]["orden_filas"] = np.asarray(descripcion["categorias_filas"])[filas].tolist()
        resultado["phi"]["orden_columnas"] = np.asarray(descripcion["categorias_columnas"])[columnas].tolist()
    if not chi2_apto and not independencia:
        resultado["motivo"] = "Frecuencias esperadas insuficientes para χ²"
    if not independencia:
        return resultado
    if chi2_apto:
        contraste = stats.chi2_contingency(tabla, correction=False)
        resultado.update(_prueba("χ² de Pearson", contraste.statistic, contraste.pvalue, "asintótico"))
        resultado["grados_libertad"] = int(contraste.dof)
    elif binaria:
        resultado["advertencias"].append("Frecuencias esperadas bajas para χ² de Pearson")
        contraste = stats.fisher_exact(tabla, alternative="two-sided")
        resultado.update(_prueba("Fisher exacta bilateral", contraste.statistic, contraste.pvalue, "exacto"))
        resultado["nombre_estadistico"] = "Razón de momios de la tabla"
        if resultado["estadistico"] is None:
            resultado["advertencias"].append("Razón de momios infinita por una celda con recuento cero")
    else:
        remuestreo = stats.MonteCarloMethod(n_resamples=N_PERMUTACIONES, batch=128, rng=np.random.default_rng(semilla))
        contraste = stats.chi2_contingency(tabla, correction=False, method=remuestreo)
        resultado.update(_prueba(
            "χ² de Pearson por Monte Carlo", contraste.statistic, contraste.pvalue,
            f"Monte Carlo con márgenes fijos, {N_PERMUTACIONES} remuestreos, semilla {semilla}",
        ))
        resultado["advertencias"].append(
            "Frecuencias esperadas bajas. El contraste global por Monte Carlo no garantiza soporte en cada categoría."
        )
    return resultado


def _analizarNumericaCategorica(
    completas: pd.DataFrame, variable: str, independencia: bool, clases: MapeoClases,
) -> dict:
    grupos = {
        categoria: grupo["edad"].sort_values().to_numpy(dtype=float)
        for categoria, grupo in completas.groupby(variable, sort=True)
    }
    if len(grupos) < 2:
        return {"motivo": "Solo hay un grupo con edades válidas"}
    muestras = list(grupos.values())
    edades = np.concatenate(muestras)
    distintos = np.unique(edades).size
    if distintos < 2:
        return {"motivo": "La edad es constante"}
    empates = distintos < len(edades)
    minimo = min(map(len, muestras))
    orden_binario = GRUPOS_EDAD_BINARIOS.get(variable)
    if variable == "diagnostico1":
        mapeo = clases.get(variable, {})
        orden_binario = tuple(mapeo.get(c, c) for c in orden_binario)
    minimo_requerido = 2 if orden_binario else 5
    resultado = {
        "supuestos_comprobados": {
            "grupos_observados": len(grupos), "tamano_grupo_minimo": minimo,
            "minimo_por_grupo_para_inferencia": minimo_requerido, "empates_edad": empates,
        },
        "advertencias": [],
    }
    inferencia = independencia and minimo >= minimo_requerido
    if minimo < minimo_requerido:
        resultado["motivo"] = f"Tamaño de muestra insuficiente: se requieren {minimo_requerido} observaciones por grupo"

    if orden_binario:
        positivo, negativo = orden_binario
        primero, segundo = grupos[positivo], grupos[negativo]
        n1, n2 = len(primero), len(segundo)
        if inferencia:
            metodo = "exact" if not empates and minimo <= 8 else "asymptotic"
            nombre_metodo = "exacto" if metodo == "exact" else "asintótico con corrección por empates"
            if empates and minimo <= 8:
                metodo = stats.PermutationMethod(
                    n_resamples=N_PERMUTACIONES, batch=64, rng=np.random.default_rng(SEMILLA_PERMUTACIONES),
                )
                nombre_metodo = _metodoPermutacion(comb(n1 + n2, n1))
            contraste = stats.mannwhitneyu(primero, segundo, alternative="two-sided", method=metodo)
            u = contraste.statistic
            resultado.update(_prueba("Mann–Whitney U bilateral", u, contraste.pvalue, nombre_metodo))
        else:
            # U del primer grupo a partir de rangos medios, sin evaluar una distribución nula.
            rangos = stats.rankdata(np.concatenate([primero, segundo]))
            u = rangos[:n1].sum() - n1 * (n1 + 1) / 2
        resultado["tamano_efecto"] = _efecto(
            "Biserial por rangos", 2 * u / (n1 * n2) - 1,
            f"2U/(n_{positivo} × n_{negativo}) − 1. Positivo si las edades de {positivo} "
            f"tienden a superar las de {negativo}. Los empates aportan medio punto a U.",
        )
        resultado["advertencias"].append(
            "Mann–Whitney contrasta distribuciones. Una diferencia puede reflejar forma o dispersión."
        )
    else:
        if inferencia:
            contraste = stats.kruskal(*muestras)
            h = contraste.statistic
            resultado.update(_prueba("Kruskal–Wallis", h, contraste.pvalue, "asintótico con corrección por empates"))
        else:
            # H de Kruskal–Wallis con corrección por empates, para el efecto descriptivo.
            rangos = stats.rankdata(edades)
            n = len(rangos)
            cortes = np.cumsum([len(muestra) for muestra in muestras])[:-1]
            suma = sum(len(grupo) * grupo.mean() ** 2 for grupo in np.split(rangos, cortes))
            h = (12 * suma / (n * (n + 1)) - 3 * (n + 1)) / stats.tiecorrect(rangos)
        resultado["tamano_efecto"] = _efecto(
            "Épsilon cuadrado de rangos", np.clip(h / (len(edades) - 1), 0, 1),
            "H de Kruskal–Wallis corregido por empates dividido por n − 1. Entre 0 y 1, "
            "resume la separación de rangos entre grupos sin especificar cuáles difieren.",
        )
        resultado["advertencias"].append("Kruskal–Wallis contrasta las distribuciones de los grupos.")
    return resultado


def _metodoPermutacion(posibilidades: int) -> str:
    if posibilidades <= N_PERMUTACIONES:
        return "permutación exacta"
    return f"{N_PERMUTACIONES} permutaciones, semilla {SEMILLA_PERMUTACIONES}"


def _analizarEdadFototipo(completas: pd.DataFrame, independencia: bool) -> dict:
    ordenadas = completas.sort_values(["edad", "fototipo"])
    edades = ordenadas["edad"].to_numpy(dtype=float)
    fototipos = ordenadas["fototipo"].to_numpy(dtype=int)
    if min(np.unique(edades).size, np.unique(fototipos).size) < 2:
        return {"motivo": "La edad o el fototipo es constante"}

    # La correlación de rangos centrados y normalizados es un producto escalar.
    rangos = stats.rankdata(np.stack([edades, fototipos]), axis=1)
    rangos -= rangos.mean(axis=1, keepdims=True)
    edad_rangos, fototipo_rangos = rangos / np.linalg.norm(rangos, axis=1, keepdims=True)
    rho = np.clip(edad_rangos @ fototipo_rangos, -1, 1)
    _, recuentos = np.unique(fototipos, return_counts=True)
    empates_edad = np.unique(edades).size < len(edades)
    empates_fototipo = bool(recuentos.max() > 1)
    resultado = {
        "tamano_efecto": _efecto(
            "Rho de Spearman", rho,
            "Correlación de rangos medios entre edad y fototipo. Positivo si la edad tiende a "
            "aumentar con el orden del fototipo. El intervalo es de −1 a 1.",
        ),
        "supuestos_comprobados": {
            "empates_edad": empates_edad, "empates_fototipo": empates_fototipo,
            "fototipos_observados": len(recuentos), "tamano_fototipo_minimo": int(recuentos.min()),
        },
        "advertencias": [],
    }
    if empates_edad or empates_fototipo:
        resultado["advertencias"].append("Hay empates en los rangos. Se utilizan rangos medios.")
    if recuentos.min() < 5:
        resultado["advertencias"].append("Al menos un fototipo observado tiene menos de cinco observaciones.")
    n = len(edades)
    if n < 4:
        resultado["motivo"] = "Se requieren al menos cuatro observaciones para el contraste de Spearman"
    elif independencia and n > 500:
        contraste = stats.spearmanr(edades, fototipos)
        resultado.update(_prueba("Spearman bilateral", rho, contraste.pvalue, "asintótico"))
    elif independencia:
        contraste = stats.permutation_test(
            (edad_rangos,), lambda rangos, axis: np.sum(rangos * fototipo_rangos, axis=axis),
            permutation_type="pairings", alternative="two-sided", n_resamples=N_PERMUTACIONES,
            batch=128, rng=np.random.default_rng(SEMILLA_PERMUTACIONES),
        )
        posibilidades = factorial(n) if n <= 7 else N_PERMUTACIONES + 1
        resultado.update(_prueba("Spearman bilateral", rho, contraste.pvalue, _metodoPermutacion(posibilidades)))
    return resultado


class ExperimentoCorrelaciones(ExperimentoBase):
    """Calcula asociaciones por pareja a partir del artefacto dataset_npz."""

    def __init__(self, parametros: ParametrosCorrelaciones) -> None:
        if not isinstance(parametros, ParametrosCorrelaciones):
            raise TypeError("Se requieren ParametrosCorrelaciones")
        super().__init__(parametros)
        self.parametros: ParametrosCorrelaciones = parametros

    def obtenerSalidasPrevistas(self) -> dict[str, EspecificacionArtefacto]:
        claves = [f"{a}_{b}" for a, b in self.parametros.obtenerParesActivos()]
        return {clave: EspecificacionArtefacto(tipo="json") for clave in (*claves, CLAVE_RESUMEN)}

    def _resolverClases(self, entrada: Artefacto, imagenes: pd.DataFrame) -> tuple[MapeoClases, list[str]]:
        parametros = self.parametros
        heredadas = leerClasesExperimentales(entrada.metadata) if parametros.usar_clases_experimentales else {}
        heredadas = {campo: mapeo for campo, mapeo in heredadas.items() if mapeo}
        clases = heredadas | crearMapeoClases(parametros.agrupaciones_clases)
        parametros.validarClasesYFiltros(clases)
        avisos = []
        if parametros.usar_clases_experimentales and not heredadas:
            avisos.append("Se solicitaron clases experimentales heredadas, pero el artefacto dataset_npz no contiene mapeos.")
        for campo, mapeo in clases.items():
            observadas = set(imagenes[campo].dropna())
            if colisiones := (set(mapeo.values()) & observadas) - mapeo.keys():
                raise ValueError(f"{campo}: colisión con etiquetas originales observadas: {sorted(colisiones)}")
            if ausentes := sorted(mapeo.keys() - observadas):
                avisos.append(f"{campo}: etiquetas de agrupación sin observaciones en el NPZ: {', '.join(ausentes)}.")
        return clases, avisos

    def ejecutar(self, contexto: ContextoExperimento) -> ResultadosCorrelaciones:
        inicio = time.perf_counter()
        if set(contexto.entradas) != {"dataset_npz"}:
            raise ValueError("Se requiere una única entrada con el alias 'dataset_npz'")
        entrada = contexto.entradas["dataset_npz"]
        if entrada.tipo != "npz":
            raise ValueError(f"Tipo de 'dataset_npz': se esperaba 'npz', se recibió '{entrada.tipo}'")

        parametros = self.parametros
        imagenes, calidad_imagen = cargarDataset(entrada.ruta)
        clases, avisos = self._resolverClases(entrada, imagenes)
        recuentos = imagenes["id_paciente"].value_counts()
        sin_id = imagenes["id_paciente"].isna()
        principales = imagenes.groupby("id_paciente")["diagnostico1"].nunique()
        totales = {
            "total_imagenes": len(imagenes), "total_pacientes": len(recuentos),
            "pacientes_con_varias_imagenes": int(recuentos.gt(1).sum()),
            "imagenes_sin_id_paciente_utilizable": int(sin_id.sum()),
            "imagenes_con_id_paciente_ausente": int(calidad_imagen["id_paciente"].eq("ausente").sum()),
            "imagenes_con_id_paciente_invalido": int(calidad_imagen["id_paciente"].eq("invalido").sum()),
            "pacientes_con_varios_diagnosticos_principales": int(principales.gt(1).sum()),
        }
        for campo, mapeo in clases.items():
            imagenes[campo] = imagenes[campo].replace(mapeo)
        pacientes, calidad_paciente = _prepararPacientes(
            imagenes, calidad_imagen, prioridad_clinica="diagnostico1" not in clases,
        )
        unidad = parametros.unidad_analisis
        por_paciente = unidad == "paciente"
        filtros = parametros.filtros
        motivos_filtros = {}
        if filtros:
            if por_paciente:
                elegibles, motivos_filtros = _seleccionarPoblacion(pacientes, calidad_paciente, filtros)
                pacientes = pacientes.loc[elegibles]
                imagenes = imagenes.loc[imagenes["id_paciente"].isin(pacientes.index)]
            else:
                elegibles, motivos_filtros = _seleccionarPoblacion(imagenes, calidad_imagen, filtros)
                imagenes = imagenes.loc[elegibles]
                pacientes = pacientes.loc[pacientes.index.isin(imagenes["id_paciente"])]
            calidad_paciente = calidad_paciente.loc[pacientes.index]
            calidad_imagen = calidad_imagen.loc[imagenes.index]
        datos, calidad = (pacientes, calidad_paciente) if por_paciente else (imagenes, calidad_imagen)
        poblacion = {
            clave: {"originales": totales[f"total_{clave}"], "elegibles": len(tabla),
                    "excluidas_por_filtros": totales[f"total_{clave}"] - len(tabla)}
            for clave, tabla in (("pacientes", pacientes), ("imagenes", imagenes))
        }
        if filtros:
            poblacion["motivos_por_filtro"] = motivos_filtros
            if datos.empty:
                avisos.append("Los filtros no dejaron observaciones elegibles en la unidad de análisis.")
        limitaciones = []
        if not por_paciente:
            ids = imagenes["id_paciente"]
            if ids.dropna().duplicated().any():
                limitaciones.append("No se calculan valores p por dependencia intrapaciente en la población elegible")
            if ids.isna().any():
                limitaciones.append("Hay imágenes sin identificador utilizable y no se puede verificar su independencia")

        semilla = obtenerSemillaEfectiva(parametros.seed_especifica)
        resultados = {}
        for variables in self.parametros.obtenerParesActivos():
            a, b = variables
            completas = datos[list(variables)].dropna()
            muestra = {**totales, **_cobertura(calidad, variables, len(completas), unidad)}
            if not por_paciente:
                muestra["pacientes_identificados_con_observaciones_validas"] = int(
                    imagenes.loc[completas.index, "id_paciente"].nunique()
                )
            descripcion = _describirPareja(datos, completas, variables, unidad, filtros, clases)
            estadistica = self._analizarPareja(variables, completas, descripcion, limitaciones, clases, semilla)
            if muestra["pacientes_ambiguos_excluidos"]:
                estadistica["advertencias"].append("Se excluyeron pacientes con valores ambiguos para esta pareja.")
                if any(muestra["motivos_exclusion"].get(campo, {}).get("ambiguo") for campo in ("centro", "dispositivo")):
                    estadistica["advertencias"].append(AVISO_SELECCION)
            resultado = {
                "nombre_conjunto": self.parametros.nombre_conjunto,
                "variables": list(variables), "tipos_variables": {v: _tipoVariable(v, clases) for v in variables},
                "unidad_analisis": unidad,
                "tipo_analisis": "atributo_diagnostico" if b in DIAGNOSTICOS_CORRELACIONES else "entre_atributos",
                "muestra": muestra, "resultados_descriptivos": descripcion, **estadistica,
            }
            if por_paciente:
                completas_imagen = imagenes[list(variables)].dropna()
                resultado["descripcion_por_imagen"] = {
                    "muestra": {
                        **_cobertura(calidad_imagen, variables, len(completas_imagen), "imagen"),
                        "pacientes_identificados_con_observaciones_validas": int(
                            imagenes.loc[completas_imagen.index, "id_paciente"].nunique()
                        ),
                    },
                    **_describirPareja(imagenes, completas_imagen, variables, "imagen", filtros, clases),
                }
            resultados[f"{a}_{b}"] = resultado

        familia = self._ajustarValoresP(resultados)
        resumen = self._calcularResumen(
            entrada, resultados, totales, calidad_imagen, calidad_paciente, familia, limitaciones, poblacion, clases, avisos,
        )
        directorio = Path(contexto.directorio).resolve()
        artefactos, fallidos = self._guardarArtefactos(resultados, resumen, directorio)
        if self.parametros.generar_graficos:
            detalle = []
            if filtros:
                clave = "pacientes" if por_paciente else "imagenes"
                recuento = poblacion[clave]
                detalle.append(f"Selección · {recuento['elegibles']}/{recuento['originales']} elegibles ({unidad})")
                detalle.extend(
                    f"{campo}={', '.join(map(str, categorias[:3]))}{'…' if len(categorias) > 3 else ''}"
                    for campo, categorias in filtros.items()
                )
            if clases:
                detalle.append(f"Clases experimentales · {', '.join(clases)}")
            self._generarGraficos(resultados, directorio / "graficos", contexto.mostrar_imagenes, " · ".join(detalle))
        return ResultadosCorrelaciones(
            duracion=time.perf_counter() - inicio, artefactos=artefactos, artefactos_fallidos=fallidos,
        )

    @staticmethod
    def _analizarPareja(
        variables: tuple[str, str], completas: pd.DataFrame, descripcion: dict, limitaciones: list[str],
        clases: MapeoClases, semilla: int,
    ) -> dict:
        a, b = variables
        independencia = not limitaciones
        if completas.empty:
            calculo = {"motivo": "No hay observaciones completas para esta pareja"}
        elif variables == ("edad", "fototipo"):
            calculo = _analizarEdadFototipo(completas, independencia)
        elif a == "edad":
            calculo = _analizarNumericaCategorica(completas, b, independencia, clases)
        else:
            calculo = _analizarCategoricas(descripcion, "fototipo" in variables, independencia, semilla)

        resultado = {
            "motivo": None, "prueba": None, "estadistico": None, "metodo_valor_p": None,
            "tamano_efecto": None, "p_valor": None, "p_valor_ajustado": None, "metodo_ajuste": None,
            **calculo,
        }
        if resultado["p_valor"] is not None:
            resultado["estado"] = "calculado"
        elif completas.empty:
            resultado["estado"] = "no_calculable"
        else:
            resultado["estado"] = "solo_descriptivo"
            resultado["motivo"] = (
                ". ".join(limitaciones) if limitaciones else
                resultado["motivo"] or "El contraste no devolvió un valor p finito"
            )
        resultado["supuestos_comprobados"] = {
            **calculo.get("supuestos_comprobados", {}),
            "sin_repeticion_de_pacientes_en_la_unidad_inferencial": independencia,
            "variabilidad_en_ambas_variables": all(completas[v].nunique() > 1 for v in variables),
        }
        resultado["advertencias"] = list(dict.fromkeys(filter(None, (
            *limitaciones, *calculo.get("advertencias", []), calculo.get("motivo"), AVISO_CAUSALIDAD,
        ))))
        return resultado

    def _ajustarValoresP(self, resultados: dict[str, dict]) -> dict:
        """Ajusta simultáneamente los contrastes válidos con FDR-BH."""
        validos = [(clave, r["p_valor"]) for clave, r in resultados.items() if r["p_valor"] is not None]
        metodo = "Benjamini–Hochberg" if self.parametros.ajustar_valores_p else None
        if metodo and validos:
            ajustados = stats.false_discovery_control([p for _, p in validos], method="bh")
            for (clave, _), ajustado in zip(validos, ajustados):
                resultados[clave].update(p_valor_ajustado=float(ajustado), metodo_ajuste=metodo)
        for resultado in resultados.values():
            resultado["numero_pruebas_familia"] = len(validos)
        return {
            "activado": self.parametros.ajustar_valores_p, "metodo": metodo,
            "numero_pruebas": len(validos), "claves": [clave for clave, _ in validos],
            "criterio": "La familia depende de las parejas seleccionadas que tienen un valor p válido en esta ejecución.",
            "supuesto": (
                "La garantía de control de FDR requiere independencia o dependencia positiva apropiada entre "
                "los contrastes. Algunas parejas comparten variables y observaciones."
            ) if metodo else None,
        }

    def _calcularResumen(
        self, entrada: Artefacto, resultados: dict[str, dict], totales: dict,
        calidad_imagen: pd.DataFrame, calidad_paciente: pd.DataFrame, familia: dict, limitaciones: list[str],
        poblacion: dict, clases: MapeoClases, avisos: list[str],
    ) -> dict:
        parametros = self.parametros
        campos_resumen = (
            "variables", "estado", "motivo", "prueba", "estadistico", "metodo_valor_p", "tamano_efecto",
            "p_valor", "p_valor_ajustado", "metodo_ajuste", "numero_pruebas_familia",
        )
        resumen_pares = {}
        for clave, resultado in resultados.items():
            muestra = resultado["muestra"]
            resumen_pares[clave] = {
                **{campo: resultado[campo] for campo in campos_resumen},
                "cobertura": {campo: valor for campo, valor in muestra.items() if campo not in totales},
            }
            if "phi" in resultado:
                resumen_pares[clave]["phi"] = resultado["phi"]
            if "descripcion_por_imagen" in resultado:
                resumen_pares[clave]["cobertura_por_imagen"] = resultado["descripcion_por_imagen"]["muestra"]
        calidad = {
            unidad: {
                campo: {estado: int(tabla[campo].eq(estado).sum()) for estado in ESTADOS_DATO}
                for campo in VARIABLES
            }
            for unidad, tabla in (("imagen", calidad_imagen), ("paciente", calidad_paciente))
        }
        return {
            "id_experimento": parametros.id, "nombre_conjunto": parametros.nombre_conjunto,
            "fuente_npz": {"alias": "dataset_npz", **entrada.model_dump(mode="json")},
            "configuracion": {
                **parametros.model_dump(mode="json", exclude={"id", "nombre_conjunto"}),
                "agrupaciones_efectivas": clases,
            },
            "pares_solicitados": [list(par) for par in parametros.obtenerParesActivos()],
            "unidad_analisis": parametros.unidad_analisis, **totales,
            "poblacion": poblacion,
            "analisis_por_estado": {
                estado: sum(r["estado"] == estado for r in resultados.values()) for estado in ESTADOS_ANALISIS
            },
            "analisis": resumen_pares, "calidad_por_unidad": calidad, "ajuste_valores_p": familia,
            "criterios_paciente": {
                "edad": REGLA_EDAD,
                "diagnostico1": (
                    "Las clases experimentales distintas hacen ambiguo el diagnóstico principal."
                    if "diagnostico1" in clases else
                    "Si existe algún diagnóstico cicatricial, se prioriza sobre no_cicatricial."
                ),
                "resto": "Se utiliza el único valor válido. Varios valores válidos distintos generan ambigüedad.",
                "id_paciente": "Las imágenes sin identificador utilizable carecen de asignación a un paciente.",
                "exclusion": "Cada pareja usa observaciones completas. Los motivos por variable pueden solaparse.",
            },
            "limitaciones_independencia": [
                *limitaciones, "La ausencia de repetición por paciente no verifica otras fuentes de dependencia.",
            ],
            "advertencias": [AVISO_CAUSALIDAD, AVISO_SELECCION, *avisos],
        }

    @staticmethod
    def _guardarArtefactos(resultados: dict[str, dict], resumen: dict, directorio: Path) -> tuple[dict, dict]:
        artefactos: dict[str, Artefacto] = {}
        fallidos: dict[str, ErrorArtefacto] = {}
        for clave, contenido in [*resultados.items(), (CLAVE_RESUMEN, resumen)]:
            ruta = directorio / f"{clave}.json"
            if clave == CLAVE_RESUMEN:
                contenido = {
                    **resumen, "artefactos_disponibles": [*artefactos, CLAVE_RESUMEN],
                    "artefactos_fallidos": {k: v.error for k, v in fallidos.items()},
                }
            try:
                texto = json.dumps(contenido, ensure_ascii=False, indent=4, allow_nan=False)
                guardarTexto(texto + "\n", ruta)
            except (OSError, TypeError, ValueError) as exc:
                fallidos[clave] = ErrorArtefacto(tipo="json", error=f"{ruta.name}: {type(exc).__name__}: {exc}")
            else:
                artefactos[clave] = Artefacto(tipo="json", ruta=ruta)
        return artefactos, fallidos

    def _generarGraficos(self, resultados: dict[str, dict], directorio: Path, mostrar: bool, detalle: str = "") -> None:
        import matplotlib.pyplot as plt

        directorio.mkdir(parents=True, exist_ok=True)
        formato = self.parametros.formato_graficos
        conjunto = self.parametros.nombre_conjunto

        @contextmanager
        def figura(nombre: str, titulo: str, ancho: float, alto: float, paneles: int = 1):
            ruta = directorio / f"{nombre}.{formato}"
            fig = None
            try:
                fig = plt.figure(figsize=(ancho, alto), layout="constrained")
                ejes = fig.subplots(1, paneles, squeeze=False)[0]
                fig.suptitle("\n".join(filter(None, (titulo, fill(detalle, 95)))), fontsize=11)
                yield ejes
                opciones = {"metadata": {"Date": None}} if formato == "svg" else {}
                fig.savefig(ruta, dpi=140, **opciones)
                if mostrar:
                    plt.show(block=True)
            except Exception as exc:
                raise RuntimeError(f"No se pudo generar la figura '{ruta.name}': {exc}") from exc
            finally:
                if fig is not None:
                    plt.close(fig)

        with plt.rc_context({"svg.hashsalt": "correlaciones", "text.parse_math": False}):
            for clave, resultado in resultados.items():
                if not resultado["muestra"]["observaciones_validas"]:
                    continue
                a, b = resultado["variables"]
                titulo = _tituloPareja(conjunto, a, b, resultado)
                descripcion = resultado["resultados_descriptivos"]
                if a == "edad":
                    grupos = descripcion["grupos"]
                    paginas = ceil(len(grupos) / 18)
                    maximo = max(g["observaciones_validas"] for g in grupos)
                    min_edad = min(g["minimo"] for g in grupos if g["minimo"] is not None)
                    max_edad = max(g["maximo"] for g in grupos if g["maximo"] is not None)
                    margen = max(1, (max_edad - min_edad) * 0.05)
                    limites_edad = (min_edad - margen, max_edad + margen)
                    for inicio in range(0, len(grupos), 18):
                        pagina = grupos[inicio:inicio + 18]
                        numero = inicio // 18 + 1
                        sufijo = f"_{numero:02}" if paginas > 1 else ""
                        ordinal = b == "fototipo"
                        with figura(clave + sufijo, _tituloPagina(titulo, numero, paginas), 15 if ordinal else 12,
                                    max(5.5, 3.7 + len(pagina) * 0.45), 3 if ordinal else 2) as ejes:
                            _dibujarEdades(ejes, pagina, b, limites_edad, maximo)
                else:
                    n_filas = len(descripcion["categorias_filas"])
                    n_columnas = len(descripcion["categorias_columnas"])
                    separar_barras = n_columnas > 12
                    bloques_filas, bloques_columnas = ceil(n_filas / 20), ceil(n_columnas / 12)
                    maximo = max(1, int(np.max(descripcion["tabla_contingencia"], initial=0)))
                    for fila in range(0, n_filas, 20):
                        numero_fila = fila // 20 + 1
                        filas = slice(fila, fila + 20)
                        alto = max(6.0, 4 + min(20, n_filas - fila) * 0.40)
                        leyenda_mapa = None
                        if separar_barras:
                            sufijo = f"_f{numero_fila:02}" if bloques_filas > 1 else ""
                            columnas_leyenda = min(6, (n_columnas + 3) // 4)
                            leyenda_en_barras = n_columnas <= 36
                            alto_barras = alto + (0.55 * np.ceil(n_columnas / columnas_leyenda) if leyenda_en_barras else 0)
                            with figura(f"{clave}_barras{sufijo}", _tituloPagina(titulo, numero_fila, bloques_filas),
                                        14, alto_barras) as (barra,):
                                _dibujarBarras(barra, descripcion, a, b, filas)
                                if leyenda_en_barras:
                                    barra.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12),
                                                 ncols=columnas_leyenda, fontsize=8)
                                else:
                                    leyenda_mapa = barra.get_legend_handles_labels()
                                    barra.set_xlabel(f"Porcentaje dentro de {a} · Leyenda en los mapas de calor")
                        for columna in range(0, n_columnas, 12):
                            numero_columna = columna // 12 + 1
                            columnas = slice(columna, columna + 12)
                            paginas = bloques_filas * bloques_columnas
                            numero = (numero_fila - 1) * bloques_columnas + numero_columna
                            sufijo = f"_f{numero_fila:02}_c{numero_columna:02}" if paginas > 1 else ""
                            bloque = (
                                f"filas {numero_fila}/{bloques_filas} · columnas {numero_columna}/{bloques_columnas}"
                                if bloques_filas > 1 and bloques_columnas > 1 else ""
                            )
                            ancho = max(13, 8 + min(12, n_columnas - columna) * 0.65)
                            with figura(clave + sufijo, _tituloPagina(titulo, numero, paginas, bloque),
                                        ancho, alto + (1.4 if leyenda_mapa else 0),
                                        1 if separar_barras else 2) as ejes:
                                if not separar_barras:
                                    _dibujarBarras(ejes[0], descripcion, a, b, filas)
                                    ejes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2, fontsize=8)
                                calor = ejes[-1]
                                _dibujarTabla(calor, descripcion, a, b, filas, columnas, maximo)
                                if leyenda_mapa:
                                    elementos, etiquetas = leyenda_mapa
                                    calor.legend(elementos[columnas], etiquetas[columnas], loc="upper center",
                                                 bbox_to_anchor=(0.5, -0.24), ncols=4, fontsize=8)

            categoricas = [r for r in resultados.values() if r["variables"][0] != "edad"]
            numericas = [r for r in resultados.values() if r["variables"][0] == "edad"]
            if categoricas:
                with figura("resumen_asociaciones_categoricas", f"{conjunto} · V de Cramér", 9, 6.5) as (eje,):
                    _dibujarResumenCategorico(eje, categoricas)
            if numericas:
                tipos = [("Biserial por rangos", (-1, 1)), ("Épsilon cuadrado de rangos", (0, 1)), ("Rho de Spearman", (-1, 1))]
                paneles = {nombre: (limites, []) for nombre, limites in tipos}
                for resultado in numericas:
                    b = resultado["variables"][1]
                    efecto = resultado["tamano_efecto"]
                    tipo = efecto["nombre"] if efecto else {
                        "binaria": tipos[0][0], "ordinal": tipos[2][0],
                    }.get(resultado["tipos_variables"][b], tipos[1][0])
                    paneles[tipo][1].append(resultado)
                activos = [(nombre, limites, pares) for nombre, (limites, pares) in paneles.items() if pares]
                with figura("resumen_asociaciones_cuantitativas", f"{conjunto} · Asociaciones con edad",
                            5.5 * len(activos), 5, len(activos)) as ejes:
                    for eje, (nombre, limites, pares) in zip(ejes, activos):
                        _dibujarResumenEfectos(eje, nombre, limites, pares)
            alto = max(3.8, 2 + 0.35 * len(resultados))
            unidad = self.parametros.unidad_analisis
            with figura("resumen_cobertura", f"{conjunto} · Cobertura por pareja ({unidad})", 10, alto) as (eje,):
                _dibujarCobertura(eje, resultados)


def _tituloPareja(conjunto: str, a: str, b: str, resultado: dict) -> str:
    muestra = resultado["muestra"]
    faltantes = muestra["motivos_exclusion"]
    calidad = " · ".join(
        f"{v}: {faltantes[v]['ausente']} ausentes, {faltantes[v]['invalido']} inválidos, {faltantes[v]['ambiguo']} ambiguos"
        for v in (a, b)
    )
    cobertura = (
        f"Unidad {muestra['unidad_analisis']} · n válido = {muestra['observaciones_validas']} / "
        f"{muestra['observaciones_potenciales']} · {muestra['observaciones_excluidas']} excluidas"
    )
    efecto = resultado["tamano_efecto"]
    numeros = [f"{efecto['nombre']} = {efecto['valor']:.3g}"] if efecto else []
    if resultado["prueba"]:
        numeros.append(resultado["prueba"])
    for campo, etiqueta in (("estadistico", "estadístico"), ("p_valor", "p"), ("p_valor_ajustado", "p ajustado")):
        if campo == "estadistico" and (a, b) == ("edad", "fototipo"):
            continue
        if resultado[campo] is not None:
            numeros.append(f"{etiqueta} = {resultado[campo]:.3g}")
    avisos = [aviso for aviso in resultado["advertencias"] if aviso != AVISO_CAUSALIDAD]
    lineas = [f"{conjunto} · {a} × {b}", cobertura, calidad, " · ".join(numeros)]
    lineas.extend(fill(aviso, 113) for aviso in avisos)
    return "\n".join(filter(None, lineas))


def _tituloPagina(titulo: str, numero: int, total: int, bloque: str = "") -> str:
    if total == 1:
        return titulo
    principal, _, resto = titulo.partition("\n")
    return "\n".join(filter(None, (f"{principal} ({numero}/{total})", bloque, resto)))


def _dibujarBarras(barra, descripcion: dict, a: str, b: str, filas: slice) -> None:
    from matplotlib import colormaps

    categorias_fila = descripcion["categorias_filas"][filas]
    totales = descripcion["totales_fila"][filas]
    etiquetas = [fill(f"{categoria} (n={n})", 27) for categoria, n in zip(categorias_fila, totales)]
    posiciones = np.arange(len(totales))
    porcentajes = np.nan_to_num(np.asarray(descripcion["porcentajes_fila"][filas], dtype=float))
    acumulado = np.zeros(len(totales))
    colores = colormaps["tab20"]
    tramas = ("", "//", "..", "xx")
    for indice, categoria in enumerate(descripcion["categorias_columnas"]):
        color = colores(indice % colores.N)
        trama = tramas[(indice // colores.N) % len(tramas)]
        barra.barh(posiciones, porcentajes[:, indice], left=acumulado, label=fill(str(categoria), 22),
                   color=color, hatch=trama)
        acumulado += porcentajes[:, indice]
    barra.set(xlim=(0, 100), xlabel=f"Porcentaje dentro de {a}", title=f"Composición por {b}")
    barra.set_yticks(posiciones, etiquetas)
    barra.invert_yaxis()


def _formatearPorcentaje(valor: float | None) -> str:
    if valor is None or not np.isfinite(valor):
        return "—"
    if 0 < valor < 0.1:
        return "<0,1%"
    if 99.95 <= valor < 100:
        return ">99,9%"
    return f"{valor:.1f}".removesuffix(".0").replace(".", ",") + "%"


def _dibujarTabla(calor, descripcion: dict, a: str, b: str, filas: slice, columnas: slice, maximo: int) -> None:
    categorias_fila = descripcion["categorias_filas"][filas]
    categorias_columna = descripcion["categorias_columnas"][columnas]
    recuentos = np.asarray(descripcion["tabla_contingencia"])[filas, columnas]
    porcentajes = np.asarray(descripcion["porcentajes_fila"], dtype=float)[filas, columnas]
    mapa = calor.imshow(recuentos, cmap="Blues", aspect="auto", vmin=0, vmax=maximo)
    calor.figure.colorbar(mapa, ax=calor, label="Recuento absoluto")
    calor.set(title="Recuento · % de la fila / % de la columna", ylabel=a, xlabel=b)
    calor.set_yticks(np.arange(len(categorias_fila)), [fill(str(c), 18) for c in categorias_fila])
    calor.set_xticks(np.arange(len(categorias_columna)), [fill(str(c), 14) for c in categorias_columna], rotation=45, ha="right")
    por_columna = np.asarray(descripcion["porcentajes_columna"], dtype=float)[filas, columnas]
    for (i, j), n in np.ndenumerate(recuentos):
        porcentaje = _formatearPorcentaje(porcentajes[i, j])
        complemento = _formatearPorcentaje(por_columna[i, j])
        calor.text(j, i, f"{n}\n{porcentaje}/{complemento}", ha="center", va="center", fontsize=8,
                   color="white" if mapa.norm(n) > 0.55 else "black")


def _dibujarEdades(ejes, grupos: list[dict], variable: str, limites_edad: tuple[float, float], maximo: int) -> None:
    edades, recuentos = ejes[0], ejes[-1]
    posiciones = np.arange(1, len(grupos) + 1)
    muestras = [grupo["observaciones_validas"] for grupo in grupos]
    etiquetas = [fill(str(grupo["categoria"]), 25) for grupo in grupos]
    for posicion, grupo in zip(posiciones, grupos):
        if not grupo["observaciones_validas"]:
            continue
        valores = np.array([fila["edad"] for fila in grupo["distribucion_edad"]])
        frecuencias = np.array([fila["recuento"] for fila in grupo["distribucion_edad"]])
        tamanos = 10 + 12 * np.sqrt(frecuencias)
        # El área de los puntos aumenta con la frecuencia de cada edad.
        edades.scatter(valores, np.full(len(valores), posicion + 0.16), s=tamanos, alpha=0.44, color="C0")
        edades.boxplot(np.repeat(valores, frecuencias), positions=[posicion - 0.10],
                       orientation="horizontal", widths=0.20, manage_ticks=False, showfliers=False)
        if variable == "fototipo":
            # El desplazamiento es fijo y evita dar al fototipo una escala continua.
            desplazamiento = ((np.arange(len(valores)) % 5) - 2) * 0.06
            ejes[1].scatter(posicion + desplazamiento, valores, s=tamanos, alpha=0.65, color="C0")
    edades.set(xlabel="Edad (años)", title="Edades observadas, mediana y cuartiles",
               xlim=limites_edad, ylim=(0.5, len(grupos) + 0.5))
    edades.set_yticks(posiciones, etiquetas)
    edades.invert_yaxis()
    barras = recuentos.barh(posiciones, muestras, color="C0")
    recuentos.bar_label(barras, padding=4)
    recuentos.set(xlabel="Observaciones válidas", title="Tamaño de cada grupo",
                  xlim=(0, maximo * 1.22), ylim=(0.5, len(grupos) + 0.5))
    recuentos.set_yticks(posiciones, etiquetas)
    recuentos.invert_yaxis()
    if variable == "fototipo":
        ejes[1].set(xlabel="Fototipo", ylabel="Edad (años)", title="Frecuencia por edad y fototipo",
                    xlim=(0.5, len(grupos) + 0.5), ylim=limites_edad)
        ejes[1].set_xticks(posiciones, etiquetas)


def _dibujarResumenCategorico(eje, resultados: list[dict]) -> None:
    activas = {v for r in resultados for v in r["variables"]}
    variables = [v for v in VARIABLES if v in activas]
    posibles = comb(len(variables), 2)
    if len(resultados) < 6 or 2 * len(resultados) < posibles:
        _dibujarResumenEfectos(eje, "V de Cramér", (0, 1), resultados, barras=True)
        return
    matriz = np.full((len(variables), len(variables)), np.nan)
    por_pareja = {tuple(r["variables"]): r for r in resultados}
    for (i, j), _ in np.ndenumerate(matriz):
        if i > j:
            continue
        resultado = por_pareja.get((variables[i], variables[j]))
        efecto = resultado["tamano_efecto"] if resultado else None
        if efecto:
            matriz[i, j] = efecto["valor"]
            marca = "*" if resultado["p_valor"] is None else ""
            etiqueta = f"{matriz[i, j]:.2f}{marca}"
        else:
            etiqueta = "—" if i == j else ("N/E" if resultado else "N/D")
        eje.text(j, i, etiqueta, ha="center", va="center", color="white" if efecto and matriz[i, j] < 0.52 else "black")
    mapa = eje.imshow(matriz, vmin=0, vmax=1, cmap="viridis")
    eje.set_facecolor("#edf0f2")
    posiciones = np.arange(len(variables))
    eje.set_xticks(posiciones, variables, rotation=35, ha="right")
    eje.set_yticks(posiciones, variables)
    eje.set_xlabel("N/D · no estudiada    N/E · no estimable    * · efecto sin valor p\n"
                   "— · diagonal    Triángulo inferior · redundante")
    eje.figure.colorbar(mapa, ax=eje, label="V de Cramér")


def _dibujarResumenEfectos(
    eje, nombre: str, limites: tuple[int, int], pares: list[dict], *, barras: bool = False,
) -> None:
    for i, resultado in enumerate(pares):
        efecto = resultado["tamano_efecto"]
        if efecto is None:
            eje.text(0.5, i, "No estimable", transform=eje.get_yaxis_transform(), ha="center", va="center")
            continue
        valor = efecto["valor"]
        con_p = resultado["p_valor"] is not None
        color = "C0" if con_p else "C1"
        if barras:
            eje.barh(i, valor, height=0.45, color=color, alpha=0.65)
        eje.plot(valor, i, marker="o" if con_p else "D", color=color, clip_on=False, zorder=3)
    eje.set(title=nombre, xlim=limites, ylim=(-0.5, len(pares) - 0.5),
            xlabel="● Con valor p    ◆ Efecto sin valor p")
    eje.set_yticks(np.arange(len(pares)), [" × ".join(r["variables"]) for r in pares])
    eje.invert_yaxis()
    eje.grid(axis="x", alpha=0.25)


def _dibujarCobertura(eje, resultados: dict[str, dict]) -> None:
    posiciones = np.arange(len(resultados))
    muestras = [r["muestra"] for r in resultados.values()]
    potenciales = [m["observaciones_potenciales"] for m in muestras]
    validas = [m["observaciones_validas"] for m in muestras]
    etiquetas = [f"{n}/{total}" for n, total in zip(validas, potenciales)]
    barras = eje.barh(posiciones, potenciales, color="0.85", label="Potenciales")
    eje.barh(posiciones, validas, color="C0", label="Válidas")
    eje.bar_label(barras, labels=etiquetas, padding=4)
    eje.set_yticks(posiciones, list(resultados))
    eje.invert_yaxis()
    eje.set(xlabel="Observaciones", xlim=(0, max(1, max(potenciales)) * 1.25))
    eje.legend(loc="lower right")
