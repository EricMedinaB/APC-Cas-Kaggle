"""
Created on 04/12/2026
@author: Eric Medina

Evaluación de predictores diagnósticos ya entrenados.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from models.mod_artefactos import Artefacto, ErrorArtefacto, EspecificacionArtefacto
from models.mod_experimentos import ParametrosEvaluarClasificadores
from models.mod_resultados import ResultadosEvaluarClasificadores
from src.experimentos.contexto_experimento import ContextoExperimento
from src.experimentos.experimento_base import ExperimentoBase
from src.utils.archivos import guardarTexto
from src.utils.reproducibilidad import obtenerConfiguracionDeterminismo, sha256Archivo
from src.utils.utils_calibracion import cargarCalibrador, leerContratoCalibrador, leerReglaDecision
from src.utils.utils_dataset import (
    CLASES_EXPERIMENTALES, convertirArrayATexto, guardarNPZ, interpretarMetadatos, leerArraysNPZCanonico,
    leerClasesExperimentales, validarMetadatosConservados,
)
from src.utils.utils_entrenamiento import (
    ContratoPreprocesamiento, IntegridadImagenes, ProcedenciaPreprocesamiento, cargarContratoPreprocesamiento,
    identificarArtefactoEntrada, leerIntegridadPublicada, nombreImagenProcesada, normalizarRutaImagen,
    obtenerSemillaEfectiva, resolverRaizPublicada, resolverRutaImagen, validarCompatibilidadPreprocesamiento,
)
from src.utils.utils_evaluacion import (
    arraysPredicciones, coloresModelos, graficarComparacionModalidades, graficarComparativaGeneral, graficarMetrica,
)
from src.utils.utils_modalidades_evaluacion import (
    AGREGADA, PONDERADA, PREDICCIONES_PACIENTE, arraysPacientes, documentoModalidades,
    evaluarModalidades, prepararPoblaciones,
)
from src.utils.utils_modelos import DatasetEvaluacion, MetadataPredictor, PredictorBase, cargarPredictor


VERSION_EVALUACION = 1
RESUMEN = "resumen_evaluacion"
NOMBRE_IMAGEN_DETERMINISTA = re.compile(r"[0-9]{6,}_[a-f0-9]{8}\.png")
ERRORES_OPERACION = (OSError, ValueError, RuntimeError, TypeError, KeyError, EOFError, MemoryError, UnpicklingError)


@dataclass(frozen=True)
class ConjuntoEvaluacion:
    artefacto: Artefacto
    arrays: dict[str, np.ndarray]
    rutas: tuple[str, ...]
    raiz: Path
    integridad: IntegridadImagenes | None = None
    contrato: ContratoPreprocesamiento | None = None

    def dataset(self, unidades: np.ndarray) -> DatasetEvaluacion:
        rutas = tuple(resolverRutaImagen(ruta, self.raiz) for ruta in self.rutas)
        huellas = None if self.integridad is None else tuple(self.integridad.imagenes_procesadas[ruta] for ruta in self.rutas)
        return DatasetEvaluacion(unidades, rutas, huellas)


@dataclass(frozen=True)
class PrediccionesAlineadas:
    originales: np.ndarray
    finales: np.ndarray
    predicciones: np.ndarray
    logits: np.ndarray | None
    informacion: dict
    decidir: Callable[[np.ndarray], np.ndarray]


def _verificarFuente(artefacto: Artefacto, fuente: dict) -> None:
    digest = sha256Archivo(artefacto.ruta)
    if artefacto.metadata.get("sha256") not in (None, digest):
        raise ValueError(f"El SHA-256 no coincide con el publicado: {artefacto.ruta}")
    fuente["sha256"] = digest


def _leerConjunto(
    contexto: ContextoExperimento, alias: str, fuentes: dict, requiere_contrato: bool,
    anterior: ConjuntoEvaluacion | None = None,
) -> ConjuntoEvaluacion:
    if anterior is not None and (not requiere_contrato or anterior.contrato is not None):
        return anterior
    artefacto = contexto.entradas[alias]
    fuente = fuentes[alias]
    if anterior is None:
        _verificarFuente(artefacto, fuente)
        arrays = leerArraysNPZCanonico(artefacto.ruta, alias=alias)
    else:
        arrays = anterior.arrays
    contrato = None
    if requiere_contrato:
        alias_contrato = _aliasPreprocesamiento(alias)
        if alias_contrato not in contexto.entradas:
            raise ValueError(f"Falta {alias_contrato}, obligatorio para predecir con imágenes de {alias}")
        documento = contexto.entradas[alias_contrato]
        fuentes[alias_contrato].update(identificarArtefactoEntrada(documento, alias_contrato, "json"))
        contrato, raiz = cargarContratoPreprocesamiento(documento, artefacto, fuente["sha256"], None, contexto.ruta_dataset)
    else:
        raiz = resolverRaizPublicada(artefacto) or Path(contexto.ruta_dataset).resolve()
    rutas = tuple(normalizarRutaImagen(ruta, raiz) for ruta in convertirArrayATexto(arrays["rutas_imagenes"]))
    if not rutas:
        raise ValueError(f"{alias}: el conjunto de evaluación está vacío")
    fuente["raiz_imagenes"] = str(raiz)
    return ConjuntoEvaluacion(artefacto, arrays, rutas, raiz, leerIntegridadPublicada(artefacto, rutas, contrato), contrato)


def _aliasPreprocesamiento(alias_npz: str) -> str:
    return f"{alias_npz.removesuffix('_npz')}_preprocesamiento"


def _identificarRutasOriginales(conjunto: ConjuntoEvaluacion) -> tuple[Path | None, tuple[str, ...], tuple[str, ...] | None] | None:
    procedencia = conjunto.artefacto.metadata.get("procedencia")
    if not isinstance(procedencia, dict) or "rutas_origen_por_procesada" not in procedencia:
        return None
    mapa = procedencia["rutas_origen_por_procesada"]
    if not isinstance(mapa, dict) or len(mapa) != len(conjunto.rutas) or mapa.keys() != set(conjunto.rutas):
        raise ValueError("La procedencia debe identificar todas las rutas del NPZ")
    raiz_original = procedencia.get("raiz_imagenes_origen")
    raiz = None
    if raiz_original is not None:
        if not isinstance(raiz_original, str) or not Path(raiz_original).is_absolute() or ".." in Path(raiz_original).parts:
            raise ValueError("La procedencia debe declarar una raíz original absoluta y segura")
        raiz = Path(raiz_original)
    rutas = tuple(normalizarRutaImagen(mapa[ruta], raiz or conjunto.raiz) for ruta in conjunto.rutas)
    huellas = None
    if "sha256_por_ruta_origen" in procedencia:
        documento = ProcedenciaPreprocesamiento.model_validate(procedencia)
        por_original = documento.sha256_por_ruta_origen
        if raiz is None or por_original is None or por_original.keys() != set(rutas):
            raise ValueError("La procedencia debe identificar la raíz y todas las huellas originales")
        if any(nombreImagenProcesada(i, original) != ruta for i, (original, ruta) in enumerate(zip(rutas, conjunto.rutas, strict=True))):
            raise ValueError("Identidad u orden de las imágenes incompatible con la procedencia publicada")
        huellas = tuple(por_original[ruta] for ruta in rutas)
    return raiz, rutas, huellas


def _validarCorrespondencia(comun: ConjuntoEvaluacion, especifico: ConjuntoEvaluacion) -> str:
    validarMetadatosConservados(comun.arrays, especifico.arrays)
    origen_comun = _identificarRutasOriginales(comun)
    origen_especifico = _identificarRutasOriginales(especifico)
    if origen_comun is not None or origen_especifico is not None:
        raiz_comun, rutas_comun, huellas_comun = origen_comun or (comun.raiz, comun.rutas, None)
        raiz_especifico, rutas_especifico, huellas_especifico = origen_especifico or (especifico.raiz, especifico.rutas, None)
        if (
            rutas_comun != rutas_especifico
            or (raiz_comun is not None and raiz_especifico is not None and raiz_comun != raiz_especifico)
            or (huellas_comun is not None and huellas_especifico is not None and huellas_comun != huellas_especifico)
        ):
            raise ValueError("Identidad u orden de las imágenes incompatible entre los NPZ (procedencia)")
        return "rutas_de_origen" if raiz_comun is not None and raiz_especifico is not None else "orden_y_metadatos"
    rutas_comun, rutas_especifico = comun.rutas, especifico.rutas
    if rutas_comun == rutas_especifico:
        return "rutas_coincidentes"
    if set(rutas_comun) == set(rutas_especifico):
        raise ValueError("Identidad u orden de las imágenes incompatible entre los NPZ")
    for candidatas, originales in ((rutas_comun, rutas_especifico), (rutas_especifico, rutas_comun)):
        esperadas = tuple(nombreImagenProcesada(i, ruta) for i, ruta in enumerate(originales))
        if candidatas == esperadas:
            return "nombres_deterministas"
        huellas = {ruta.split("_", 1)[1] for ruta in candidatas if NOMBRE_IMAGEN_DETERMINISTA.fullmatch(ruta)}
        if huellas.intersection(ruta.split("_", 1)[1] for ruta in esperadas):
            raise ValueError("Los nombres deterministas indican imágenes distintas o fuera de orden")
    if all(NOMBRE_IMAGEN_DETERMINISTA.fullmatch(ruta) for ruta in (*rutas_comun, *rutas_especifico)):
        raise ValueError("Los nombres deterministas no coinciden entre los NPZ")
    return "orden_y_metadatos"


def _mappingEfectivo(mapping: dict[str, str]) -> dict[str, str]:
    return {original: clase for original, clase in mapping.items() if original != clase}


def _validarMapping(conjunto: ConjuntoEvaluacion, metadata: MetadataPredictor) -> None:
    diagnostico = metadata.diagnostico
    clases_npz = leerClasesExperimentales(conjunto.artefacto.metadata)
    if diagnostico in clases_npz and _mappingEfectivo(clases_npz[diagnostico]) != _mappingEfectivo(
        metadata.clases_experimentales.get(diagnostico, {})
    ):
        raise ValueError(f"El mapping del NPZ no es compatible con el modelo para {diagnostico}")


def _validarBaseline(principal: MetadataPredictor, baseline: MetadataPredictor) -> None:
    if baseline.diagnostico != principal.diagnostico:
        raise ValueError("El baseline corresponde a otro diagnóstico")
    if baseline.unidad_prediccion != principal.unidad_prediccion:
        raise ValueError("El baseline corresponde a otra unidad de predicción")
    if set(baseline.vocabulario) != set(principal.vocabulario):
        raise ValueError("El baseline tiene un vocabulario incompatible con el modelo principal")
    diagnostico = principal.diagnostico
    if _mappingEfectivo(principal.clases_experimentales.get(diagnostico, {})) != _mappingEfectivo(
        baseline.clases_experimentales.get(diagnostico, {})
    ):
        raise ValueError("El baseline tiene un mapping incompatible con el modelo principal")


def _extraerEtiquetas(conjunto: ConjuntoEvaluacion, metadata: MetadataPredictor) -> tuple[np.ndarray, np.ndarray, int]:
    literales = pd.DataFrame({
        campo: pd.Series(convertirArrayATexto(array), dtype="string") for campo, array in conjunto.arrays.items()
    })
    datos, calidad = interpretarMetadatos(literales)
    diagnostico = metadata.diagnostico
    if calidad["id_paciente"].ne("valido").any():
        raise ValueError("El NPZ contiene identificadores de paciente ausentes o inválidos")
    etiquetas = datos[diagnostico].replace(metadata.clases_experimentales.get(diagnostico, {}))
    incompatibles = calidad[diagnostico].ne("valido") | ~etiquetas.isin(metadata.vocabulario)
    if incompatibles.any():
        ejemplos = list(dict.fromkeys(literales.loc[incompatibles, diagnostico].tolist()))[:5]
        raise ValueError(f"{diagnostico}: {int(incompatibles.sum())} etiquetas desconocidas, ausentes o no elegibles. Ejemplos: {ejemplos!r}")
    indices = {clase: i for i, clase in enumerate(metadata.vocabulario)}
    return literales[diagnostico].to_numpy(dtype=str), etiquetas.map(indices).to_numpy(dtype=np.int64), int(datos["id_paciente"].nunique())


def _validarMatriz(matriz: np.ndarray, forma: tuple[int, int], nombre: str, *, probabilidades: bool) -> None:
    if not isinstance(matriz, np.ndarray) or matriz.shape != forma or matriz.dtype.kind not in "fiu":
        raise ValueError(f"{nombre}: se esperaba una matriz numérica de dimensiones {forma}")
    if not np.isfinite(matriz).all():
        raise ValueError(f"{nombre}: contiene valores no finitos")
    if probabilidades and (
        (matriz < 0).any() or (matriz > 1).any() or not np.allclose(matriz.sum(axis=1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError(f"{nombre}: las probabilidades deben estar en [0, 1] y sumar 1 por fila")


class ExperimentoEvaluarClasificadores(ExperimentoBase):
    def __init__(self, parametros: ParametrosEvaluarClasificadores) -> None:
        super().__init__(parametros)
        self.parametros: ParametrosEvaluarClasificadores = parametros

    def validarTiposEntradas(self, tipos: dict[str, str]) -> None:
        for alias, permitidos in self.parametros.tiposEntradas(set(tipos)).items():
            if tipos[alias] not in permitidos:
                raise ValueError(f"Tipo incorrecto para {alias}: se esperaba {' o '.join(permitidos)}, llegó {tipos[alias]}")

    def obtenerSalidasPrevistas(self) -> dict[str, EspecificacionArtefacto]:
        claves = (*self.parametros.metricasHabilitadas(), RESUMEN)
        salidas = {"predicciones": EspecificacionArtefacto(tipo="npz"), **{
            clave: EspecificacionArtefacto(tipo="json") for clave in claves
        }}
        if AGREGADA in self.parametros.modalidades_evaluacion:
            salidas[PREDICCIONES_PACIENTE] = EspecificacionArtefacto(tipo="npz")
        return salidas

    def _inferir(
        self, predictor: PredictorBase, nombre: str, conjunto: ConjuntoEvaluacion, unidades: np.ndarray,
        vocabulario: tuple[str, ...],
        alias_npz: str, fuentes: dict, entradas: dict[str, Artefacto],
    ) -> PrediccionesAlineadas:
        esperado = predictor.preprocesamiento_esperado
        if esperado is not None:
            validarCompatibilidadPreprocesamiento(esperado, conjunto.contrato)
        dataset = conjunto.dataset(unidades)
        sufijo = "" if nombre == "modelo" else f"_{nombre}"
        alias_calibrador, alias_umbral = f"calibrador{sufijo}", f"umbral{sufijo}"
        contrato = predictor.calibrador_interno
        regla = predictor.regla_interna
        origen_calibrador = "interno" if contrato is not None else None
        origen_regla = "interno" if regla is not None else "por_defecto"
        if alias_calibrador in entradas:
            if contrato is not None:
                raise ValueError("Se recibieron un calibrador interno y otro externo para el mismo predictor")
            _verificarFuente(entradas[alias_calibrador], fuentes[alias_calibrador])
            contrato = leerContratoCalibrador(entradas[alias_calibrador].ruta)
            origen_calibrador = alias_calibrador
        if alias_umbral in entradas:
            if regla is not None:
                raise ValueError("Se recibieron un umbral interno y otro externo para el mismo predictor")
            _verificarFuente(entradas[alias_umbral], fuentes[alias_umbral])
            regla = leerReglaDecision(entradas[alias_umbral].ruta)
            origen_regla = alias_umbral
        calibrador = None if contrato is None else cargarCalibrador(contrato, predictor.identidad)
        if regla is not None:
            regla.validarCompatibilidad(predictor.identidad, contrato)

        inicio = time.perf_counter()
        resultado = predictor.predecir(dataset, self.parametros.batch_size, self.parametros.num_workers)
        duracion = time.perf_counter() - inicio
        interno = predictor.metadata.vocabulario
        if resultado.vocabulario != interno or not np.array_equal(resultado.id_unidad, dataset.id_unidad):
            raise ValueError("La inferencia cambió el vocabulario, número u orden de las unidades")
        forma = (len(dataset.id_unidad), len(interno))
        originales, logits = resultado.probabilidades, resultado.logits
        _validarMatriz(originales, forma, "Probabilidades originales", probabilidades=True)
        if logits is not None:
            _validarMatriz(logits, forma, "Logits", probabilidades=False)
        finales = originales
        if calibrador is not None:
            if contrato.tipo_entrada == "logits" and logits is None:
                raise ValueError("El calibrador requiere logits y el predictor no los proporciona")
            finales = calibrador.calibrar(originales.copy(), None if logits is None else logits.copy())
            _validarMatriz(finales, forma, "Probabilidades calibradas", probabilidades=True)
        indices = np.argmax(finales, axis=1) if regla is None else regla.decidir(finales)
        a_comun = np.asarray([vocabulario.index(clase) for clase in interno])
        columnas = np.argsort(a_comun)

        def decidir(probabilidades: np.ndarray) -> np.ndarray:
            internas = probabilidades[:, a_comun]
            indices_paciente = np.argmax(internas, axis=1) if regla is None else regla.decidir(internas)
            return a_comun[indices_paciente]

        informacion = {
            "identidad": predictor.identidad.model_dump(mode="json"),
            "tipo_modelo": predictor.metadata.tipo_modelo,
            "version_modelo": predictor.metadata.version_formato,
            "fuente_modelo": nombre, "fuente_npz": alias_npz,
            "dispositivo": predictor.dispositivo, "duracion_inferencia": duracion,
            "logits_disponibles": logits is not None,
            "calibrador": None if contrato is None else {
                "origen": origen_calibrador, "sha256_calibrador": contrato.huella(), **contrato.model_dump(mode="json"),
            },
            "regla_decision": {
                "origen": origen_regla, **(
                    {"metodo": "argmax", "desempate": "primera_clase_del_vocabulario_del_predictor"}
                    if regla is None else regla.model_dump(mode="json")
                ),
            },
        }
        if esperado is not None:
            informacion["fuente_preprocesamiento"] = _aliasPreprocesamiento(alias_npz)
        return PrediccionesAlineadas(
            originales[:, columnas], finales[:, columnas], a_comun[indices],
            None if logits is None else logits[:, columnas], informacion, decidir,
        )

    def ejecutar(self, contexto: ContextoExperimento) -> ResultadosEvaluarClasificadores:
        inicio = time.perf_counter()
        entradas = contexto.entradas
        self.validarTiposEntradas({alias: a.tipo for alias, a in entradas.items()})
        directorio = Path(contexto.directorio).resolve()
        directorio.mkdir(parents=True, exist_ok=True)
        previstas = self.obtenerSalidasPrevistas()
        metricas = self.parametros.metricasHabilitadas()
        publicados, fallidos, incidencias = {}, {}, {}
        fuentes = {
            alias: {"tipo": a.tipo, "ruta": str(a.ruta), **(
                {"importacion": a.metadata["framework_importacion"]} if "framework_importacion" in a.metadata else {}
            )}
            for alias, a in entradas.items()
        }
        resumen = {
            "version_formato": VERSION_EVALUACION,
            "configuracion": self.parametros.model_dump(mode="json", exclude={"dependencias"}),
            "reproducibilidad": {
                "semilla_efectiva": obtenerSemillaEfectiva(self.parametros.seed_especifica),
                "determinismo": obtenerConfiguracionDeterminismo(),
            },
            "fuentes": fuentes, "modelos": {}, "datos": {}, "graficos": {}, "metricas": {},
            "baselines_solicitados": sorted(alias for alias in entradas if alias.startswith("baseline_")),
            "advertencias": [],
        }

        def publicar(clave: str, contenido: dict, metadata: dict) -> None:
            tipo = previstas[clave].tipo
            ruta = directorio / f"{clave}.{tipo}"
            if tipo == "npz":
                guardarNPZ(contenido, ruta)
            else:
                guardarTexto(json.dumps(contenido, ensure_ascii=False, indent=2, allow_nan=False) + "\n", ruta)
            publicados[clave] = Artefacto(tipo=tipo, ruta=ruta, metadata=metadata)

        def fallar(claves, error: Exception) -> None:
            for clave in claves:
                fallidos[clave] = ErrorArtefacto(tipo=previstas[clave].tipo, error=f"{type(error).__name__}: {error}")

        try:
            _verificarFuente(entradas["modelo"], fuentes["modelo"])
            predictor = cargarPredictor(entradas["modelo"], self.parametros.dispositivo_calculo)
            metadata = predictor.metadata
            vocabulario = metadata.vocabulario
            comunes = {
                "version_formato": VERSION_EVALUACION, "diagnostico": metadata.diagnostico,
                "unidad_prediccion": metadata.unidad_prediccion, "vocabulario": list(vocabulario),
                CLASES_EXPERIMENTALES: metadata.clases_experimentales,
            }
            resumen.update(comunes)
            comun = _leerConjunto(contexto, "evaluacion_npz", fuentes, predictor.preprocesamiento_esperado is not None)
            unidades = np.arange(len(comun.rutas))
            _validarMapping(comun, metadata)
            originales, reales, pacientes = _extraerEtiquetas(comun, metadata)
            resumen["datos"] = {
                "numero_unidades": len(unidades), "numero_imagenes": len(comun.rutas), "numero_pacientes": pacientes,
                "distribucion_clases": dict(zip(vocabulario, np.bincount(reales, minlength=len(vocabulario)).tolist(), strict=True)),
            }
            ensamblados = {"modelo": self._inferir(
                predictor, "modelo", comun, unidades, vocabulario, "evaluacion_npz", fuentes, entradas,
            )}
        except ERRORES_OPERACION as exc:
            fallar((clave for clave in previstas if clave != RESUMEN), exc)
            incidencias["modelo"] = f"{type(exc).__name__}: {exc}"
        else:
            del predictor
            rutas_modelos = [comun.rutas]
            conjunto_comun = comun
            incompatibles = {}
            for nombre in resumen["baselines_solicitados"]:
                alias_npz = f"evaluacion_{nombre}_npz" if f"evaluacion_{nombre}_npz" in entradas else "evaluacion_npz"
                try:
                    _verificarFuente(entradas[nombre], fuentes[nombre])
                    baseline = cargarPredictor(entradas[nombre], self.parametros.dispositivo_calculo)
                    try:
                        _validarBaseline(metadata, baseline.metadata)
                        es_comun = alias_npz == "evaluacion_npz"
                        conjunto = _leerConjunto(
                            contexto, alias_npz, fuentes, baseline.preprocesamiento_esperado is not None,
                            anterior=conjunto_comun if es_comun else None,
                        )
                        if es_comun:
                            conjunto_comun = conjunto
                        else:
                            correspondencia = _validarCorrespondencia(comun, conjunto)
                            fuentes[alias_npz]["correspondencia"] = correspondencia
                            identidad_probada = correspondencia == "rutas_de_origen" or (
                                correspondencia == "rutas_coincidentes" and conjunto.raiz == comun.raiz
                            )
                            if not identidad_probada:
                                incompatibles[nombre] = "La procedencia no prueba la identidad de las imágenes."
                            if correspondencia == "orden_y_metadatos" or (
                                correspondencia == "rutas_coincidentes" and conjunto.raiz != comun.raiz
                            ):
                                resumen["advertencias"].append(
                                    f"{nombre}: se requiere el mismo orden de imágenes. La identidad de las filas no se ha verificado inequívocamente."
                                )
                        _validarMapping(conjunto, baseline.metadata)
                        ensamblados[nombre] = self._inferir(
                            baseline, nombre, conjunto, unidades, vocabulario, alias_npz, fuentes, entradas,
                        )
                    finally:
                        del baseline
                    rutas_modelos.append(conjunto.rutas)
                except ERRORES_OPERACION as exc:
                    incidencias[nombre] = f"{type(exc).__name__}: {exc}"

            comunes["comparacion_completa"] = not incidencias
            resumen["modelos"] = {nombre: salida.informacion for nombre, salida in ensamblados.items()}
            if incompatibles:
                resumen["comparaciones_apareadas_incompatibles"] = incompatibles
            reglas = {nombre: salida.informacion["regla_decision"] for nombre, salida in ensamblados.items()}
            ids = convertirArrayATexto(comun.arrays["id_paciente"])
            poblaciones, coberturas = prepararPoblaciones(
                self.parametros.modalidades_evaluacion, ids, reales,
                {m: s.predicciones for m, s in ensamblados.items()},
                {m: s.finales for m, s in ensamblados.items()},
                {m: s.decidir for m, s in ensamblados.items()},
            )
            if AGREGADA in poblaciones:
                try:
                    publicar(PREDICCIONES_PACIENTE, arraysPacientes(poblaciones[AGREGADA], vocabulario, reglas, coberturas[AGREGADA]),
                             {**comunes, "unidad_prediccion": "paciente", "cobertura": coberturas[AGREGADA]})
                except ERRORES_OPERACION as exc:
                    fallar((PREDICCIONES_PACIENTE,), exc)
                resumen["decision_agregada"] = {
                    "reglas": reglas, "calibracion": "media de probabilidades finales, con calibración por imagen cuando corresponde",
                    "advertencia": "El umbral de imagen se conserva al agregar. La calibración por paciente no se estima.",
                }
            try:
                publicar("predicciones", {
                    "id_unidad": unidades,
                    "id_paciente": ids,
                    "rutas_imagenes": convertirArrayATexto(comun.arrays["rutas_imagenes"]),
                    "etiquetas_originales": originales,
                    "etiquetas_reales": np.asarray(vocabulario)[reales],
                    "indices_etiquetas_reales": reales,
                    **({"pesos_imagen_ponderada_paciente": poblaciones[PONDERADA].pesos} if PONDERADA in poblaciones else {}),
                    **arraysPredicciones(
                        vocabulario, list(ensamblados), rutas_modelos,
                        [salida.logits for salida in ensamblados.values()],
                        [salida.originales for salida in ensamblados.values()],
                        [salida.finales for salida in ensamblados.values()],
                        [salida.predicciones for salida in ensamblados.values()],
                    ),
                }, {**comunes, "modelos": resumen["modelos"], "fuentes": fuentes, "incidencias": incidencias.copy()})
            except ERRORES_OPERACION as exc:
                fallar(("predicciones",), exc)

            try:
                resultados, informes = evaluarModalidades(
                    poblaciones, coberturas, vocabulario, metricas, self.parametros.bootstrap,
                    resumen["reproducibilidad"]["semilla_efectiva"], incompatibles,
                )
                resumen["evaluaciones"] = informes
                if metricas:
                    self._publicarMetricas(contexto, directorio, comunes, resultados, informes, resumen, publicar, fallar, incidencias)
            except ERRORES_OPERACION as exc:
                fallar((metrica for metrica in metricas if metrica not in publicados), exc)
                incidencias["evaluacion_estadistica"] = f"{type(exc).__name__}: {exc}"

        resumen["estado"] = "fallido" if "modelo" in incidencias else "con_fallos" if fallidos or incidencias else "exitoso"
        resumen["comparacion_completa"] = "modelo" not in incidencias and not any(
            nombre in incidencias for nombre in resumen["baselines_solicitados"]
        )
        resumen["incidencias"] = incidencias
        resumen["artefactos"] = {clave: str(a.ruta) for clave, a in publicados.items()}
        resumen["artefactos"][RESUMEN] = str(directorio / f"{RESUMEN}.json")
        resumen["artefactos_fallidos"] = {clave: error.model_dump() for clave, error in fallidos.items()}
        try:
            publicar(RESUMEN, resumen, {"version_formato": VERSION_EVALUACION, "estado": resumen["estado"]})
        except ERRORES_OPERACION as exc:
            fallar((RESUMEN,), exc)
        return ResultadosEvaluarClasificadores(
            type="evaluar_clasificadores", duracion=time.perf_counter() - inicio,
            artefactos=publicados, artefactos_fallidos=fallidos, incidencias=incidencias,
        )

    def _publicarMetricas(
        self, contexto, directorio, comunes, resultados, informes, resumen, publicar, fallar, incidencias,
    ) -> None:
        graficos = directorio / "graficos"
        graficos.mkdir(exist_ok=True)
        colores = coloresModelos(list(resumen["modelos"]))
        metodos_decision = {nombre: m["regla_decision"]["metodo"] for nombre, m in resumen["modelos"].items()}
        principal = "imagen" if "imagen" in informes else next(iter(informes))
        resumen["modalidad_principal"] = principal
        multiplot = tuple(informes) != ("imagen",)
        vigentes = {modalidad: {} for modalidad in resultados}
        for metrica in self.parametros.metricasHabilitadas():
            promovidos = []
            modalidades = documentoModalidades(metrica, resultados, informes)
            try:
                with TemporaryDirectory(dir=directorio, prefix=".fig-") as temporal:
                    carpeta = Path(temporal)
                    for modalidad, metricas in resultados.items():
                        subdir = Path(modalidad) if multiplot else Path()
                        rutas = graficarMetrica(
                            metrica, metricas[metrica], tuple(comunes["vocabulario"]), colores,
                            carpeta / subdir, contexto.mostrar_imagenes, metodos_decision=metodos_decision,
                            modalidad=modalidad, soporte=informes[modalidad]["soporte_por_clase"],
                            intervalos=modalidades[modalidad].get("intervalos"),
                        )
                        for ruta in rutas:
                            destino = graficos / subdir / ruta
                            destino.parent.mkdir(exist_ok=True)
                            (carpeta / subdir / ruta).replace(destino)
                            promovidos.append(destino)
                    base = modalidades[principal].get("resultados", {})
                    publicar(metrica, {**comunes, "metrica": metrica, "resultados": base, "modalidad_principal": principal,
                                       "evaluaciones": modalidades}, comunes)
            except ERRORES_OPERACION as exc:
                fallar((metrica,), exc)
                for ruta in promovidos:
                    ruta.unlink(missing_ok=True)
            else:
                resumen["metricas"][metrica] = base
                for modalidad, metricas in resultados.items():
                    vigentes[modalidad][metrica] = metricas[metrica]
                if promovidos:
                    resumen["graficos"][metrica] = [ruta.relative_to(directorio).as_posix() for ruta in promovidos]
        try:
            for modalidad, metricas in vigentes.items():
                carpeta = graficos / modalidad if multiplot else graficos
                carpeta.mkdir(exist_ok=True)
                general = graficarComparativaGeneral(
                    metricas, colores, carpeta, contexto.mostrar_imagenes, modalidad=modalidad,
                    intervalos=informes[modalidad].get("bootstrap", {}).get("intervalos"),
                )
                if general is not None:
                    resumen["graficos"].setdefault("comparativa_general", []).append((carpeta / general).relative_to(directorio).as_posix())
            comparacion = graficarComparacionModalidades(vigentes, graficos, contexto.mostrar_imagenes)
            if comparacion:
                resumen["graficos"]["comparacion_modalidades"] = [f"graficos/{comparacion}"]
        except ERRORES_OPERACION as exc:
            incidencias["grafico_comparativa_general"] = f"{type(exc).__name__}: {exc}"
