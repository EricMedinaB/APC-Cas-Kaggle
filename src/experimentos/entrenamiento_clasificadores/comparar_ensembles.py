"""
Created on 10/12/2026
@author: Eric Medina

Compara ensembles diagnósticos mediante las predicciones OOF de sus miembros.
"""

from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from models.mod_artefactos import Artefacto, ErrorArtefacto, EspecificacionArtefacto
from models.mod_comparacion_ensembles import expandirEnsembles
from models.mod_experimentos import ParametrosCompararEnsembles
from models.mod_resultados import ResultadosCompararEnsembles
from src.experimentos.contexto_experimento import ContextoExperimento
from src.experimentos.experimento_base import ExperimentoBase
from src.utils.archivos import guardarCSV, guardarDatosJSON
from src.utils.utils_dataset import CLASES_EXPERIMENTALES, guardarNPZ
from src.utils.utils_ensembles import matricesDiversidad, resumirDiversidad, softVotingUniforme
from src.utils.utils_evaluacion import arraysPredicciones
from src.utils.utils_predicciones import (
    PrediccionesOOF, alinearPrediccionesOOF, alinearProbabilidades, identidadesSalida,
    leerPrediccionesOOF, validarEvidenciasCohorte,
)

from .resultados_comparacion_ensembles import (
    COLUMNAS_CANDIDATO, COLUMNAS_FOLD, crearRanking, evaluarPredicciones, filasFolds, filasRanking, graficarComparacion,
)

ENSEMBLES = "02_resultados_ensembles"
GLOBAL = "03_comparacion_global"
FIGURAS = "04_figuras"
RESUMEN = "resumen_comparacion"
METODO = "soft_voting"


def _resultado(id_: str, tipo: str, miembros: tuple[str, ...]) -> dict:
    return {
        "id": id_, "tipo": tipo, "miembros": list(miembros), "numero_miembros": len(miembros),
        "artefactos": {}, "resultados_folds": [], "resultados_agregados": {}, "valida_ranking": False,
    }


def _bloquear(resultado: dict, error: str, folds=()) -> None:
    resultado.update(
        estado="bloqueado", motivo_exclusion_ranking=error, valida_ranking=False,
        resultados_folds=[{"fold": fold, "estado": "bloqueado", "error": error} for fold in folds],
    )


def _cargarPredictores(parametros: ParametrosCompararEnsembles, entradas: dict[str, Artefacto]) -> tuple[dict, dict, dict]:
    individuales, errores, oof = {}, {}, {}
    por_salida = defaultdict(set)
    dependencias = {
        r.clave if r.entrada is None else r.entrada: (d.id_experimento, r.clave)
        for d in parametros.dependencias for r in d.artefactos
    }
    for candidato in parametros.predictores:
        id_, alias = candidato.id, candidato.predicciones_oof
        resultado = individuales[id_] = _resultado(id_, "individual", (id_,))
        productor, clave = dependencias[alias]
        fuente = resultado["referencia_oof"] = {"alias": alias, "id_experimento": productor, "clave": clave}
        if (artefacto := entradas.get(alias)) is None:
            errores[id_] = f"{id_} ({alias}): falta el artefacto OOF"
            continue
        metadata = resultado["metadata_oof"] = artefacto.metadata
        fuente.update(ruta=str(artefacto.ruta), tipo=artefacto.tipo)
        resultado["artefactos"]["predicciones_oof"] = fuente["ruta"]
        if "framework_importacion" in metadata:
            fuente["importacion"] = metadata["framework_importacion"]
        try:
            for identidad in identidadesSalida(fuente, metadata.get("framework_importacion_anterior")):
                por_salida[identidad].add(id_)
        except ValueError as exc:
            errores[id_] = f"{id_} ({alias}, {artefacto.ruta}): {exc}"

    duplicados = sorted({tuple(sorted(ids)) for ids in por_salida.values() if len(ids) > 1})
    for ids in duplicados:
        motivo = f"Los candidatos {', '.join(ids)} designan la misma salida OOF"
        for id_ in ids:
            errores[id_] = f"{errores[id_]}. {motivo}" if id_ in errores else motivo

    for id_, resultado in individuales.items():
        if id_ in errores:
            continue
        fuente = resultado["referencia_oof"]
        artefacto = entradas[fuente["alias"]]
        try:
            oof[id_] = leerPrediccionesOOF(artefacto)
            fuente.update(oof[id_].fuente)
        except (OSError, ValueError) as exc:
            errores[id_] = f"{id_} ({fuente['alias']}, {artefacto.ruta}): {exc}"
    return individuales, oof, errores


def _alinearCandidatos(oof: dict[str, PrediccionesOOF]) -> tuple[str | None, dict, dict]:
    if not oof:
        return None, {}, {"cohorte": "Ningún candidato tiene predicciones OOF completas y utilizables"}
    # Se prefiere la referencia con más identidades originales verificables.
    id_ref = min(oof, key=lambda id_: (-sum(bool(r) for r in oof[id_].rutas_originales), id_))
    referencia = oof[id_ref]
    alineados, errores = {}, {}
    for id_, datos in sorted(oof.items()):
        try:
            filas = (np.arange(len(referencia.probabilidades)) if id_ == id_ref
                     else alinearPrediccionesOOF(referencia, datos))
            alineados[id_] = datos, filas
        except ValueError as exc:
            errores[f"alineacion/{id_}"] = f"{datos.fuente['ruta']} respecto a {id_ref}: {exc}"
    if not errores:
        try:
            validarEvidenciasCohorte(alineados)
        except ValueError as exc:
            errores["alineacion/procedencia"] = str(exc)
    if errores:
        errores["cohorte"] = "Los OOF completos no permiten establecer una cohorte común inequívoca"
        return None, {}, errores
    return id_ref, {
        id_: alinearProbabilidades(datos, filas, referencia.vocabulario)
        for id_, (datos, filas) in alineados.items()
    }, errores


def _arraysEnsemble(id_: str, referencia: PrediccionesOOF, probabilidades: np.ndarray) -> dict:
    arrays = referencia.arrays
    rutas = arrays["rutas_imagenes"]
    return {
        **arrays,
        **arraysPredicciones(
            referencia.vocabulario, [id_], [rutas], [None], [probabilidades], [probabilidades],
            [probabilidades.argmax(axis=1)],
        ),
        "id_modelo": np.asarray([f"{id_}_f{fold:02d}" for fold in arrays["fold_validacion"]]),
    }


class ExperimentoCompararEnsembles(ExperimentoBase):
    def __init__(self, parametros: ParametrosCompararEnsembles) -> None:
        super().__init__(parametros)
        self.expansion = expandirEnsembles(
            parametros.predictores, parametros.ensembles_explicitos, parametros.combinaciones_automaticas,
        )
        self.destinos = {
            "resultados_folds": ("01_resultados_folds", "csv"),
            "ranking_ensembles": (GLOBAL, "csv"),
            RESUMEN: (GLOBAL, "json"),
        }
        for id_ in self.expansion.ensembles:
            self.destinos[f"resultados_{id_}"] = (ENSEMBLES, "json")
            self.destinos[f"predicciones_oof_{id_}"] = (ENSEMBLES, "npz")

    def obtenerSalidasPrevistas(self) -> dict[str, EspecificacionArtefacto]:
        return {clave: EspecificacionArtefacto(tipo=tipo) for clave, (_, tipo) in self.destinos.items()}

    def validarTiposEntradas(self, tipos: dict[str, str]) -> None:
        for candidato in self.parametros.predictores:
            alias = candidato.predicciones_oof
            if tipos.get(alias) != "npz":
                raise ValueError(f"{candidato.id} ({alias}): se esperaba npz, se recibió {tipos.get(alias)}")

    def ejecutar(self, contexto: ContextoExperimento) -> ResultadosCompararEnsembles:
        inicio = perf_counter()
        parametros, expansion = self.parametros, self.expansion
        plan = {
            "numero_predictores_candidatos": len(parametros.predictores),
            "numero_ensembles_explicitos": expansion.explicitos,
            "numero_ensembles_automaticos": expansion.automaticos,
            "numero_duplicados_eliminados": expansion.duplicados,
            "numero_ensembles_previstos": len(expansion.ensembles),
            "numero_artefactos_previstos": len(self.destinos),
        }
        print(
            f"    [ENSEMBLES] {len(parametros.predictores)} predictores | {expansion.explicitos} explícitos | "
            f"{expansion.automaticos} automáticos | {expansion.duplicados} duplicados | "
            f"{len(expansion.ensembles)} ensembles | {len(self.destinos)} artefactos previstos", flush=True,
        )
        if len(expansion.ensembles) >= 100:
            print("    [AVISO     ] Se evaluará un número elevado de combinaciones OOF.", flush=True)

        directorio = Path(contexto.directorio).resolve()
        publicados, fallidos, incidencias = {}, {}, {}

        def publicar(clave: str, datos, metadata: dict) -> str | None:
            carpeta, tipo = self.destinos[clave]
            ruta = directorio / carpeta / f"{clave}.{tipo}"
            try:
                if tipo == "json":
                    guardarDatosJSON(datos, ruta)
                elif tipo == "csv":
                    guardarCSV(datos, ruta)
                else:
                    guardarNPZ(datos, ruta)
                publicados[clave] = Artefacto(tipo=tipo, ruta=ruta, metadata=metadata)
                return str(ruta)
            except (OSError, ValueError) as exc:
                fallidos[clave] = ErrorArtefacto(tipo=tipo, error=f"{type(exc).__name__}: {exc}")
                return None

        individuales, oof, errores = _cargarPredictores(parametros, contexto.entradas)
        tiempo_carga = perf_counter() - inicio
        inicio_alineacion = perf_counter()
        id_ref, alineadas, errores_cohorte = _alinearCandidatos(oof)
        tiempo_alineacion = perf_counter() - inicio_alineacion
        incidencias.update({f"predictor/{id_}": error for id_, error in errores.items()})
        incidencias.update(errores_cohorte)
        referencia = oof.get(id_ref)
        folds = list(referencia.filas_folds) if referencia is not None else []
        evaluacion = parametros.evaluacion
        comunes = {
            "diagnostico": referencia.diagnostico if referencia is not None else None,
            "vocabulario": list(referencia.vocabulario) if referencia is not None else [],
            CLASES_EXPERIMENTALES: referencia.mapping if referencia is not None else {},
            "unidad_prediccion": "imagen", "folds": folds, "numero_folds": len(folds),
            "metrica_seleccion": evaluacion.metrica_seleccion,
            "metricas_habilitadas": list(evaluacion.metricasHabilitadas()),
        }

        def evaluar(resultado: dict, probabilidades: np.ndarray) -> None:
            resultado.update(evaluarPredicciones(referencia, probabilidades, evaluacion))
            if not resultado["valida_ranking"]:
                incidencias[f"{resultado['tipo']}/{resultado['id']}"] = resultado["motivo_exclusion_ranking"]

        for id_, resultado in individuales.items():
            if id_ in alineadas:
                evaluar(resultado, alineadas[id_])
            else:
                _bloquear(resultado, errores.get(id_) or errores_cohorte["cohorte"], folds)

        inicio_diversidad = perf_counter()
        diversidad = matricesDiversidad(
            alineadas, referencia.arrays["indices_etiquetas_reales"] if referencia is not None else np.array([]),
            tuple(comunes["vocabulario"]),
        )
        tiempo_diversidad = perf_counter() - inicio_diversidad
        ensembles = []
        for id_, miembros in expansion.ensembles.items():
            resultado = _resultado(id_, "ensemble", miembros)
            detalles = [{
                "id": m, "referencia_oof": individuales[m]["referencia_oof"],
                "id_configuracion": individuales[m].get("metadata_oof", {}).get("id_configuracion"),
                "metadata_oof": individuales[m].get("metadata_oof", {}),
            } for m in miembros]
            resultado.update(
                **comunes, id_ensemble=id_, metodo_agregacion=METODO, miembros_detalle=detalles,
            )
            ensembles.append(resultado)
            clave_oof = f"predicciones_oof_{id_}"
            if afectados := [m for m in miembros if m not in alineadas]:
                motivos = [f"{m}: {individuales[m]['motivo_exclusion_ranking']}" for m in afectados]
                motivo = f"{id_}: miembros OOF incompatibles o incompletos. " + " | ".join(motivos)
                _bloquear(resultado, motivo, folds)
                incidencias[f"ensemble/{id_}"] = motivo
                fallidos[clave_oof] = ErrorArtefacto(tipo="npz", error=motivo)
                continue
            inicio_votacion = perf_counter()
            probabilidades = softVotingUniforme([alineadas[m] for m in miembros])
            resultado["tiempo_agregacion_segundos"] = perf_counter() - inicio_votacion
            evaluar(resultado, probabilidades)
            resultado["diversidad"] = resumirDiversidad(diversidad, miembros)
            metadata = {
                **comunes, "version_formato": 1, "id_ensemble": id_, "id_configuracion": id_,
                "metodo_agregacion": METODO, "miembros": detalles, "oof_completa": True,
                "origen_folds": list(referencia.origen_folds.values()),
                "rutas_imagenes_referencia": individuales[id_ref]["referencia_oof"],
            }
            if ruta_oof := publicar(clave_oof, _arraysEnsemble(id_, referencia, probabilidades), metadata):
                resultado["artefactos"]["predicciones_oof"] = ruta_oof
            else:
                resultado.update(valida_ranking=False, motivo_exclusion_ranking=fallidos[clave_oof].error)
            del probabilidades

        resultados = [*individuales.values(), *ensembles]
        ranking, mejores = crearRanking(resultados, evaluacion.metrica_seleccion)
        for resultado in ensembles:
            id_ = resultado["id"]
            clave = f"resultados_{id_}"
            resultado["incidencias"] = [
                resultado["motivo_exclusion_ranking"],
            ] if resultado["motivo_exclusion_ranking"] else []
            resultado["artefactos"]["resultados"] = str(directorio / ENSEMBLES / f"{clave}.json")
            if publicar(clave, resultado, {**comunes, "id_ensemble": id_, "estado": resultado["estado"]}) is None:
                resultado["artefactos"].pop("resultados")
        invalidos = [r for r in resultados if not r["valida_ranking"]]
        filas = filasFolds(resultados)
        publicar("resultados_folds", pd.DataFrame(filas) if filas else pd.DataFrame(
            columns=(*COLUMNAS_CANDIDATO, *COLUMNAS_FOLD),
        ), comunes)
        publicar("ranking_ensembles", pd.DataFrame(filasRanking([*ranking, *invalidos])), comunes)

        figuras = []
        if parametros.graficos.habilitado:
            try:
                figuras = graficarComparacion(
                    ranking, diversidad, evaluacion.metrica_seleccion, parametros.graficos.max_configuraciones,
                    directorio / FIGURAS, contexto.mostrar_imagenes,
                )
            except (OSError, ValueError, RuntimeError) as exc:
                incidencias["graficos"] = str(exc)
        cohorte = None if referencia is None else {
            "predictor_referencia": id_ref, "artefacto": individuales[id_ref]["referencia_oof"],
            "numero_imagenes": len(referencia.probabilidades),
            "numero_pacientes": len(np.unique(referencia.arrays["id_paciente"])),
            "imagenes_por_fold": {str(f): len(filas) for f, filas in referencia.filas_folds.items()},
            "origen_folds": list(referencia.origen_folds.values()),
        }
        publicar(RESUMEN, {
            **comunes, **plan, **mejores, "parametros": parametros.model_dump(mode="json"),
            "cohorte_referencia": cohorte, "metodo_agregacion": METODO,
            "predictores_alineados": list(alineadas),
            "predictores_validos": [r["id"] for r in ranking if r["tipo"] == "individual"],
            "predictores_invalidos": [r["id"] for r in invalidos if r["tipo"] == "individual"],
            "numero_ensembles_evaluados": sum(r["estado"] == "completo" for r in ensembles),
            "numero_ensembles_validos": sum(r["valida_ranking"] for r in ensembles),
            "numero_ensembles_invalidos": sum(not r["valida_ranking"] for r in ensembles),
            "resultados_individuales": individuales,
            "ensembles": {r["id"]: {c: r.get(c) for c in (
                "miembros", "estado", "valida_ranking", "motivo_exclusion_ranking", "posicion_global",
                "posicion_ensembles", "artefactos",
            )} for r in ensembles},
            "diversidad": diversidad, "criterio_desempate": "orden_lexicografico_id",
            "figuras": [f"{FIGURAS}/{nombre}" for nombre in figuras], "incidencias": incidencias,
            "tiempos": {
                "carga_segundos": tiempo_carga, "alineacion_segundos": tiempo_alineacion,
                "diversidad_segundos": tiempo_diversidad, "total_segundos": perf_counter() - inicio,
            },
            "artefactos": {**{k: str(v.ruta) for k, v in publicados.items()}, RESUMEN: str(directorio / GLOBAL / f"{RESUMEN}.json")},
            "artefactos_fallidos": {k: v.model_dump() for k, v in fallidos.items()},
        }, comunes)
        return ResultadosCompararEnsembles(
            duracion=perf_counter() - inicio, artefactos=publicados, artefactos_fallidos=fallidos, incidencias=incidencias,
        )
