"""
Created on 09/12/2026
@author: Eric Medina

Compara cabezas diagnósticas sobre embeddings congelados mediante CV por paciente.
"""

from collections import defaultdict
import json
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from models.mod_artefactos import Artefacto, ErrorArtefacto, EspecificacionArtefacto
from models.mod_comparacion_congelados import ConfiguracionCongelada, expandirConfiguraciones
from models.mod_experimentos import ParametrosCompararModelosCongelados
from models.mod_resultados import ResultadosCompararModelosCongelados
from src.experimentos.contexto_experimento import ContextoExperimento
from src.experimentos.experimento_base import ExperimentoBase
from src.utils.archivos import guardarCSV, guardarDatosJSON
from src.utils.reproducibilidad import fijarSemilla, obtenerConfiguracionDeterminismo
from src.utils.utils_comparacion import agregarMetricas, claveRanking
from src.utils.utils_dataset import CLASES_EXPERIMENTALES, guardarNPZ
from src.utils.utils_entrenamiento import (
    FORMATO_CHECKPOINT_DIAGNOSTICO, construirClasificador, construirOptimizador, guardarCheckpoint,
    leerCheckpoint, obtenerSemillaEfectiva, perfilEntrada, pesosClasificacion, recorrerPerdidas, seleccionarDispositivo,
)
from src.utils.utils_evaluacion import arraysPredicciones, calcularMetricas

from .datos_comparacion_congelados import arraysFolds, extraerFolds, prepararFolds
from .resultados_comparacion_congelados import (
    filasFolds, filasRanking, graficarComparacion, ordenarRanking,
)


MODELOS = "01_resultados_modelos"
CONFIGURACIONES = "02_resultados_configuraciones"
GLOBAL = "03_comparacion_global"
FIGURAS = "04_figuras"
RESUMEN = "resumen_comparacion"
ERRORES_OPERACION = (OSError, ValueError, RuntimeError, EOFError, BadZipFile, UnpicklingError, MemoryError)


class PlanComparacion:
    """Usa los mismos grupos y claves para anunciar salidas y publicar pesos."""

    def __init__(self, parametros: ParametrosCompararModelosCongelados):
        self.configuraciones = expandirConfiguraciones(
            parametros.backbones, parametros.clasificadores, parametros.grid_entrenamiento,
        )
        self.folds = len(parametros.backbones[0].folds)
        self.estrategia = parametros.guardado_modelos.estrategia
        self.top_k = parametros.guardado_modelos.top_k
        self.destinos = {
            "resultados_folds": (MODELOS, "csv"),
            "ranking_configuraciones": (GLOBAL, "csv"),
            RESUMEN: (GLOBAL, "json"),
        }
        grupos = defaultdict(list)
        for configuracion in self.configuraciones:
            self.destinos[f"resultados_{configuracion.id}"] = (CONFIGURACIONES, "json")
            self.destinos[f"predicciones_oof_{configuracion.id}"] = (CONFIGURACIONES, "npz")
            grupos[self.grupo(configuracion)].append(configuracion)
        if self.estrategia != "ninguno":
            for grupo, configuraciones in grupos.items():
                limite = 1 if self.estrategia == "todos" else min(self.top_k, len(configuraciones))
                for posicion in range(1, limite + 1):
                    for fold in range(1, self.folds + 1):
                        self.destinos[self.claveModelo(grupo, posicion, fold)] = (f"{MODELOS}/modelos", "pt")
        if parametros.guardar_embeddings:
            for entrada in parametros.backbones:
                self.destinos[f"embeddings_{entrada.id}"] = (f"{CONFIGURACIONES}/embeddings", "npz")

    def grupo(self, configuracion: ConfiguracionCongelada) -> str:
        if self.estrategia == "todos":
            return configuracion.id
        if self.estrategia == "mejores_por_backbone":
            return configuracion.entrada
        if self.estrategia == "mejores_por_backbone_clasificador":
            return f"{configuracion.entrada}_{configuracion.clasificador.tipo}"
        return "global"

    def claveModelo(self, grupo: str, posicion: int, fold: int) -> str:
        prefijo = grupo if self.estrategia == "todos" else f"{grupo}_top{posicion:02d}"
        return f"modelo_{prefijo}_f{fold:02d}"


def _entrenarFold(
    fila: dict, configuracion: ConfiguracionCongelada, optimizador, embeddings, etiquetas, pacientes,
    folds, validacion, dispositivo, dimension_salida: int,
) -> nn.Module:
    hiperparametros = configuracion.entrenamiento
    fijarSemilla(fila["semilla_efectiva"], actualizar_entorno=False)
    indices_train = np.concatenate([fold.ids for fold in folds if fold.numero != validacion.numero])
    fila.update({"imagenes_train": len(indices_train), "pacientes_train": len(np.unique(pacientes[indices_train]))})
    pesos = torch.zeros(len(etiquetas), dtype=torch.float32)
    pesos[indices_train] = pesosClasificacion(
        pacientes[indices_train], etiquetas[indices_train],
        hiperparametros["ponderar_por_paciente"], hiperparametros["balancear_clases"],
    )
    inicio = perf_counter()
    cabeza = construirClasificador(configuracion.clasificador, embeddings.shape[1], dimension_salida).to(dispositivo)
    optim = construirOptimizador(optimizador, cabeza.parameters(), hiperparametros["learning_rate"], hiperparametros["weight_decay"])
    fila["parametros_entrenables"] = sum(p.numel() for p in cabeza.parameters() if p.requires_grad)
    perdidas = fila["historial"]["perdida_train"]
    batch = hiperparametros["batch_size"]
    lotes = DataLoader(
        Subset(TensorDataset(embeddings, torch.from_numpy(etiquetas), pesos), indices_train.tolist()),
        batch_size=batch, shuffle=True, generator=torch.Generator().manual_seed(fila["semilla_efectiva"]),
    )
    criterio = nn.CrossEntropyLoss(reduction="none")
    try:
        for _ in range(hiperparametros["epocas"]):
            perdidas.append(recorrerPerdidas(
                cabeza, lotes, criterio, dispositivo, optim, divisor_entrenamiento=min(batch, len(indices_train)),
            ))
    finally:
        fila["tiempo_entrenamiento_segundos"] = perf_counter() - inicio
        fila["epocas_completadas"] = len(perdidas)
    return cabeza


def _evaluarFold(cabeza, fila, embeddings, validacion, dispositivo, batch, vocabulario, metricas):
    inicio = perf_counter()
    try:
        cabeza.eval()
        logits, probs = [], []
        with torch.inference_mode():
            for lote in embeddings[validacion.ids[0]:validacion.ids[-1] + 1].split(batch):
                salida = cabeza(lote.to(dispositivo))
                if not torch.isfinite(salida).all():
                    raise ValueError("El clasificador produjo logits no finitos")
                logits.append(salida.cpu().numpy())
                probs.append(salida.softmax(dim=1).cpu().numpy())
        logits, probs = np.concatenate(logits), np.concatenate(probs)
        clases = probs.argmax(axis=1)
        fila["metricas"] = calcularMetricas(validacion.etiquetas, clases, probs, vocabulario, metricas)
    finally:
        fila["tiempo_evaluacion_segundos"] = perf_counter() - inicio
    return logits, probs, clases


class ExperimentoCompararModelosCongelados(ExperimentoBase):
    def __init__(self, parametros: ParametrosCompararModelosCongelados) -> None:
        super().__init__(parametros)
        self.parametros = parametros
        self.plan = PlanComparacion(parametros)

    def obtenerSalidasPrevistas(self) -> dict[str, EspecificacionArtefacto]:
        return {clave: EspecificacionArtefacto(tipo=tipo) for clave, (_, tipo) in self.plan.destinos.items()}

    def validarTiposEntradas(self, tipos: dict[str, str]) -> None:
        previstos = self.parametros.tiposEntradas()
        for alias, tipo in previstos.items():
            if tipos.get(alias) != tipo:
                raise ValueError(f"Tipo incorrecto para {alias}: se esperaba {tipo}, se recibió {tipos.get(alias)}")
        if adicionales := tipos.keys() - previstos.keys():
            raise ValueError(f"Entradas no previstas: {sorted(adicionales)}")

    def ejecutar(self, contexto: ContextoExperimento) -> ResultadosCompararModelosCongelados:
        inicio = perf_counter()
        parametros, plan = self.parametros, self.plan
        arquitecturas = {c.clasificador.model_dump_json() for c in plan.configuraciones}
        print(
            f"    [COMPARACIÓN] {len(parametros.backbones)} entradas | {len(arquitecturas)} arquitecturas | "
            f"{len(plan.configuraciones)} configuraciones | {plan.folds} folds | "
            f"{len(plan.configuraciones) * plan.folds} modelos | {len(plan.destinos)} artefactos previstos",
            flush=True,
        )
        self.validarTiposEntradas({alias: a.tipo for alias, a in contexto.entradas.items()})
        preparados, vocabulario, mapping = prepararFolds(parametros, contexto)
        dispositivo = seleccionarDispositivo(parametros.dispositivo_calculo)
        semilla = obtenerSemillaEfectiva(parametros.seed_especifica)
        metrica = parametros.evaluacion.metrica_seleccion
        comunes = {
            "diagnostico": parametros.diagnostico, "vocabulario": list(vocabulario),
            CLASES_EXPERIMENTALES: mapping, "unidad_prediccion": "imagen",
            "metrica_seleccion": metrica,
        }
        directorio = Path(contexto.directorio).resolve()
        directorio.mkdir(parents=True, exist_ok=True)
        publicados, fallidos, incidencias = {}, {}, {}

        def ruta(clave: str) -> Path:
            carpeta, extension = plan.destinos[clave]
            return directorio / carpeta / f"{clave}.{extension}"

        def fallar(clave: str, error: str) -> None:
            fallidos[clave] = ErrorArtefacto(tipo=plan.destinos[clave][1], error=error)

        def publicar(clave: str, datos, metadata: dict) -> Artefacto | None:
            destino = ruta(clave)
            tipo = plan.destinos[clave][1]
            try:
                if tipo == "npz":
                    guardarNPZ(datos, destino)
                elif tipo == "json":
                    guardarDatosJSON(datos, destino)
                elif tipo == "csv":
                    guardarCSV(pd.DataFrame(datos), destino)
                else:
                    guardarCheckpoint(datos, destino)
                artefacto = Artefacto(tipo=tipo, ruta=destino, metadata=metadata)
                publicados[clave] = artefacto
                return artefacto
            except ERRORES_OPERACION as exc:
                fallar(clave, f"{type(exc).__name__}: {exc}")
                return None

        # Las entradas equivalentes se procesan consecutivamente con la misma matriz en CPU.
        por_extraccion = defaultdict(list)
        for entrada in parametros.backbones:
            folds = preparados[entrada.id]
            perfil = json.dumps(perfilEntrada(folds[0].contrato), sort_keys=True)
            perfiles_recorte = tuple(
                json.dumps(fold.contrato.recorte_marco.model_dump(mode="json"), sort_keys=True)
                if fold.contrato.recorte_marco is not None else None for fold in folds
            )
            por_extraccion[(perfil, perfiles_recorte, tuple(fold.identidad_extraccion for fold in folds))].append(entrada)
        configuraciones_por_entrada = defaultdict(list)
        for configuracion in plan.configuraciones:
            configuraciones_por_entrada[configuracion.entrada].append(configuracion)
        top = defaultdict(list)
        resultados, extracciones, artefactos_embeddings = [], {}, {}
        with TemporaryDirectory(prefix=".modelos-", dir=directorio) as carpeta:
            temporal = Path(carpeta)
            for grupo in por_extraccion.values():
                principal = grupo[0]
                embeddings, informacion, error_extraccion = None, {}, None
                try:
                    vectores, informacion = extraerFolds(
                        principal, preparados[principal.id], dispositivo,
                        principal.batch_size_embeddings or parametros.batch_size_embeddings, parametros.num_workers,
                    )
                    embeddings = torch.cat(vectores)
                    del vectores
                except ERRORES_OPERACION as exc:
                    error_extraccion = f"{type(exc).__name__}: {exc}"
                    incidencias[f"extraccion_{principal.id}"] = error_extraccion
                extracciones[principal.id] = {
                    "entradas": [entrada.id for entrada in grupo], **informacion, "error": error_extraccion,
                }
                for entrada in grupo:
                    folds = preparados[entrada.id]
                    detalle = {
                        **comunes, "entrada_backbone": entrada.id, "backbone": entrada.backbone,
                        "preprocesamiento": perfilEntrada(folds[0].contrato),
                        "extraccion": principal.id, "origen_folds": [fold.fuente for fold in folds],
                        **{k: informacion[k] for k in ("pesos", "dimension_embedding") if k in informacion},
                    }
                    if parametros.guardar_embeddings:
                        clave = f"embeddings_{entrada.id}"
                        if embeddings is None:
                            fallar(clave, error_extraccion)
                        else:
                            artefacto = publicar(clave, {
                                **arraysFolds(folds), "embeddings": embeddings.numpy(), "vocabulario": np.asarray(vocabulario),
                            }, {**detalle, "version_formato": 1})
                            if artefacto is not None:
                                artefactos_embeddings[entrada.id] = str(artefacto.ruta)
                    for configuracion in configuraciones_por_entrada[entrada.id]:
                        resultado, estados = self._ejecutarConfiguracion(
                            configuracion, detalle, folds, embeddings, semilla, dispositivo, vocabulario,
                            error_extraccion, publicar, fallar, incidencias,
                        )
                        if entrada.id in artefactos_embeddings:
                            resultado["artefactos"][f"embeddings_{entrada.id}"] = artefactos_embeddings[entrada.id]
                        resultados.append(resultado)
                        self._seleccionarProvisional(configuracion, resultado, estados, top, temporal, incidencias)
                        del estados
                del embeddings
            resultados.sort(key=lambda r: int(r["id_configuracion"][1:]))
            ranking = ordenarRanking(resultados, metrica)
            checkpoints = self._publicarModelos(top, publicar, fallar)
        graficos = []
        if parametros.graficos.habilitado:
            try:
                graficos = graficarComparacion(
                    ranking, resultados, metrica, parametros.graficos.max_configuraciones,
                    directorio / FIGURAS, contexto.mostrar_imagenes,
                )
            except ERRORES_OPERACION as exc:
                incidencias["graficos"] = f"{type(exc).__name__}: {exc}"

        for resultado in resultados:
            clave = f"resultados_{resultado['id_configuracion']}"
            resultado["artefactos"][clave] = str(ruta(clave))
            publicar(clave, resultado, {
                **comunes, "id_configuracion": resultado["id_configuracion"], "estado": resultado["estado"],
            })
        invalidos = [r for r in resultados if not r["valida_ranking"]]
        publicar("resultados_folds", filasFolds(resultados), comunes)
        publicar("ranking_configuraciones", filasRanking([*ranking, *invalidos]), comunes)
        tiempo = perf_counter() - inicio
        filas = [fila for r in resultados for fila in r["resultados_folds"]]
        publicar(RESUMEN, {
            **comunes, "parametros": parametros.model_dump(mode="json"),
            "semilla": semilla, "semillas_folds": [self._semillaFold(semilla, fold) for fold in range(1, plan.folds + 1)],
            "determinismo": obtenerConfiguracionDeterminismo(), "dispositivo": str(dispositivo),
            "numero_backbones": len(parametros.backbones), "numero_arquitecturas": len(arquitecturas),
            "numero_configuraciones": len(resultados), "numero_folds": plan.folds,
            "entrenamientos_previstos": len(filas),
            "entrenamientos_completados": sum(f["estado_entrenamiento"] == "completo" for f in filas),
            "entrenamientos_fallidos": sum(f["estado_entrenamiento"] == "fallido" for f in filas),
            "entrenamientos_bloqueados": sum(f["estado_entrenamiento"] == "bloqueado" for f in filas),
            "evaluaciones_fallidas": sum(f.get("estado_evaluacion") == "fallido" for f in filas),
            "tiempo_total_segundos": tiempo,
            "tiempo_extraccion_segundos": sum(e.get("tiempo_extraccion_segundos", 0) for e in extracciones.values()),
            "tiempo_entrenamiento_segundos": sum(f.get("tiempo_entrenamiento_segundos", 0) for f in filas),
            "tiempo_evaluacion_segundos": sum(f.get("tiempo_evaluacion_segundos", 0) for f in filas),
            "extracciones": extracciones,
            "mejor_global": ranking[0]["id_configuracion"] if ranking else None,
            "mejores_por_backbone": {
                r["entrada_backbone"]: r["id_configuracion"] for r in ranking if r["posicion_backbone"] == 1
            },
            "mejores_por_backbone_clasificador": {
                entrada.id: {
                    r["clasificador"]["tipo"]: r["id_configuracion"] for r in ranking
                    if r["entrada_backbone"] == entrada.id and r["posicion_backbone_clasificador"] == 1
                } for entrada in parametros.backbones
            },
            "criterio_desempate": "orden_lexicografico_id_configuracion",
            "guardado_modelos": parametros.guardado_modelos.model_dump(),
            "checkpoints": checkpoints, "figuras": [f"{FIGURAS}/{nombre}" for nombre in graficos],
            "incidencias": incidencias, "artefactos_fallidos": {k: v.model_dump() for k, v in fallidos.items()},
            "artefactos": {**{k: str(v.ruta) for k, v in publicados.items()}, RESUMEN: str(ruta(RESUMEN))},
        }, comunes)
        return ResultadosCompararModelosCongelados(
            duracion=perf_counter() - inicio, artefactos=publicados, artefactos_fallidos=fallidos, incidencias=incidencias,
        )

    @staticmethod
    def _semillaFold(semilla: int, fold: int) -> int:
        return (semilla + fold - 1) % (2**32)

    def _ejecutarConfiguracion(
        self, configuracion, detalle, folds, embeddings, semilla, dispositivo, vocabulario,
        error_extraccion, publicar, fallar, incidencias,
    ) -> tuple[dict, dict]:
        parametros = self.parametros
        metricas = parametros.evaluacion.metricasHabilitadas()
        metrica = parametros.evaluacion.metrica_seleccion
        id_configuracion = configuracion.id
        clasificador = configuracion.clasificador.model_dump(mode="json")
        resultado = {
            **detalle, "id_configuracion": id_configuracion, "clasificador": clasificador,
            "hiperparametros": configuracion.entrenamiento, "optimizador": parametros.optimizador.model_dump(mode="json"),
            "resultados_folds": [], "artefactos": {}, "checkpoints": {},
        }
        etiquetas = np.concatenate([fold.etiquetas for fold in folds])
        pacientes = np.concatenate([fold.pacientes for fold in folds])
        estados, oof, evaluados = {}, [], []
        for fold in folds:
            numero = fold.numero
            id_modelo = f"{id_configuracion}_f{numero:02d}"
            fila = {
                "fold": numero, "id_modelo": id_modelo, "semilla_efectiva": self._semillaFold(semilla, numero),
                "imagenes_validacion": len(fold.ids), "pacientes_validacion": len(np.unique(fold.pacientes)),
                "estado": "fallido", "estado_entrenamiento": "bloqueado", "historial": {"perdida_train": []},
            }
            resultado["resultados_folds"].append(fila)
            if embeddings is None:
                fila["error"] = error_extraccion
                continue
            fila["estado_entrenamiento"] = "fallido"
            try:
                cabeza = _entrenarFold(
                    fila, configuracion, parametros.optimizador, embeddings, etiquetas, pacientes, folds, fold,
                    dispositivo, len(vocabulario),
                )
                fila["estado_entrenamiento"] = "completo"
                fila["estado_evaluacion"] = "fallido"
                try:
                    if self.plan.estrategia != "ninguno":
                        estados[numero] = {k: v.detach().cpu() for k, v in cabeza.state_dict().items()}
                    predicciones = _evaluarFold(
                        cabeza, fila, embeddings, fold, dispositivo, configuracion.entrenamiento["batch_size"],
                        vocabulario, metricas,
                    )
                finally:
                    del cabeza
            except ERRORES_OPERACION as exc:
                fila["error"] = f"{type(exc).__name__}: {exc}"
                incidencias[id_modelo] = f"Entrada {detalle['entrada_backbone']}, fold {numero}: {fila['error']}"
                continue
            fila.update(estado="completo", estado_evaluacion="completo")
            evaluados.append(fold)
            oof.append(predicciones)

        agregadas = agregarMetricas(resultado["resultados_folds"], metricas, vocabulario)
        completa = len(evaluados) == len(folds)
        valida = completa and agregadas[metrica]["folds_validos"] == len(folds)
        resultado.update({
            "resultados_agregados": agregadas, "valida_ranking": valida,
            "tiempos": {
                campo: sum(f.get(campo, 0) for f in resultado["resultados_folds"])
                for campo in ("tiempo_entrenamiento_segundos", "tiempo_evaluacion_segundos")
            },
            "estado": "completa" if completa else "parcial" if evaluados else "fallida",
        })
        if completa and not valida:
            incidencias[id_configuracion] = f"{metrica}: métrica de selección indefinida en uno o más folds"
        clave = f"predicciones_oof_{id_configuracion}"
        if oof:
            logits, probabilidades, predicciones = [
                np.concatenate(bloques) for bloques in zip(*oof, strict=True)
            ]
            arrays = arraysFolds(evaluados)
            artefacto = publicar(clave, {
                **arrays,
                **arraysPredicciones(vocabulario, [id_configuracion], [arrays["rutas_imagenes"]], [logits],
                                     [probabilidades], [probabilidades], [predicciones]),
                "id_modelo": np.concatenate([
                    np.full(len(fold.ids), f"{id_configuracion}_f{fold.numero:02d}") for fold in evaluados
                ]),
            }, {
                **detalle, "version_formato": 1, "id_configuracion": id_configuracion, "oof_completa": completa,
                "clasificador": clasificador, "hiperparametros": resultado["hiperparametros"],
                "optimizador": resultado["optimizador"], "semilla_base": semilla,
                "semillas_folds": {str(fila["fold"]): fila["semilla_efectiva"] for fila in resultado["resultados_folds"]},
                "folds": [fold.numero for fold in folds],
            })
            if artefacto is not None:
                resultado["artefactos"][clave] = str(artefacto.ruta)
        else:
            fallar(clave, error_extraccion or "Ningún fold produjo predicciones de validación")
        resultado["motivo_exclusion_ranking"] = (
            None if valida else "folds_incompletos" if not completa else "metrica_seleccion_indefinida"
        )
        return resultado, {"pesos": estados, "folds": folds}

    def _seleccionarProvisional(self, configuracion, resultado, estados, top, temporal, incidencias) -> None:
        plan = self.plan
        if plan.estrategia == "ninguno" or (plan.estrategia != "todos" and not resultado["valida_ranking"]):
            return
        grupo = plan.grupo(configuracion)
        candidatos = top[grupo]
        if plan.estrategia != "todos":
            metrica = self.parametros.evaluacion.metrica_seleccion
            clave = claveRanking(resultado, metrica)
            if len(candidatos) == plan.top_k and clave >= claveRanking(candidatos[-1][0], metrica):
                return
        temporales = {}
        for numero, estado in estados["pesos"].items():
            fold = estados["folds"][numero - 1]
            fila = resultado["resultados_folds"][numero - 1]
            metadata = {
                "tipo_modelo": f"nn_{configuracion.clasificador.tipo}",
                "tipo_tarea": "clasificacion_binaria" if len(resultado["vocabulario"]) == 2 else "clasificacion_multiclase",
                **{campo: resultado[campo] for campo in (
                    "diagnostico", "unidad_prediccion", "vocabulario", CLASES_EXPERIMENTALES,
                    "backbone", "pesos", "dimension_embedding", "clasificador",
                )},
                "dimension_salida": len(resultado["vocabulario"]),
                "preprocesamiento": fold.contrato.model_dump(mode="json", exclude_none=True),
                "metadata_entrenamiento": {
                    **{campo: resultado[campo] for campo in ("id_configuracion", "entrada_backbone", "hiperparametros", "optimizador")},
                    "fold_validacion": numero, "semilla_efectiva": fila["semilla_efectiva"],
                    "datos_train": [f.fuente for f in estados["folds"] if f.numero != numero],
                    "datos_validacion": fold.fuente,
                },
            }
            ruta = temporal / f"{fila['id_modelo']}.pt"
            try:
                guardarCheckpoint({
                    "version_formato": FORMATO_CHECKPOINT_DIAGNOSTICO, "metadata": metadata, "estado_cabeza": estado,
                }, ruta)
                temporales[numero] = ruta
            except ERRORES_OPERACION as exc:
                incidencias[f"checkpoint_{fila['id_modelo']}"] = f"{type(exc).__name__}: {exc}"
        candidatos.append((resultado, temporales))
        if plan.estrategia != "todos":
            candidatos.sort(key=lambda candidato: claveRanking(candidato[0], metrica))
            if len(candidatos) > plan.top_k:
                _, descartados = candidatos.pop()
                for ruta in descartados.values():
                    try:
                        ruta.unlink()
                    except OSError as exc:
                        incidencias[f"limpieza_{ruta.stem}"] = f"{type(exc).__name__}: {exc}"

    def _publicarModelos(self, top, publicar, fallar) -> dict:
        checkpoints = {}
        plan = self.plan
        cubiertos = set()
        for grupo, candidatos in top.items():
            for posicion, (resultado, temporales) in enumerate(candidatos, 1):
                for fila in resultado["resultados_folds"]:
                    fold = fila["fold"]
                    clave = plan.claveModelo(grupo, posicion, fold)
                    cubiertos.add(clave)
                    if fold not in temporales:
                        fallar(clave, fila.get("error") or "No se pudo conservar el checkpoint provisional")
                        continue
                    metadata = {
                        **{campo: resultado[campo] for campo in (
                            "id_configuracion", "entrada_backbone", "diagnostico", "backbone", "vocabulario", CLASES_EXPERIMENTALES,
                        )},
                        "id_modelo": fila["id_modelo"], "fold_validacion": fold, "posicion_guardado": posicion,
                        **{campo: resultado.get(campo) for campo in (
                            "posicion_global", "posicion_backbone", "posicion_backbone_clasificador",
                        )},
                    }
                    try:
                        contenido = leerCheckpoint(temporales[fold])
                        contenido["metadata"]["metadata_entrenamiento"]["salida"] = {"clave": clave, **metadata}
                    except ERRORES_OPERACION as exc:
                        fallar(clave, f"{type(exc).__name__}: {exc}")
                        continue
                    artefacto = publicar(clave, contenido, metadata)
                    if artefacto is not None:
                        fila["checkpoint"] = clave
                        resultado["checkpoints"][clave] = {**metadata, "ruta": str(artefacto.ruta)}
                        resultado["artefactos"][clave] = str(artefacto.ruta)
                        checkpoints[clave] = resultado["checkpoints"][clave]
        for clave, (_, tipo) in plan.destinos.items():
            if tipo == "pt" and clave not in cubiertos:
                fallar(clave, "No hay una configuración válida para esta posición del ranking")
        return checkpoints
