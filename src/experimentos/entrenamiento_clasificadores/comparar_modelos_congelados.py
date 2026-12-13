"""Compara cabezas Linear y MLP con embeddings congelados y folds comunes de BRISC."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from models.mod_artefactos import ErrorArtefacto
from models.mod_comparacion_congelados import expandirConfiguraciones
from models.mod_entrenamiento_brisc import ConfiguracionGanadoraBRISC
from models.mod_experimentos import ENTRADAS_PREPROCESADAS_BRISC, GANADORA_BRISC
from models.mod_resultados import ResultadosCompararModelosCongelados
from src.experimentos.experimento_base import ExperimentoBase
from src.utils.ajuste_brisc import ajustarCabeza, predecirCabeza, publicarCheckpointBRISC
from src.utils.archivos import guardarDatosJSON
from src.utils.datos_entrenamiento_brisc import cargarTrain, publicar, salidas, validarTipos
from src.utils.graficos_entrenamiento_brisc import graficarCV
from src.utils.metricas_brisc import BMC, COSTE_PRINCIPAL, calcularBMC, evaluarBRISC, matrizConfusionBRISC, matrizCostes
from src.utils.preprocesamiento_brisc import cargarPreprocesado, embeddingsPreparados
from src.utils.resultados_cv_brisc import SALIDAS_CV, guardarOOF, publicarCV, rankingBRISC, resumirCV, sensibilidadCostes
from src.utils.utils_dataset import guardarNPZ
from src.utils.utils_entrenamiento import crearBackbone, seleccionarDispositivo

TIPOS = {**SALIDAS_CV, GANADORA_BRISC: "json", "resumen_comparacion": "json"}
ERRORES_DE_AJUSTE = (OSError, ValueError, RuntimeError, MemoryError)


def seleccionarCheckpoints(ranking, politica):
    """Aplica la misma ordenación BMC del ranking a la política de retención."""
    if politica.estrategia == "ninguno":
        return []
    if politica.estrategia == "todos":
        return [r["id_configuracion"] for r in ranking]
    campos = {
        "mejores_globales": (), "mejores_por_backbone": ("backbone",),
        "mejores_por_backbone_clasificador": ("backbone", "clasificador"),
    }[politica.estrategia]
    cuentas, ids = {}, []
    for r in ranking:
        grupo = tuple(r[c] for c in campos)
        n = cuentas.get(grupo, 0)
        if n < politica.top_k:
            ids.append(r["id_configuracion"])
            cuentas[grupo] = n + 1
    return ids


def _entrenarFold(configuracion, embeddings, datos, fold, semilla, dispositivo):
    inicio = perf_counter()
    train, validacion = datos.indices(fold)
    h = configuracion.entrenamiento
    cabeza, historial = ajustarCabeza(embeddings[train], datos.etiquetas[train], configuracion.clasificador,
                                      h, semilla, dispositivo)
    logits, probabilidades = predecirCabeza(cabeza, embeddings[validacion], dispositivo, h.batch_size)
    _, probabilidades_train = predecirCabeza(cabeza, embeddings[train], dispositivo, h.batch_size)
    matriz_train = matrizConfusionBRISC(datos.etiquetas[train], probabilidades_train.argmax(axis=1))
    resultado = {
        "fold": fold, "semilla": semilla, "estado": "completo", "n_train": len(train), "n_validacion": len(validacion),
        "historial": historial, "bmc_train": calcularBMC(matriz_train)["valor"],
        "metricas": evaluarBRISC(datos.etiquetas[validacion], probabilidades.argmax(axis=1), probabilidades),
        "segundos": perf_counter() - inicio,
    }
    return resultado, (validacion, probabilidades, logits), cabeza


def _compararConfiguracion(configuracion, identidad, embeddings, datos, contexto, dispositivo, oof_dir, guardar):
    folds, bloques, estados = [], {}, {}
    for fold in sorted(set(datos.folds.tolist())):
        semilla = (contexto.semilla_efectiva + fold) % (2**32)
        try:
            fila, bloque, cabeza = _entrenarFold(configuracion, embeddings, datos, fold, semilla, dispositivo)
        except ERRORES_DE_AJUSTE as error:
            folds.append({"fold": fold, "semilla": semilla, "estado": "fallido", "error": str(error)})
            continue
        folds.append(fila)
        bloques[fold] = bloque
        if guardar:
            estados[fold] = {k: v.detach().cpu() for k, v in cabeza.state_dict().items()}
        del cabeza
    oof = guardarOOF(datos, bloques, identidad, oof_dir) if len(bloques) == len(folds) else None
    return {
        "folds": folds, "oof": oof, "resumen": resumirCV(identidad, folds, oof, len(folds)),
        "arquitectura": configuracion.clasificador.model_dump(mode="json"),
        "hiperparametros": configuracion.entrenamiento.model_dump(mode="json"),
        "optimizador": "AdamW",
    }, estados


def _configuracionSeleccionada(configuracion, entrada, detalle, perfil, pesos, batch_size):
    resumen = detalle["resumen"]
    return ConfiguracionGanadoraBRISC(
        id_configuracion=configuracion.id, entrada_backbone=entrada.id, preprocesamiento=perfil.contrato,
        sha256_preprocesamiento=perfil.sha256_contrato, pesos=pesos, clasificador=configuracion.clasificador,
        hiperparametros=configuracion.entrenamiento, batch_size_embeddings=batch_size,
        matriz_costes=matrizCostes().tolist(), bmc_media=resumen["bmc_media"],
        bmc_desviacion=resumen["bmc_desviacion"], f1_macro_media=resumen["f1_macro_media"],
    )


def _resumenComparacion(ranking, detalles, perfiles, incidencias, origen):
    estados = ("completa", "incompleta", "fallida")
    por_backbone = {}
    for detalle in detalles.values():
        fila = detalle["resumen"]
        estado = fila["estado"]
        if estado == "incompleta" and fila["folds_completos"] == 0:
            estado = "fallida"
        por_backbone.setdefault(fila["backbone"], Counter())[estado] += 1
    totales = {estado: sum(c[estado] for c in por_backbone.values()) for estado in estados}
    completa = bool(ranking) and len(ranking) == len(detalles)
    mejores_backbones, por_cabeza, por_entrada_cabeza = {}, {}, {}
    for fila in ranking:
        mejores_backbones.setdefault(fila["backbone"], fila)
        por_cabeza.setdefault(fila["clasificador"], fila)
        por_entrada_cabeza.setdefault(f"{fila['entrada_backbone']}/{fila['clasificador']}", fila)
    return {
        "metrica_principal": BMC, "direccion": "minimizar", "penalizacion_principal": COSTE_PRINCIPAL,
        "desempates": ["f1_macro_media descendente", "id_configuracion ascendente"],
        "ganadora": ranking[0] if ranking else None, "configuraciones_completas": len(ranking),
        "comparacion_completa": completa,
        "estado_comparacion": "completa" if completa else "parcial" if ranking else "fallida",
        "configuraciones_previstas": len(detalles),
        "configuraciones_incompletas": totales["incompleta"],
        "configuraciones_fallidas": totales["fallida"],
        "cobertura_por_backbone": {
            nombre: {"previstas": c.total(), "completas": c["completa"],
                     "incompletas": c["incompleta"], "fallidas": c["fallida"]}
            for nombre, c in por_backbone.items()
        },
        "backbones_sin_configuracion_completa": [b for b, c in por_backbone.items() if not c["completa"]],
        "mejor_por_backbone": mejores_backbones, "mejor_por_cabeza": por_cabeza,
        "mejor_por_entrada_y_cabeza": por_entrada_cabeza, "perfiles": perfiles, "incidencias": incidencias,
        "procedencia": origen, "limitacion": "Los mismos folds intervienen en el grid y la estimación OOF de la ganadora.",
    }


class ExperimentoCompararModelosCongelados(ExperimentoBase):
    def validarTiposEntradas(self, tipos):
        validarTipos(self.parametros.tiposEntradas(), tipos)

    def obtenerSalidasPrevistas(self):
        tipos = dict(TIPOS)
        if self.parametros.graficos.habilitado:
            tipos["graficos"] = "directorio"
        if self.parametros.guardar_embeddings:
            tipos["embeddings"] = "directorio"
        if self.parametros.guardado_modelos.estrategia != "ninguno":
            tipos["checkpoints"] = "directorio"
        return salidas(tipos)

    def ejecutar(self, contexto):
        inicio = perf_counter()
        if contexto.semilla_efectiva is None:
            raise ValueError("El pipeline debe proporcionar la semilla efectiva")
        datos = cargarTrain(contexto, con_folds=True)
        parametros = self.parametros
        base = Path(contexto.directorio)
        oof_dir = base / "predicciones_oof"
        oof_dir.mkdir()
        dispositivo = seleccionarDispositivo(parametros.dispositivo_calculo)
        candidatas = expandirConfiguraciones(parametros.backbones, parametros.clasificadores, parametros.grid_entrenamiento)
        guardar = parametros.guardado_modelos.estrategia != "ninguno"
        detalles, selecciones, perfiles, incidencias = {}, {}, {}, {}
        extraidos = {}
        with TemporaryDirectory(dir=base, prefix=".cabezas-") as carpeta:
            temporal = Path(carpeta)
            for entrada in parametros.backbones:
                grupo = [c for c in candidatas if c.entrada == entrada.id]
                self._procesarEntrada(entrada, grupo, datos, contexto, dispositivo, base, oof_dir, guardar, temporal,
                                      detalles, selecciones, perfiles, incidencias, extraidos)
            ranking = rankingBRISC([d["resumen"] for d in detalles.values()])
            if guardar:
                destino = base / "checkpoints"
                destino.mkdir()
                for clave in seleccionarCheckpoints(ranking, parametros.guardado_modelos):
                    (temporal / clave).replace(destino / clave)

        artefactos, fallidos = self._publicar(base, datos.origen, detalles, ranking, selecciones,
                                             perfiles, incidencias, contexto)
        return ResultadosCompararModelosCongelados(duracion=perf_counter() - inicio, artefactos=artefactos,
                                                     artefactos_fallidos=fallidos, incidencias=incidencias)

    def _procesarEntrada(self, entrada, grupo, datos, contexto, dispositivo, base, oof_dir, guardar, temporal,
                         detalles, selecciones, perfiles, incidencias, extraidos):
        parametros = self.parametros
        batch_size = entrada.batch_size_embeddings or parametros.batch_size_embeddings
        t0 = perf_counter()
        identidad = {"backbone": entrada.backbone, "entrada_backbone": entrada.id}
        try:
            entradas = {clave: contexto.entradas[getattr(entrada, clave)] for clave in ENTRADAS_PREPROCESADAS_BRISC}
            perfil = cargarPreprocesado(entradas, datos, backbone=entrada.backbone, pesos=entrada.pesos)
            clave_perfil = perfil.sha256_contrato
            if clave_perfil in extraidos:
                embeddings, dimension, pesos, batch_size, id_extraccion = extraidos[clave_perfil]
                segundos_extraccion = None
            else:
                backbone, dimension, pesos = crearBackbone(entrada.backbone, dispositivo, identificador_pesos=perfil.contrato.pesos)
                inicio_extraccion = perf_counter()
                try:
                    embeddings = embeddingsPreparados(backbone, dimension, perfil, dispositivo, batch_size, parametros.num_workers)
                finally:
                    del backbone
                segundos_extraccion = perf_counter() - inicio_extraccion
                id_extraccion = entrada.id
                extraidos[clave_perfil] = embeddings, dimension, pesos, batch_size, id_extraccion
            perfiles[entrada.id] = {
                **identidad, "pesos": pesos, "sha256_preprocesamiento": perfil.sha256_contrato,
                "segundos_preparacion_embeddings": perf_counter() - t0,
                "segundos_extraccion_embeddings": segundos_extraccion,
                "entrada_extraccion": id_extraccion,
                "dimension_embedding": dimension, "batch_size_embeddings": batch_size,
            }
            if parametros.guardar_embeddings:
                ruta_embeddings = base / "embeddings" / f"{id_extraccion}.npz"
                perfiles[entrada.id]["archivo_embeddings"] = ruta_embeddings.name
            if parametros.guardar_embeddings and not ruta_embeddings.is_file():
                metadata = json.dumps({"version": 1, **perfiles[entrada.id], "procedencia": datos.origen,
                                       "preprocesamiento": perfil.contrato.model_dump(mode="json")})
                guardarNPZ({"relative_path": np.asarray(datos.rutas), "embeddings": embeddings.numpy(),
                            "metadata": np.asarray(metadata)}, ruta_embeddings)
        except ERRORES_DE_AJUSTE as error:
            for c in grupo:
                id_c = c.id
                incidencias[id_c] = str(error)
                detalles[id_c] = {
                    "folds": [{"fold": fold, "estado": "fallido", "error": str(error)}
                              for fold in sorted(set(datos.folds.tolist()))],
                    "oof": None, "resumen": {"id_configuracion": id_c, **identidad,
                                             "clasificador": c.clasificador.tipo, "estado": "incompleta",
                                             "folds_completos": 0, "folds_previstos": len(set(datos.folds.tolist()))},
                }
            return

        for c in grupo:
            id_c = c.id
            ident = {"id_configuracion": id_c, **identidad, "clasificador": c.clasificador.tipo}
            detalle, estados = _compararConfiguracion(c, ident, embeddings, datos, contexto, dispositivo, oof_dir, guardar)
            detalles[id_c] = detalle
            if detalle["resumen"]["estado"] != "completa":
                incidencias[id_c] = "; ".join(f"Fold {f['fold']}: {f['error']}" for f in detalle["folds"] if f["estado"] == "fallido")
                continue
            seleccion = _configuracionSeleccionada(c, entrada, detalle, perfil, pesos, batch_size)
            selecciones[id_c] = seleccion
            if guardar:
                for fila in detalle["folds"]:
                    fold = fila["fold"]
                    publicarCheckpointBRISC(temporal / id_c / f"fold_{fold:02d}.pt", estados[fold],
                                            seleccion, dimension, fila["semilla"], fold)

    def _publicar(self, base, origen, detalles, ranking, selecciones, perfiles, incidencias, contexto):
        sensibilidad = sensibilidadCostes(ranking, detalles)
        artefactos = publicarCV(base, origen, detalles, ranking, sensibilidad)
        fallidos = {}
        resumen = base / "resumen_comparacion.json"
        cobertura = _resumenComparacion(ranking, detalles, perfiles, incidencias, origen)
        guardarDatosJSON(cobertura, resumen)
        artefactos["resumen_comparacion"] = publicar("json", resumen, origen)
        if ranking:
            seleccion = selecciones[ranking[0]["id_configuracion"]]
            ruta = base / f"{GANADORA_BRISC}.json"
            guardarDatosJSON(seleccion.model_dump(mode="json"), ruta)
            artefactos[GANADORA_BRISC] = publicar("json", ruta, {
                **origen, "comparacion_completa": cobertura["comparacion_completa"],
                "backbones_sin_configuracion_completa": cobertura["backbones_sin_configuracion_completa"],
            })
        else:
            fallidos[GANADORA_BRISC] = ErrorArtefacto(tipo="json", error="Ninguna configuración completó todos los folds")
        if self.parametros.graficos.habilitado and ranking:
            graficarCV(ranking, detalles, sensibilidad, contexto, self.parametros.graficos.max_configuraciones, perfiles=perfiles)

        for clave in ("graficos", "embeddings", "checkpoints"):
            if clave in self.obtenerSalidasPrevistas():
                ruta = base / clave
                if ruta.is_dir() and any(ruta.iterdir()):
                    artefactos[clave] = publicar("directorio", ruta, origen)
                else:
                    fallidos[clave] = ErrorArtefacto(tipo="directorio", error="No se produjeron archivos para esta salida")
        return artefactos, fallidos
