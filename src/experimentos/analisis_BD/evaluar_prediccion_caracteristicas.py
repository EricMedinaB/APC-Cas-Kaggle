"""
Created on 04/12/2026
@author: Eric Medina

Evaluación por imagen de una sonda lineal auxiliar de clasificación o regresión.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from models.mod_artefactos import Artefacto, ErrorArtefacto, EspecificacionArtefacto
from models.mod_experimentos import ENTRADAS_EVALUAR_CARACTERISTICAS, ParametrosEvaluarPrediccionCaracteristicas
from models.mod_resultados import ResultadosEvaluarPrediccionCaracteristicas
from src.experimentos.contexto_experimento import ContextoExperimento
from src.experimentos.experimento_base import ExperimentoBase
from src.utils.archivos import guardarTexto
from src.utils.reproducibilidad import obtenerConfiguracionDeterminismo, sha256Archivo
from src.utils.utils_dataset import CARACTERISTICAS_INVARIANTES, guardarNPZ, huellasPacientes, interpretarMetadatos, leerNPZCanonico
from src.utils.utils_entrenamiento import (
    cargarContratoPreprocesamiento, convertirEdadAnios, leerIntegridadPublicada, obtenerSemillaEfectiva, resolverRutaImagen,
    validarArchivosImagen, validarCompatibilidadPreprocesamiento, validarOrigenesDisjuntos,
)
from src.utils.utils_evaluacion import (
    UNIDADES_REGRESION, analizarPrediccionesRegresion, analizarResiduosRegresion,
    coloresModelos, graficarAnalisisRegresion, graficarCobertura, graficarComparacionModalidades,
    graficarComparativaGeneral, graficarMetrica, graficarMetricasRegresion,
)
from src.utils.utils_modalidades_evaluacion import (
    AGREGADA, PONDERADA, PREDICCIONES_PACIENTE, arraysPacientes, documentoModalidades,
    evaluarModalidades, prepararPoblaciones,
)
from src.utils.utils_modelos import cargarModeloCaracteristica, tipoTareaCaracteristica

VERSION_EVALUACION = 1
COBERTURA = "cobertura_evaluacion"
RESUMEN = "resumen_evaluacion"
ERRORES_OPERACION = (OSError, ValueError, RuntimeError, TypeError, KeyError, EOFError, MemoryError, UnpicklingError)


def _verificarFuente(artefacto: Artefacto, referencia: dict) -> None:
    if not artefacto.ruta.is_file():
        raise FileNotFoundError(f"No existe el archivo de entrada: {artefacto.ruta}")
    digest = sha256Archivo(artefacto.ruta)
    importacion = artefacto.metadata.get("framework_importacion", {})
    anterior = artefacto.metadata.get("framework_importacion_anterior", {})
    if not isinstance(importacion, dict) or not isinstance(anterior, dict):
        raise ValueError(f"Procedencia de importación inválida: {artefacto.ruta}")
    if any(datos.get("sha256") not in (None, digest) for datos in (artefacto.metadata, importacion, anterior)):
        raise ValueError(f"El SHA-256 no coincide con el publicado: {artefacto.ruta}")
    referencia["sha256"] = digest


def _origenEntrenamiento(artefacto: Artefacto, referencia: dict, clave: str) -> set[tuple[Path, int]]:
    """Identifica directorio e ID del productor, también para copias del importador."""
    registros = [
        artefacto.metadata[campo] for campo in ("framework_importacion", "framework_importacion_anterior")
        if campo in artefacto.metadata
    ]
    if registros:
        return {
            (Path(r["ruta_run_origen"]).resolve() / "Resultados" / f"prediccion_caracteristicas_{identificador}",
             identificador)
            for r in registros
            if r.get("clave_origen") == clave and type(identificador := r.get("id_experimento_origen")) is int
        }
    if referencia["clave"] != clave:
        return set()
    return {(artefacto.ruta.resolve().parent, referencia["id_experimento"])}


def _verificarResumen(entradas: dict[str, Artefacto], fuentes: dict, metadata: dict) -> tuple[dict, str]:
    artefacto = entradas["resumen_entrenamiento"]
    modelo = entradas["modelo"]
    resumen = json.loads(artefacto.ruta.read_text(encoding="utf-8"))
    if not isinstance(resumen, dict):
        raise ValueError("El resumen de entrenamiento debe ser un objeto JSON")
    declaracion = resumen.get("modelo")
    if not isinstance(declaracion, dict) or not {"caracteristica", "backbone"} <= declaracion.keys():
        raise ValueError("El resumen de entrenamiento carece de información del modelo")
    for datos in (declaracion, artefacto.metadata):
        for campo in (
            "caracteristica", "backbone", "tipo_tarea", "pesos", "dimension_embedding",
            "dimension_salida", "vocabulario", "normalizacion_edad", "preprocesamiento",
        ):
            if campo not in datos:
                continue
            declarado, efectivo = datos[campo], metadata.get(campo)
            if campo == "tipo_tarea":
                dimension = metadata["dimension_salida"]
                declarado, efectivo = tipoTareaCaracteristica(declarado, dimension), tipoTareaCaracteristica(efectivo, dimension)
            if campo == "vocabulario":
                declarado, efectivo = json.dumps(declarado), json.dumps(efectivo)
            if declarado != efectivo:
                raise ValueError(f"El {campo} del resumen de entrenamiento no coincide con el checkpoint")

    resultado = resumen.get("resultado", {})
    entrenamiento = resumen.get("entrenamiento", {})
    if not isinstance(resultado, dict) or not isinstance(entrenamiento, dict):
        raise ValueError("El resumen de entrenamiento contiene metadatos de entrenamiento inválidos")
    if resultado.get("checkpoint_guardado") is False:
        raise ValueError("El resumen de entrenamiento indica que no se guardó el checkpoint")
    epocas = [
        datos["epoca_seleccionada"]
        for datos in (metadata, modelo.metadata, artefacto.metadata, resultado, entrenamiento, declaracion)
        if "epoca_seleccionada" in datos
    ]
    if epocas and any(type(epoca) is not int or epoca < 1 or epoca != epocas[0] for epoca in epocas):
        raise ValueError("La época seleccionada del resumen de entrenamiento no coincide")
    hashes = [
        datos["sha256_checkpoint"]
        for datos in (resumen, resultado, declaracion, artefacto.metadata) if "sha256_checkpoint" in datos
    ]
    if any(huella != fuentes["modelo"]["sha256"] for huella in hashes):
        raise ValueError("El SHA-256 del checkpoint declarado por el resumen de entrenamiento no coincide")

    origen_modelo = _origenEntrenamiento(modelo, fuentes["modelo"], "modelo_caracteristica")
    origen_resumen = _origenEntrenamiento(artefacto, fuentes["resumen_entrenamiento"], "resumen_entrenamiento")
    id_entrenamiento = resumen.get("id_experimento")
    for origenes in (origen_modelo, origen_resumen):
        if origenes and id_entrenamiento is not None and (
            type(id_entrenamiento) is not int or id_entrenamiento not in {i for _, i in origenes}
        ):
            raise ValueError("El identificador del productor difiere del resumen de entrenamiento")
    if origen_modelo and origen_resumen and not origen_modelo.intersection(origen_resumen):
        raise ValueError("El modelo y el resumen de entrenamiento proceden de ejecuciones o productores distintos")
    checkpoint = resultado.get("checkpoint")
    if origen_modelo:
        nombre = "modelo_caracteristica.pt" if "framework_importacion" in modelo.metadata else modelo.ruta.name
        if checkpoint is not None and checkpoint != nombre:
            raise ValueError("El nombre del checkpoint declarado por el resumen de entrenamiento no coincide")
    if hashes:
        return resumen, "sha256_checkpoint"
    if not origen_modelo.intersection(origen_resumen) or id_entrenamiento is None or checkpoint is None:
        raise ValueError("Falta procedencia suficiente para vincular el resumen de entrenamiento con el modelo")
    return resumen, "productor_y_metadatos"


def _distribucion(datos: pd.DataFrame, campo: str) -> dict:
    return {
        str(categoria): {"imagenes": len(grupo), "pacientes": int(grupo["id_paciente"].nunique())}
        for categoria, grupo in datos.groupby(campo, sort=False)
    }


def _categoriasTipadas(categorias: list | None) -> set[tuple[type, str | int | bool]] | None:
    if categorias is None:
        return None
    if not isinstance(categorias, list) or any(type(c) not in (str, int, bool) for c in categorias):
        raise ValueError("Selección experimental de categorías inválida")
    return {(type(c), c) for c in categorias}


def _seleccionarMuestras(
    literales: pd.DataFrame, campo: str, vocabulario: list, categorias_incluidas: list | None = None,
) -> tuple[pd.DataFrame, np.ndarray, dict]:
    datos, calidad = interpretarMetadatos(literales)
    if datos.empty:
        raise ValueError("El NPZ de evaluación está vacío")
    if not calidad["id_paciente"].eq("valido").all():
        raise ValueError("El NPZ de evaluación contiene id_paciente ausentes o inválidos")
    estado = calidad[campo].copy()
    if campo in CARACTERISTICAS_INVARIANTES:
        recuentos = datos.loc[estado.eq("valido")].groupby("id_paciente", sort=False)[campo].nunique()
        estado.loc[estado.eq("valido") & datos["id_paciente"].isin(recuentos[recuentos.gt(1)].index)] = "contradictorio"
    if vocabulario:
        if campo == "pelo_afro" and type(vocabulario[0]) is bool:
            datos[campo] = datos[campo].map({"false": False, "true": True})
        codigos = {categoria: indice for indice, categoria in enumerate(vocabulario)}
        indices = datos[campo].map(codigos)
        estado.loc[estado.eq("valido") & indices.isna()] = (
            "excluido_por_configuracion" if categorias_incluidas is not None else "desconocido"
        )
        valores = indices.loc[estado.eq("valido")].to_numpy(dtype=np.int64)
    else:
        valores = datos.loc[estado.eq("valido"), campo].to_numpy(dtype=np.float64)
    elegibles = datos.loc[estado.eq("valido")]
    excluidas = literales.loc[~estado.eq("valido")]
    recuento = {
        unidad: {"total": len(datos) if unidad == "imagenes" else int(datos["id_paciente"].nunique())}
        for unidad in ("imagenes", "pacientes")
    }
    for clave, motivo in (
        ("evaluadas", "valido"), ("excluidas_ausentes", "ausente"),
        ("excluidas_invalidas", "invalido"), ("excluidas_desconocidas", "desconocido"),
    ):
        pacientes = datos.loc[estado.eq(motivo), "id_paciente"]
        recuento["imagenes"][clave] = len(pacientes)
        recuento["pacientes"][clave] = int(pacientes.nunique())
    for motivo in ("excluido_por_configuracion", "contradictorio"):
        ids = datos.loc[estado.eq(motivo), "id_paciente"]
        if len(ids) or (motivo == "excluido_por_configuracion" and categorias_incluidas is not None):
            clave = "excluidas_por_configuracion" if motivo == "excluido_por_configuracion" else "excluidas_contradictorias"
            recuento["imagenes"][clave] = len(ids)
            recuento["pacientes"][clave] = int(ids.nunique())
    cobertura = {
        **recuento,
        "proporcion_imagenes_evaluadas": len(elegibles) / len(datos),
        "proporcion_pacientes_evaluados": recuento["pacientes"]["evaluadas"] / recuento["pacientes"]["total"],
        "categorias_desconocidas": _distribucion(datos.loc[estado.eq("desconocido")], campo),
        "exclusiones": [
            {
                "id_unidad": int(i), "id_paciente": fila["id_paciente"], "ruta_imagen": fila["rutas_imagenes"],
                "etiqueta_original": fila[campo], "motivo": estado.at[i],
            }
            for i, fila in excluidas.iterrows()
        ],
    }
    if vocabulario:
        distribucion = _distribucion(elegibles, campo)
        cobertura["categorias_evaluadas"] = {
            str(c): distribucion.get(str(c), {"imagenes": 0, "pacientes": 0}) for c in vocabulario
        }
    if categorias_incluidas is not None:
        cobertura["categorias_incluidas"] = categorias_incluidas
        cobertura["categorias_excluidas_por_configuracion"] = _distribucion(
            datos.loc[estado.eq("excluido_por_configuracion")], campo,
        )
    return elegibles, valores, cobertura


def _prepararBaseline(resumen: dict, vocabulario: list, fuente: dict, verificacion: str) -> dict:
    datos = resumen.get("datos")
    train = datos.get("train") if isinstance(datos, dict) else None
    if not isinstance(train, dict):
        raise ValueError("Faltan las estadísticas de entrenamiento para el baseline")
    procedencia = {"fuente": fuente, "vinculo_checkpoint": verificacion, "unidad_ponderacion": "imagen"}
    if not vocabulario:
        edades = train.get("edades")
        media = edades.get("media") if isinstance(edades, dict) else None
        if type(media) not in (int, float) or not np.isfinite(media) or not 0 <= media <= 120:
            raise ValueError("Falta una media de edad por imagen de entrenamiento válida")
        return {
            **procedencia, "nombre": "baseline_media", "criterio": "media_edad_train_por_imagen",
            "valor_anios": media,
        }
    distribucion = train.get("distribucion")
    if not isinstance(distribucion, dict) or not distribucion:
        raise ValueError("Falta la distribución por imagen del entrenamiento")
    indices = {str(c): i for i, c in enumerate(vocabulario)}
    if type(vocabulario[0]) is bool:
        indices.update({str(c).lower(): i for i, c in enumerate(vocabulario)})
    cuentas = {}
    for categoria, datos in distribucion.items():
        indice = indices.get(categoria)
        recuento = datos.get("imagenes") if isinstance(datos, dict) else None
        if indice is None or indice in cuentas or type(recuento) is not int or recuento < 0:
            raise ValueError(f"Distribución de entrenamiento inválida para {categoria!r}")
        cuentas[indice] = recuento
    total = sum(cuentas.values())
    if not total or train.get("imagenes_utilizadas", total) != total:
        raise ValueError("Distribución de entrenamiento sin imágenes o con recuento incompatible")
    indice = max(range(len(vocabulario)), key=lambda i: cuentas.get(i, 0))
    return {
        **procedencia, "nombre": "baseline_mayoritaria", "criterio": "mayoria_train_por_imagen",
        "categoria": vocabulario[indice], "indice": indice,
        "recuentos_train": [cuentas.get(i, 0) for i in range(len(vocabulario))],
        "desempate": "orden_vocabulario",
    }


def _prediccionesClasificacion(salidas: torch.Tensor, reales: np.ndarray, vocabulario: list, baseline: dict | None) -> dict:
    with torch.inference_mode():
        probabilidades = salidas.softmax(dim=1).numpy()
    probabilidades_modelos = [probabilidades]
    logits = [salidas.numpy()]
    if baseline:
        deterministas = np.zeros_like(probabilidades)
        deterministas[:, baseline["indice"]] = 1
        probabilidades_modelos.append(deterministas)
        logits.append(np.full_like(probabilidades, np.nan))
    apiladas = np.stack(probabilidades_modelos)
    categorias = np.asarray(vocabulario)
    return {
        "etiquetas_reales": categorias[reales], "indices_etiquetas_reales": reales, "vocabulario": categorias,
        "logits": np.stack(logits), "logits_disponibles": np.asarray([True, False] if baseline else [True]),
        "probabilidades_originales": apiladas, "probabilidades_finales": apiladas,
        "predicciones": apiladas.argmax(axis=2),
    }


class ExperimentoEvaluarPrediccionCaracteristicas(ExperimentoBase):
    def __init__(self, parametros: ParametrosEvaluarPrediccionCaracteristicas) -> None:
        if not isinstance(parametros, ParametrosEvaluarPrediccionCaracteristicas):
            raise TypeError("Se requieren ParametrosEvaluarPrediccionCaracteristicas")
        super().__init__(parametros)
        self.parametros = parametros

    def validarTiposEntradas(self, tipos: dict[str, str]) -> None:
        self.parametros.validarEntradas(set(tipos))
        for alias, tipo in tipos.items():
            esperado = ENTRADAS_EVALUAR_CARACTERISTICAS[alias]
            if tipo != esperado:
                raise ValueError(f"Tipo incorrecto para {alias}: se esperaba {esperado}, llegó {tipo}")

    def obtenerSalidasPrevistas(self) -> dict[str, EspecificacionArtefacto]:
        claves = (COBERTURA, RESUMEN, *self.parametros.metricasHabilitadas(), *self.parametros.analisisHabilitados())
        salidas = {"predicciones": EspecificacionArtefacto(tipo="npz"),
                   **{clave: EspecificacionArtefacto(tipo="json") for clave in claves}}
        if AGREGADA in self.parametros.modalidades_evaluacion:
            salidas[PREDICCIONES_PACIENTE] = EspecificacionArtefacto(tipo="npz")
        return salidas

    def ejecutar(self, contexto: ContextoExperimento) -> ResultadosEvaluarPrediccionCaracteristicas:
        inicio = time.perf_counter()
        parametros = self.parametros
        entradas = contexto.entradas
        self.validarTiposEntradas({alias: a.tipo for alias, a in entradas.items()})
        directorio = Path(contexto.directorio).resolve()
        graficos = directorio / "graficos"
        graficos.mkdir(parents=True, exist_ok=True)
        previstas = self.obtenerSalidasPrevistas()
        publicados, fallidos, incidencias = {}, {}, {}
        fuentes = {}
        for dependencia in parametros.dependencias:
            for referencia in dependencia.artefactos:
                alias = referencia.entrada if referencia.entrada is not None else referencia.clave
                if alias not in entradas:
                    continue
                a = entradas[alias]
                fuentes[alias] = {
                    "tipo": a.tipo, "ruta": str(a.ruta), "id_experimento": dependencia.id_experimento,
                    "clave": referencia.clave,
                    **{k: a.metadata[k] for k in ("framework_importacion", "framework_importacion_anterior") if k in a.metadata},
                }
        if fuentes.keys() != entradas.keys():
            raise ValueError("Las entradas de evaluación no corresponden a las dependencias configuradas")
        comunes = {"version_formato": VERSION_EVALUACION, "tipo_tarea": parametros.tipo_tarea, "unidad_prediccion": "imagen"}
        resumen = {
            **comunes, "configuracion": parametros.model_dump(mode="json", exclude={"dependencias"}),
            "ponderar_por_paciente": PONDERADA in parametros.modalidades_evaluacion,
            "calibracion": False, "threshold_personalizado": False,
            "reproducibilidad": {
                "semilla_efectiva": obtenerSemillaEfectiva(parametros.seed_especifica),
                "determinismo": obtenerConfiguracionDeterminismo(),
                "torch": str(torch.__version__), "cuda": torch.version.cuda,
            },
            "fuentes": fuentes, "graficos": {}, "metricas": {}, "advertencias": [],
        }

        def publicar(clave: str, contenido: dict, metadata: dict) -> None:
            tipo = previstas[clave].tipo
            ruta = directorio / f"{clave}.{tipo}"
            if tipo == "npz":
                guardarNPZ(contenido, ruta)
            else:
                guardarTexto(json.dumps(contenido, ensure_ascii=False, indent=2, allow_nan=False) + "\n", ruta)
            publicados[clave] = Artefacto(tipo=tipo, ruta=ruta, metadata=metadata)

        def fallar(clave: str, error: Exception) -> None:
            fallidos[clave] = ErrorArtefacto(tipo=previstas[clave].tipo, error=f"{type(error).__name__}: {error}")

        def publicarConGraficos(clave, contenido, dibujar) -> bool:
            promovidos = []
            try:
                with TemporaryDirectory(dir=directorio, prefix=".fig-") as temporal:
                    carpeta = Path(temporal)
                    for nombre in dibujar(carpeta):
                        destino = graficos / nombre
                        destino.parent.mkdir(exist_ok=True)
                        (carpeta / nombre).replace(destino)
                        promovidos.append(destino)
                    publicar(clave, contenido, comunes)
            except ERRORES_OPERACION as exc:
                fallar(clave, exc)
                for ruta in promovidos:
                    ruta.unlink(missing_ok=True)
                return False
            if promovidos:
                resumen["graficos"][clave] = [ruta.relative_to(directorio).as_posix() for ruta in promovidos]
            return True

        try:
            for alias in ("modelo", "evaluacion_npz", "evaluacion_preprocesamiento"):
                _verificarFuente(entradas[alias], fuentes[alias])
            modelo = cargarModeloCaracteristica(entradas["modelo"], parametros.tipo_tarea, parametros.dispositivo_calculo)
            metadata = modelo.metadata
            campo = metadata["caracteristica"]
            vocabulario = list(metadata["vocabulario"])
            etiquetas = tuple(map(str, vocabulario))
            comunes["caracteristica"] = campo
            if vocabulario:
                comunes.update(vocabulario=vocabulario, etiquetas_vocabulario=list(etiquetas))
            contrato = modelo.contrato_imagen.model_dump(
                mode="json", include={"version_contrato", "resolucion_salida", "normalizacion_tensor"},
            )
            resumen.update({
                **comunes, "backbone": metadata["backbone"], "dispositivo_calculo": modelo.dispositivo,
                "modelo": {
                    **{k: v for k, v in metadata.items()
                       if k not in ("preprocesamiento", "normalizacion_edad", "metadata_entrenamiento")},
                    "contrato_imagen": contrato, "sha256": fuentes["modelo"]["sha256"],
                },
            })
            if not vocabulario:
                resumen["normalizacion_edad"] = metadata["normalizacion_edad"]
            evaluacion = entradas["evaluacion_npz"]
            contrato_evaluacion, raiz = cargarContratoPreprocesamiento(
                entradas["evaluacion_preprocesamiento"], evaluacion, fuentes["evaluacion_npz"]["sha256"],
                None, contexto.ruta_dataset,
            )
            validarCompatibilidadPreprocesamiento(modelo.contrato_imagen, contrato_evaluacion)
            fuentes["evaluacion_npz"]["raiz_imagenes"] = str(raiz)
            literales = leerNPZCanonico(evaluacion.ruta, alias="evaluacion_npz")
            procedencia_train = metadata.get("metadata_entrenamiento")
            if procedencia_train is None:
                procedencia_train = {}
            if not isinstance(procedencia_train, dict):
                raise ValueError("metadata_entrenamiento debe ser un objeto")
            try:
                validarOrigenesDisjuntos(modelo.contrato_imagen.procedencia, contrato_evaluacion.procedencia,
                                         misma_ejecucion=False)
            except ValueError as exc:
                raise ValueError(f"Independencia de evaluación: {exc}") from exc
            huellas = huellasPacientes(literales["id_paciente"])
            for particion in ("train", "validacion"):
                clave = f"pacientes_sha256_{particion}"
                if clave not in procedencia_train:
                    continue
                publicadas = procedencia_train[clave]
                if not isinstance(publicadas, list) or not publicadas or any(
                    not isinstance(h, str) or re.fullmatch(r"[a-f0-9]{64}", h) is None for h in publicadas
                ):
                    raise ValueError(f"Huellas de pacientes inválidas en {clave}")
                compartidos = huellas.intersection(publicadas)
                if compartidos:
                    raise ValueError(f"Pacientes compartidos entre {particion} y evaluación antes de filtrar: {len(compartidos)}")
            resumen["independencia_pacientes"] = (
                "verificada_antes_de_filtrar" if "pacientes_sha256_train" in procedencia_train else "no_verificable_checkpoint_historico"
            )
            categorias = procedencia_train.get("categorias_incluidas")
            entrenamiento, verificacion, error_resumen = None, None, None
            if "resumen_entrenamiento" in entradas:
                fuente = fuentes["resumen_entrenamiento"]
                try:
                    _verificarFuente(entradas["resumen_entrenamiento"], fuente)
                    entrenamiento, verificacion = _verificarResumen(entradas, fuentes, metadata)
                    declaracion = entrenamiento["modelo"]
                    seleccion_resumen = declaracion.get("categorias_incluidas")
                    if ("categorias_incluidas" in declaracion and "categorias_incluidas" in procedencia_train
                            and _categoriasTipadas(seleccion_resumen) != _categoriasTipadas(categorias)):
                        raise ValueError("Las categorías incluidas del resumen difieren del checkpoint")
                    categorias = categorias if categorias is not None else seleccion_resumen
                    fuente["vinculo_checkpoint"] = verificacion
                except ERRORES_OPERACION as exc:
                    error_resumen = exc
            if categorias is not None and (
                _categoriasTipadas(categorias) != _categoriasTipadas(vocabulario) or len(categorias) != len(vocabulario)
            ):
                raise ValueError("Las categorías incluidas deben coincidir con el vocabulario efectivo")
            elegibles, reales, cobertura = _seleccionarMuestras(literales, campo, vocabulario, categorias)
            ids = elegibles["id_paciente"].to_numpy(dtype=str)
            _, coberturas = prepararPoblaciones(parametros.modalidades_evaluacion, ids, reales, {},
                                                {} if vocabulario else None)
            cobertura["evaluaciones"] = coberturas
            resumen["categorias_incluidas"] = categorias
            if cobertura["categorias_desconocidas"]:
                resumen["advertencias"].append("Las métricas quedan condicionadas a las categorías admitidas por el modelo.")
            if vocabulario:
                ausentes = [c for c, cuenta in cobertura["categorias_evaluadas"].items() if not cuenta["imagenes"]]
                if ausentes:
                    resumen["advertencias"].append(f"Categorías del vocabulario sin muestras reales: {', '.join(ausentes)}.")
            resumen["cobertura"] = {k: v for k, v in cobertura.items() if k != "exclusiones"}
            publicarConGraficos(COBERTURA, {**comunes, **cobertura, "fuente": fuentes["evaluacion_npz"]}, lambda d: [
                graficarCobertura(cobertura, d, contexto.mostrar_imagenes),
            ])
            if elegibles.empty:
                raise ValueError(f"No quedan etiquetas utilizables de {campo} en evaluación")

            baseline = None
            if error_resumen is not None:
                raise error_resumen
            if entrenamiento is not None:
                if verificacion != "sha256_checkpoint":
                    resumen["advertencias"].append(
                        "El resumen de entrenamiento se ha vinculado por productor y metadatos. "
                        "El formato histórico carece de un SHA-256 del checkpoint dentro del resumen."
                    )
                if parametros.calcular_baseline:
                    baseline = _prepararBaseline(entrenamiento, vocabulario, fuente, verificacion)
                    resumen["baseline"] = baseline

            rutas = [resolverRutaImagen(ruta, raiz) for ruta in elegibles["rutas_imagenes"]]
            validarArchivosImagen(rutas, nombre="Imagen de evaluación")
            integridad = leerIntegridadPublicada(evaluacion, literales["rutas_imagenes"].tolist(), contrato_evaluacion)
            huellas = None if integridad is None else [integridad.imagenes_procesadas[ruta] for ruta in elegibles["rutas_imagenes"]]
            inicio_inferencia = time.perf_counter()
            opciones_integridad = {"huellas_png": huellas} if huellas is not None else {}
            salidas = modelo.predecir(rutas, parametros.batch_size, parametros.num_workers, **opciones_integridad)
            resumen["tiempo_inferencia_segundos"] = time.perf_counter() - inicio_inferencia
            del modelo

            nombres = ["modelo", baseline["nombre"]] if baseline else ["modelo"]
            if vocabulario:
                predicciones = _prediccionesClasificacion(salidas, reales, vocabulario, baseline)
            else:
                normalizadas = salidas[:, 0].to(torch.float64)
                edades = convertirEdadAnios(normalizadas, metadata).numpy()
                if not np.isfinite(edades).all():
                    raise ValueError("Las predicciones de edad en años deben ser finitas")
                valores = [edades, np.full(len(reales), baseline["valor_anios"])] if baseline else [edades]
                predicciones = {
                    "valores_reales": reales, "predicciones": np.stack(valores),
                    "salidas_normalizadas_modelo": normalizadas.numpy(),
                }
        except ERRORES_OPERACION as exc:
            incidencias["evaluacion"] = f"{type(exc).__name__}: {exc}"
            for clave in previstas:
                if clave not in publicados and clave not in fallidos and clave != RESUMEN:
                    fallar(clave, exc)
        else:
            por_modelo = dict(zip(nombres, predicciones["predicciones"], strict=True))
            probabilidades = (
                dict(zip(nombres, predicciones["probabilidades_finales"], strict=True)) if vocabulario else None
            )
            poblaciones, _ = prepararPoblaciones(parametros.modalidades_evaluacion, ids, reales, por_modelo, probabilidades)
            if AGREGADA in poblaciones:
                try:
                    reglas = dict.fromkeys(nombres, "argmax" if vocabulario else "media")
                    publicar(PREDICCIONES_PACIENTE, arraysPacientes(
                        poblaciones[AGREGADA], vocabulario, reglas, coberturas[AGREGADA],
                    ), {**comunes, "unidad_prediccion": "paciente", "cobertura": coberturas[AGREGADA]})
                except ERRORES_OPERACION as exc:
                    fallar(PREDICCIONES_PACIENTE, exc)
            try:
                procedencia = {
                    "fuentes": fuentes, "backbone": metadata["backbone"],
                    **({"baseline": baseline} if baseline else {}),
                    **({"normalizacion_edad": metadata["normalizacion_edad"]} if not vocabulario else {}),
                }
                publicar("predicciones", {
                    "version_formato": np.asarray(VERSION_EVALUACION),
                    "caracteristica": np.asarray(campo), "tipo_tarea": np.asarray(parametros.tipo_tarea),
                    "unidad_prediccion": np.asarray("imagen"),
                    "procedencia_json": np.asarray(json.dumps(procedencia, ensure_ascii=False, allow_nan=False)),
                    "id_unidad": elegibles.index.to_numpy(dtype=np.int64),
                    "id_paciente": ids,
                    "rutas_imagenes": elegibles["rutas_imagenes"].to_numpy(dtype=str),
                    "etiquetas_originales": literales.loc[elegibles.index, campo].to_numpy(dtype=str),
                    "nombres_modelos": np.asarray(nombres), **predicciones,
                    **({"pesos_imagen_ponderada_paciente": poblaciones[PONDERADA].pesos} if PONDERADA in poblaciones else {}),
                }, {**comunes, **procedencia})
            except ERRORES_OPERACION as exc:
                fallar("predicciones", exc)

            colores = coloresModelos(nombres)
            mostrar = contexto.mostrar_imagenes
            multiplot = parametros.modalidades_evaluacion != ("imagen",)
            try:
                resultados, informes = evaluarModalidades(
                    poblaciones, coberturas, etiquetas, parametros.metricasHabilitadas(), parametros.bootstrap,
                    resumen["reproducibilidad"]["semilla_efectiva"],
                )
                resumen["evaluaciones"] = informes
            except ERRORES_OPERACION as exc:
                incidencias["evaluacion_estadistica"] = f"{type(exc).__name__}: {exc}"
                for clave in (*parametros.metricasHabilitadas(), *parametros.analisisHabilitados()):
                    fallar(clave, exc)
            else:
                principal = "imagen" if "imagen" in informes else next(iter(informes))
                resumen["modalidad_principal"] = principal
                vigentes = {modalidad: {} for modalidad in resultados}
                for metrica in parametros.metricasHabilitadas():
                    modalidades = documentoModalidades(metrica, resultados, informes)
                    base = modalidades[principal].get("resultados", {})
                    documento = {**comunes, "metrica": metrica, "resultados": base, "modalidad_principal": principal,
                                 "evaluaciones": modalidades}
                    if not vocabulario:
                        documento["unidad_medida"] = UNIDADES_REGRESION[metrica]

                    def dibujar(carpeta):
                        rutas = []
                        for modalidad, metricas in resultados.items():
                            subdir = Path(modalidad) if multiplot else Path()
                            destino = carpeta / subdir
                            destino.mkdir(exist_ok=True)
                            intervalos = modalidades[modalidad].get("intervalos")
                            valores = metricas[metrica]
                            if vocabulario:
                                nombres_figuras = graficarMetrica(
                                    metrica, valores, etiquetas, colores, destino, mostrar,
                                    metodos_decision=dict.fromkeys(nombres, "argmax"), modalidad=modalidad,
                                    soporte=informes[modalidad]["soporte_por_clase"], intervalos=intervalos,
                                )
                            elif any(r["valor"] is not None for r in valores.values()):
                                nombres_figuras = [graficarMetricasRegresion(
                                    {metrica: valores}, colores, destino, mostrar, modalidad=modalidad,
                                    intervalos={metrica: intervalos or {}},
                                )]
                            else:
                                nombres_figuras = []
                            rutas.extend(subdir / nombre for nombre in nombres_figuras)
                        return rutas

                    if publicarConGraficos(metrica, documento, dibujar):
                        resumen["metricas"][metrica] = base
                        for modalidad, metricas in resultados.items():
                            vigentes[modalidad][metrica] = metricas[metrica]

                for clave in parametros.analisisHabilitados():
                    try:
                        analizar = analizarPrediccionesRegresion if clave == "analisis_predicciones" else analizarResiduosRegresion
                        analisis_por_modalidad = {
                            modalidad: {
                                **analizar(poblacion.reales, poblacion.predicciones, pesos=poblacion.pesos),
                                "estado": "estimable",
                                "fuente_dispersion": f"{PREDICCIONES_PACIENTE}.npz" if modalidad == AGREGADA else "predicciones.npz",
                            } if len(poblacion.reales) else {"estado": "no_aplicable", "motivo": coberturas[modalidad]["motivo"]}
                            for modalidad, poblacion in poblaciones.items()
                        }

                        def dibujarAnalisis(carpeta):
                            rutas = []
                            for modalidad, poblacion in poblaciones.items():
                                if not len(poblacion.reales):
                                    continue
                                subdir = Path(modalidad) if multiplot else Path()
                                destino = carpeta / subdir
                                destino.mkdir(exist_ok=True)
                                rutas.extend(subdir / nombre for nombre in graficarAnalisisRegresion(
                                    clave, analisis_por_modalidad[modalidad], poblacion.reales, poblacion.predicciones,
                                    colores, destino, mostrar, modalidad=modalidad,
                                ))
                            return rutas

                        analisis = analisis_por_modalidad[principal]
                        contenido = {**comunes, "unidad_medida": "años", "modalidad_principal": principal,
                                     **analisis, "evaluaciones": analisis_por_modalidad}
                        if publicarConGraficos(clave, contenido, dibujarAnalisis):
                            resumen["metricas"][clave] = analisis
                    except ERRORES_OPERACION as exc:
                        fallar(clave, exc)
                try:
                    for modalidad, metricas in vigentes.items():
                        destino = graficos / modalidad if multiplot else graficos
                        destino.mkdir(exist_ok=True)
                        intervalos = informes[modalidad].get("bootstrap", {}).get("intervalos")
                        rutas = self._graficarComparativa(metricas, colores, destino, mostrar, modalidad, intervalos)
                        if rutas:
                            resumen["graficos"].setdefault("comparativa_general", []).extend(
                                (destino / ruta).relative_to(directorio).as_posix() for ruta in rutas
                            )
                    comparacion = graficarComparacionModalidades(vigentes, graficos, mostrar)
                    if comparacion:
                        resumen["graficos"]["comparacion_modalidades"] = [f"graficos/{comparacion}"]
                except ERRORES_OPERACION as exc:
                    incidencias["grafico_comparativa_general"] = f"{type(exc).__name__}: {exc}"

        resumen["estado"] = "fallido" if "evaluacion" in incidencias else "con_fallos" if fallidos or incidencias else "exitoso"
        resumen["incidencias"] = incidencias
        resumen["artefactos"] = {clave: str(a.ruta) for clave, a in publicados.items()}
        resumen["artefactos"][RESUMEN] = str(directorio / f"{RESUMEN}.json")
        resumen["artefactos_fallidos"] = {clave: error.model_dump() for clave, error in fallidos.items()}
        try:
            publicar(RESUMEN, resumen, {**comunes, "estado": resumen["estado"]})
        except ERRORES_OPERACION as exc:
            fallar(RESUMEN, exc)
        return ResultadosEvaluarPrediccionCaracteristicas(
            type=parametros.type, duracion=time.perf_counter() - inicio,
            artefactos=publicados, artefactos_fallidos=fallidos, incidencias=incidencias,
        )

    def _graficarComparativa(
        self, metricas: dict, colores: dict, directorio: Path, mostrar: bool, modalidad: str, intervalos: dict | None,
    ) -> list[str]:
        if self.parametros.tipo_tarea == "clasificacion":
            ruta = graficarComparativaGeneral(metricas, colores, directorio, mostrar, modalidad=modalidad, intervalos=intervalos)
            return [ruta] if ruta else []
        grupos = {}
        for metrica, resultados in metricas.items():
            if metrica in UNIDADES_REGRESION:
                grupos.setdefault(UNIDADES_REGRESION[metrica], {})[metrica] = resultados
        return [
            graficarMetricasRegresion(grupo, colores, directorio, mostrar, comparativa=True,
                                     modalidad=modalidad, intervalos=intervalos)
            for grupo in grupos.values()
        ]

