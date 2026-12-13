"""
Created on 30/11/2026
@author: Eric Medina

Referencias diagnósticas de clase mayoritaria y sondas lineales congeladas.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from models.mod_artefactos import Artefacto, ErrorArtefacto, EspecificacionArtefacto
from models.mod_experimentos import BackboneVisual, ParametrosBaselines
from models.mod_resultados import ResultadosBaselines
from models.modelos import MapeoClases
from src.experimentos.contexto_experimento import ContextoExperimento
from src.experimentos.experimento_base import ExperimentoBase
from src.utils.archivos import guardarTexto
from src.utils.reproducibilidad import (
    EstadoArchivo,
    fijarSemilla,
    obtenerConfiguracionDeterminismo,
    obtenerVersionesPaquetes,
    obtenerVersionPython,
    sha256Archivo,
)
from src.utils.utils_dataset import (
    CLASES_EXPERIMENTALES, convertirArrayATexto, interpretarMetadatos, leerArraysNPZCanonico, leerClasesExperimentales,
    leerNPZCanonico, ordenarClasesDiagnosticas,
    validarMetadatosConservados,
)
from src.utils.utils_entrenamiento import (
    FORMATO_CHECKPOINT_REFERENCIA,
    ContratoPreprocesamiento,
    ImagenesPreparadas,
    cargarContratoPreprocesamiento,
    crearBackbone,
    divisoresPorPaciente,
    extraerEmbeddings,
    guardarCheckpoint,
    identificarArtefactoEntrada,
    normalizarRutaImagen,
    obtenerSemillaEfectiva,
    recorrerPerdidas,
    resolverRaizPublicada,
    resolverRutaImagen,
    seleccionarDispositivo,
    validarArchivosImagen,
    validarImagenesProcesadas,
    validarCorrespondenciaProcesada,
)


RESUMEN = "resumen_baselines"
DIAGNOSTICOS = ("diagnostico1", "diagnostico2")
ERRORES_OPERACION = (OSError, ValueError, RuntimeError, MemoryError, TypeError, EOFError, BadZipFile)


@dataclass(frozen=True)
class EtiquetasDiagnosticas:
    filas: np.ndarray
    valores: np.ndarray
    divisores: np.ndarray
    vocabulario: list[str]


def _resolverRutas(
    valores: Iterable[object], raiz: Path, alias: str, *, permitir_repetidas: bool = False,
) -> list[Path]:
    rutas = []
    for fila, valor in enumerate(valores):
        try:
            rutas.append(resolverRutaImagen(valor, raiz))
        except ValueError as exc:
            raise ValueError(f"{alias}, fila {fila}: {exc}") from exc
    if not permitir_repetidas and len(set(rutas)) != len(rutas):
        raise ValueError(f"{alias}: rutas de imagen duplicadas. Se exige una correspondencia uno a uno.")
    return rutas


def _metadatosClases(diagnostico: str, clases: MapeoClases) -> dict:
    return {CLASES_EXPERIMENTALES: {diagnostico: clases[diagnostico]}} if diagnostico in clases else {}


def _calcularMayoritaria(diagnostico: str, etiquetas: EtiquetasDiagnosticas, ponderar: bool) -> dict:
    categorias = etiquetas.vocabulario
    recuentos = dict.fromkeys(categorias, 0)
    masas = dict.fromkeys(categorias, Fraction(0))
    for (categoria, divisor), cantidad in Counter(zip(etiquetas.valores, etiquetas.divisores)).items():
        recuentos[categoria] += cantidad
        masas[categoria] += Fraction(cantidad, int(divisor))
    total = len(etiquetas.filas)
    masa_total = sum(masas.values())
    return {
        "version_formato": 1,
        "tipo_modelo": "mayoritaria",
        "diagnostico": diagnostico,
        "vocabulario": categorias,
        "categoria_mayoritaria": max(categorias, key=masas.__getitem__),
        "recuentos": recuentos,
        "frecuencias_relativas": {c: recuentos[c] / total for c in categorias},
        "frecuencias_ponderadas": {c: float(masas[c]) for c in categorias},
        "frecuencias_relativas_ponderadas": {c: float(masas[c] / masa_total) for c in categorias},
        "categorias_observadas": sum(n > 0 for n in recuentos.values()),
        "ponderar_por_paciente": ponderar,
        "regla_ponderacion": "inversa_de_imagenes_validas_por_paciente" if ponderar else "igual_por_imagen",
        "regla_empate": "primera_categoria_en_orden_canonico",
        "politica_probabilidades": "determinista_clase_mayoritaria",
    }


class ExperimentoBaselines(ExperimentoBase):
    def __init__(self, parametros: ParametrosBaselines) -> None:
        if not isinstance(parametros, ParametrosBaselines):
            raise TypeError("Se requieren ParametrosBaselines")
        super().__init__(parametros)
        self.parametros: ParametrosBaselines = parametros

    def obtenerSalidasPrevistas(self) -> dict[str, EspecificacionArtefacto]:
        parametros = self.parametros
        salidas = {}
        if parametros.generar_mayoritaria:
            salidas.update({
                f"mayoritaria_{d}": EspecificacionArtefacto(tipo="json") for d in parametros.diagnosticos
            })
        salidas.update({
            f"{backbone}_nn_linear_{d}": EspecificacionArtefacto(tipo="pt")
            for backbone in parametros.backbones for d in parametros.diagnosticos
        })
        salidas[RESUMEN] = EspecificacionArtefacto(tipo="json")
        return salidas

    def _prepararEtiquetas(
        self, datos: pd.DataFrame, calidad: pd.DataFrame, diagnostico: str, mapeo: dict[str, str],
    ) -> EtiquetasDiagnosticas:
        validas = datos.loc[calidad[diagnostico].eq("valido")]
        if validas.empty:
            raise ValueError(f"No hay etiquetas válidas de {diagnostico} en train")
        divisores = np.ones(len(validas), dtype=np.int64)
        if self.parametros.ponderar_por_paciente:
            if ausentes := int(validas["id_paciente"].isna().sum()):
                raise ValueError(f"{diagnostico}: {ausentes} imágenes válidas sin id_paciente para ponderar")
            divisores = divisoresPorPaciente(validas["id_paciente"].to_numpy())
        valores = validas[diagnostico].to_numpy()
        vocabulario = ordenarClasesDiagnosticas(diagnostico, valores, mapeo)
        return EtiquetasDiagnosticas(validas.index.to_numpy(), valores, divisores, vocabulario)

    @staticmethod
    def _resumirDatos(
        datos: pd.DataFrame, calidad: pd.DataFrame, metadatos: dict[str, np.ndarray], advertencias: list[str],
        clases: MapeoClases,
    ) -> dict:
        diagnosticos = {}
        pacientes = datos["id_paciente"].value_counts()
        muchos = int(pacientes.ge(10).sum())
        sin_id = int(datos["id_paciente"].isna().sum())
        if muchos:
            advertencias.append(f"{muchos} pacientes aportan al menos 10 imágenes a train.")
        if sin_id:
            advertencias.append(f"{sin_id} filas carecen de ID y no cuentan en los totales de pacientes.")
        for diagnostico in DIAGNOSTICOS:
            estado = calidad[diagnostico]
            validas = datos.loc[estado.eq("valido")]
            ausentes = int(estado.eq("ausente").sum())
            desconocidas = estado.eq("invalido")
            recuentos = validas[diagnostico].value_counts()
            vocabulario = ordenarClasesDiagnosticas(diagnostico, recuentos.index, clases.get(diagnostico, {}))
            diagnosticos[diagnostico] = {
                "categorias_canonicas": vocabulario,
                "categorias_observadas": [c for c in vocabulario if c in recuentos],
                "imagenes_validas": len(validas),
                "pacientes_validos": validas["id_paciente"].nunique(),
                "imagenes_excluidas_ausentes": ausentes,
                "marcadores_de_ausencia": dict(Counter(metadatos[diagnostico][estado.eq("ausente")].tolist())),
                "imagenes_excluidas_desconocidas": int(desconocidas.sum()),
                "etiquetas_desconocidas": dict(Counter(metadatos[diagnostico][desconocidas].tolist())),
                "imagenes_por_categoria": {c: int(recuentos.get(c, 0)) for c in vocabulario},
            }
            if ausentes or desconocidas.any():
                advertencias.append(f"{diagnostico}: {ausentes} etiquetas ausentes y {int(desconocidas.sum())} desconocidas.")
            escasas = [c for c in vocabulario if 0 < recuentos.get(c, 0) < 5]
            if escasas:
                advertencias.append(f"{diagnostico}: menos de cinco imágenes en {', '.join(escasas)}.")
        return {
            "imagenes_totales": len(datos),
            "pacientes_totales": len(pacientes),
            "imagenes_sin_id_paciente": sin_id,
            "maximo_imagenes_por_paciente": int(pacientes.max()) if len(pacientes) else 0,
            "pacientes_con_al_menos_diez_imagenes": muchos,
            "diagnosticos": diagnosticos,
        }

    @staticmethod
    def _validarCorrespondencia(
        npz: Artefacto, alias: str, contrato: ContratoPreprocesamiento, raiz: Path,
        fuente_train: dict, rutas_train: list[Path], metadatos: dict[str, np.ndarray],
    ) -> tuple[list[Path], dict[Path, EstadoArchivo]]:
        procedencia = contrato.procedencia
        if procedencia is None or procedencia.sha256_npz_origen != fuente_train["sha256"]:
            raise ValueError("La procedencia debe contener el SHA-256 del train canónico esperado")
        raiz_train = Path(fuente_train["raiz_imagenes"])
        if contrato.procedencia_ordenada:
            if procedencia.raiz_imagenes_origen not in (None, raiz_train):
                raise ValueError("La raíz de imágenes originales del contrato no coincide con la del train canónico")
            procesadas = leerArraysNPZCanonico(npz.ruta, alias=alias)
            nombres = convertirArrayATexto(procesadas["rutas_imagenes"]).tolist()
            originales = validarCorrespondenciaProcesada(procedencia, nombres, raiz)
            canonico = leerArraysNPZCanonico(Path(fuente_train["ruta"]), alias="train_npz")
            rutas_canonicas = convertirArrayATexto(canonico["rutas_imagenes"])
            if originales != [normalizarRutaImagen(ruta, raiz_train) for ruta in rutas_canonicas]:
                raise ValueError("La correspondencia debe preservar el orden y las rutas del train canónico")
            validarMetadatosConservados(canonico, procesadas)
            rutas = _resolverRutas(nombres, raiz, alias)
            return rutas, validarImagenesProcesadas(contrato, nombres, rutas)
        procesadas = leerNPZCanonico(npz.ruta, alias=alias)
        rutas = _resolverRutas(procesadas["rutas_imagenes"], raiz, alias)
        mapa = procedencia.rutas_origen_por_procesada
        if set(mapa) != set(procesadas["rutas_imagenes"]):
            raise ValueError("La correspondencia debe identificar exactamente las rutas del NPZ procesado")
        originales = _resolverRutas(
            (mapa[ruta] for ruta in procesadas["rutas_imagenes"]), raiz_train, f"{alias} (procedencia)",
        )
        if len(originales) != len(rutas_train) or set(originales) != set(rutas_train):
            raise ValueError("Se requiere correspondencia uno a uno con todas las imágenes del train canónico")
        por_original = dict(zip(originales, range(len(originales))))
        orden = [por_original[ruta] for ruta in rutas_train]
        for campo, esperado in metadatos.items():
            if not np.array_equal(procesadas[campo].to_numpy()[orden], esperado):
                raise ValueError(f"El NPZ procesado ha modificado {campo} respecto al train canónico")
        return [rutas[i] for i in orden], {}

    def _entrenarCabeza(
        self, embeddings: Tensor, etiquetas: EtiquetasDiagnosticas,
        dispositivo: torch.device, semilla: int,
    ) -> tuple[dict[str, Tensor], list[dict]]:
        parametros = self.parametros
        indices = {c: i for i, c in enumerate(etiquetas.vocabulario)}
        objetivo = torch.tensor([indices[c] for c in etiquetas.valores], dtype=torch.long)
        pesos = 1.0 / etiquetas.divisores
        muestras = TensorDataset(embeddings, objetivo, torch.tensor(pesos / pesos.mean(), dtype=torch.float32))
        lotes = DataLoader(
            muestras, batch_size=parametros.batch_size, shuffle=True, generator=torch.Generator().manual_seed(semilla),
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(semilla)
            cabeza = nn.Linear(embeddings.shape[1], len(indices)).to(dispositivo)
        criterio = nn.CrossEntropyLoss(reduction="none")
        optimizador = torch.optim.AdamW(
            cabeza.parameters(), lr=parametros.learning_rate, weight_decay=parametros.weight_decay,
        )
        historial = [
            {"epoca": epoca, "perdida_train": recorrerPerdidas(cabeza, lotes, criterio, dispositivo, optimizador)}
            for epoca in range(1, parametros.epocas + 1)
        ]
        return cabeza.cpu().state_dict(), historial

    def ejecutar(self, contexto: ContextoExperimento) -> ResultadosBaselines:
        inicio = time.perf_counter()
        parametros = self.parametros
        semilla = obtenerSemillaEfectiva(parametros.seed_especifica)
        salidas = self.obtenerSalidasPrevistas()
        directorio = Path(contexto.directorio).resolve()
        publicados: dict[str, Artefacto] = {}
        fallidos: dict[str, ErrorArtefacto] = {}
        versiones = {
            paquete.casefold(): version for paquete, version in obtenerVersionesPaquetes().items()
            if paquete and paquete.casefold() in {"numpy", "pandas", "torch", "torchvision", "pillow"}
        }
        resumen = {
            "configuracion": parametros.model_dump(mode="json", exclude={"dependencias"}),
            "semilla_efectiva": semilla,
            "dispositivo_calculo": None,
            "datos": {},
            "mayoritaria": {},
            "backbones": {},
            "entrenamiento": {},
            "fuentes": {},
            "reproducibilidad": {
                "versiones": {"python": obtenerVersionPython(), **versiones},
                "limitaciones": "PyTorch puede producir diferencias entre plataformas, dispositivos y versiones.",
            },
            "advertencias": [],
            "validacion_utilizada": False,
            "test_utilizado": False,
            "metricas_evaluacion_calculadas": False,
        }

        def fallar(claves: Iterable[str], etapa: str, error: Exception) -> None:
            for clave in claves:
                fallidos[clave] = ErrorArtefacto(tipo=salidas[clave].tipo, error=f"{etapa}: {type(error).__name__}: {error}")

        def publicar(clave: str, contenido: dict, metadata: dict) -> Artefacto | None:
            tipo = salidas[clave].tipo
            ruta = directorio / f"{clave}.{tipo}"
            try:
                if tipo == "pt":
                    guardarCheckpoint(contenido, ruta)
                else:
                    guardarTexto(json.dumps(contenido, ensure_ascii=False, indent=4, allow_nan=False) + "\n", ruta)
                artefacto = Artefacto(tipo=tipo, ruta=ruta, metadata=metadata)
            except ERRORES_OPERACION as exc:
                fallar([clave], "publicación", exc)
                return None
            publicados[clave] = artefacto
            return artefacto

        fuentes, advertencias = resumen["fuentes"], resumen["advertencias"]
        try:
            tipos = parametros.validarEntradas(set(contexto.entradas))
            train = contexto.entradas["train_npz"]
            fuente_train = fuentes["train_npz"] = identificarArtefactoEntrada(train, "train_npz", "npz")
            literales = leerNPZCanonico(train.ruta, alias="train_npz")
            raiz = resolverRaizPublicada(train) or Path(contexto.ruta_dataset).resolve()
            fuente_train["raiz_imagenes"] = str(raiz)
            rutas_train = _resolverRutas(
                literales["rutas_imagenes"], raiz, "train_npz", permitir_repetidas=bool(parametros.backbones),
            )
            metadatos = {campo: valores.to_numpy() for campo, valores in literales.items() if campo != "rutas_imagenes"}
            datos, calidad = interpretarMetadatos(literales)
            clases = leerClasesExperimentales(train.metadata)
            if clases:
                resumen[CLASES_EXPERIMENTALES] = clases
                for campo, mapeo in clases.items():
                    datos[campo] = datos[campo].replace(mapeo)
            resumen["datos"] = self._resumirDatos(datos, calidad, metadatos, advertencias, clases)
            if calidad["id_paciente"].eq("invalido").any():
                raise ValueError("El train canónico contiene valores de id_paciente estructuralmente inválidos")
        except ERRORES_OPERACION as exc:
            fallar((clave for clave in salidas if clave != RESUMEN), "datos de train", exc)
        else:
            orden = sorted(datos.index, key=lambda i: rutas_train[i].as_posix())
            cabezas = {}
            for diagnostico in parametros.diagnosticos:
                mayoritaria = f"mayoritaria_{diagnostico}"
                lineales = [f"{backbone}_nn_linear_{diagnostico}" for backbone in parametros.backbones]
                try:
                    etiquetas = self._prepararEtiquetas(datos.loc[orden], calidad, diagnostico, clases.get(diagnostico, {}))
                except ERRORES_OPERACION as exc:
                    fallar([clave for clave in [mayoritaria, *lineales] if clave in salidas], "etiquetas", exc)
                    continue
                observadas = len(set(etiquetas.valores))
                if observadas == 1:
                    advertencias.append(f"{diagnostico}: solo hay una clase observada en train.")
                if parametros.generar_mayoritaria:
                    modelo = _calcularMayoritaria(diagnostico, etiquetas, parametros.ponderar_por_paciente)
                    clases_modelo = _metadatosClases(diagnostico, clases)
                    modelo.update(clases_modelo)
                    resumen["mayoritaria"][diagnostico] = modelo
                    publicar(mayoritaria, modelo, {"diagnostico": diagnostico, "tipo_modelo": "mayoritaria", **clases_modelo})
                    resumen["dispositivo_calculo"] = "cpu"
                if not lineales:
                    continue
                if observadas < 2:
                    fallar(lineales, "etiquetas", ValueError(f"{diagnostico} requiere al menos dos clases observadas en train"))
                else:
                    cabezas[diagnostico] = etiquetas

            preparados = {}
            for backbone in parametros.backbones if cabezas else ():
                clave_npz, clave_json = f"train_{backbone}_npz", f"preprocesamiento_{backbone}"
                claves = [f"{backbone}_nn_linear_{d}" for d in cabezas]
                try:
                    for alias in (clave_npz, clave_json):
                        fuentes[alias] = identificarArtefactoEntrada(contexto.entradas[alias], alias, tipos[alias])
                    npz = contexto.entradas[clave_npz]
                    if leerClasesExperimentales(npz.metadata) != clases:
                        raise ValueError(f"El mapping de clases de {clave_npz} difiere del train canónico")
                    contrato, raiz_procesada = cargarContratoPreprocesamiento(
                        contexto.entradas[clave_json], npz, fuentes[clave_npz]["sha256"], backbone, contexto.ruta_dataset,
                    )
                    rutas, estados = self._validarCorrespondencia(
                        npz, clave_npz, contrato, raiz_procesada, fuente_train, rutas_train, metadatos,
                    )
                    fuentes[clave_npz]["raiz_imagenes"] = str(raiz_procesada)
                    preparados[backbone] = (rutas, contrato, estados)
                    if contrato.integridad_imagenes is None:
                        advertencias.append(f"{backbone}: contrato histórico sin verificación SHA-256 por imagen.")
                except ERRORES_OPERACION as exc:
                    fallar(claves, f"preprocesamiento ({backbone})", exc)

            if preparados:
                advertencias.append(
                    "Las pérdidas son medias de los lotes durante la optimización. "
                    "El checkpoint corresponde a la última época."
                )
                self._entrenarBackbones(preparados, cabezas, orden, semilla, resumen, publicar, fallar)
        resumen["reproducibilidad"]["determinismo"] = obtenerConfiguracionDeterminismo()
        resumen["artefactos"] = {clave: str(artefacto.ruta) for clave, artefacto in publicados.items()}
        resumen["artefactos_fallidos"] = {clave: error.model_dump() for clave, error in fallidos.items()}
        publicar(RESUMEN, resumen, {"semilla_efectiva": semilla})
        return ResultadosBaselines(
            type="baselines", duracion=time.perf_counter() - inicio, artefactos=publicados, artefactos_fallidos=fallidos,
        )

    def _entrenarBackbones(
        self, preparados: dict[BackboneVisual, tuple[list[Path], ContratoPreprocesamiento, dict[Path, EstadoArchivo]]],
        cabezas: dict[str, EtiquetasDiagnosticas], orden: list[int], semilla: int, resumen: dict,
        publicar: Callable[[str, dict, dict], Artefacto | None],
        fallar: Callable[[Iterable[str], str, Exception], None],
    ) -> None:
        parametros = self.parametros
        try:
            fijarSemilla(semilla)
            dispositivo = seleccionarDispositivo(parametros.dispositivo_calculo)
        except ERRORES_OPERACION as exc:
            fallar((f"{b}_nn_linear_{d}" for b in preparados for d in cabezas), "dispositivo", exc)
            return
        resumen["dispositivo_calculo"] = str(dispositivo)
        necesarias = {fila for etiquetas in cabezas.values() for fila in etiquetas.filas}
        filas = [fila for fila in orden if fila in necesarias]
        posiciones = {fila: i for i, fila in enumerate(filas)}
        for nombre, (rutas, contrato, estados) in preparados.items():
            try:
                imagenes = [rutas[fila] for fila in filas]
                if not contrato.procedencia_ordenada:
                    validarArchivosImagen(imagenes)
                backbone, dimension, pesos = crearBackbone(
                    nombre, dispositivo, identificador_pesos=contrato.pesos,
                )
                try:
                    inicio = time.perf_counter()
                    embeddings = extraerEmbeddings(
                        backbone, dimension, ImagenesPreparadas(imagenes, contrato, estados_verificados=estados),
                        dispositivo, parametros.batch_size, parametros.num_workers,
                    )
                    duracion_extraccion = time.perf_counter() - inicio
                finally:
                    del backbone
            except ERRORES_OPERACION as exc:
                fallar((f"{nombre}_nn_linear_{d}" for d in cabezas), f"extracción ({nombre})", exc)
                continue
            informacion = {
                "backbone": nombre,
                "pesos": pesos,
                "dimension_embedding": dimension,
                "resolucion": contrato.resolucion_salida.model_dump(),
                "preprocesamiento": contrato.model_dump(mode="json", exclude_none=True),
                "imagenes_procesadas": len(filas),
                "duracion_extraccion": duracion_extraccion,
                "dispositivo": str(dispositivo),
            }
            resumen["backbones"][nombre] = informacion
            for diagnostico, etiquetas in cabezas.items():
                clave = f"{nombre}_nn_linear_{diagnostico}"
                inicio_cabeza = time.perf_counter()
                try:
                    indices = [posiciones[fila] for fila in etiquetas.filas]
                    estado, historial = self._entrenarCabeza(embeddings[indices], etiquetas, dispositivo, semilla)
                except ERRORES_OPERACION as exc:
                    fallar([clave], "entrenamiento", exc)
                    continue
                clases_modelo = _metadatosClases(diagnostico, resumen.get(CLASES_EXPERIMENTALES, {}))
                metadatos = {
                    "tipo_modelo": "nn_linear",
                    "tipo_tarea": "clasificacion_binaria" if diagnostico == "diagnostico1" else "clasificacion_multiclase",
                    "diagnostico": diagnostico,
                    "backbone": nombre,
                    "pesos": pesos,
                    "dimension_embedding": dimension,
                    "dimension_salida": len(etiquetas.vocabulario),
                    "vocabulario": etiquetas.vocabulario,
                    "preprocesamiento": informacion["preprocesamiento"],
                    **clases_modelo,
                }
                registro = {
                    "diagnostico": diagnostico,
                    "backbone": nombre,
                    "numero_clases": len(etiquetas.vocabulario),
                    "numero_muestras": len(etiquetas.filas),
                    "optimizador": "AdamW",
                    "perdida": "CrossEntropyLoss",
                    "learning_rate": parametros.learning_rate,
                    "weight_decay": parametros.weight_decay,
                    "batch_size": parametros.batch_size,
                    "epocas": parametros.epocas,
                    "historial": historial,
                    "perdida_ultima_epoca": historial[-1]["perdida_train"],
                    "duracion": time.perf_counter() - inicio_cabeza,
                    "checkpoint": None,
                }
                resumen["entrenamiento"][clave] = registro
                artefacto = publicar(clave, {
                    "version_formato": FORMATO_CHECKPOINT_REFERENCIA,
                    "metadata": metadatos,
                    "estado_cabeza": estado,
                }, {"diagnostico": diagnostico, "backbone": nombre, "tipo_modelo": "nn_linear", **clases_modelo})
                if artefacto is not None:
                    registro["checkpoint"] = str(artefacto.ruta)
            del embeddings
