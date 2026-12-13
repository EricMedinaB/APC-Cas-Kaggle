"""
Created on 30/11/2026
@author: Eric Medina

Sonda lineal sobre embeddings de imágenes tricoscópicas ya preprocesadas.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass
from heapq import nsmallest
from pathlib import Path
from stat import S_ISREG

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from models.mod_artefactos import Artefacto, ErrorArtefacto, EspecificacionArtefacto
from models.mod_experimentos import (
    ENTRADAS_PREDICCION_CARACTERISTICAS,
    ParametrosPrediccionCaracteristicas,
    validarEntradasPrediccionCaracteristicas,
)
from models.mod_resultados import ResultadosPrediccionCaracteristicas
from src.experimentos.analisis_BD.estadisticas_bd import _resumenNumerico
from src.experimentos.contexto_experimento import ContextoExperimento
from src.experimentos.experimento_base import ExperimentoBase
from src.utils.archivos import guardarTexto
from src.utils.reproducibilidad import fijarSemilla, obtenerConfiguracionDeterminismo, sha256Archivo
from src.utils.utils_dataset import CARACTERISTICAS_INVARIANTES, CATEGORIAS_PELO_AFRO, FOTOTIPOS, cargarDataset, huellasPacientes
from src.utils.utils_entrenamiento import (
    FORMATO_CHECKPOINT,
    ContratoPreprocesamiento,
    ImagenesPreparadas,
    cargarContratoPreprocesamiento,
    crearBackbone,
    extraerEmbeddings,
    guardarCheckpoint,
    obtenerSemillaEfectiva,
    recorrerPerdidas,
    resolverRutaImagen,
    seleccionarDispositivo,
    validarArchivosImagen,
    validarCorrespondenciaProcesada,
    validarImagenesProcesadas,
    mismaEjecucionPreprocesamiento,
    validarOrigenesDisjuntos,
)
from src.utils.utils_evaluacion import MIN_PACIENTES_ORIENTATIVO, graficarHistorialPerdidas


VOCABULARIO_SEXO = ("M", "V", "M (trans)", "V (trans)")
VOCABULARIO_FOTOTIPO = tuple(map(int, FOTOTIPOS))
VOCABULARIOS_FIJOS = {"sexo": VOCABULARIO_SEXO, "fototipo": VOCABULARIO_FOTOTIPO, "pelo_afro": CATEGORIAS_PELO_AFRO}
FACTOR_DESEQUILIBRIO = 10
MODELO = "modelo_caracteristica"
RESUMEN = "resumen_entrenamiento"


@dataclass(frozen=True)
class ParticionProcesada:
    datos: pd.DataFrame
    calidad: pd.DataFrame
    raiz: Path
    contrato: ContratoPreprocesamiento

    def normalizarRutas(self) -> pd.Series:
        """Valida la ruta y el destino de los enlaces sin exigir que el archivo exista."""
        return self.datos["rutas_imagenes"].map(lambda valor: resolverRutaImagen(valor, self.raiz))


@dataclass(frozen=True)
class EtiquetasPreparadas:
    rutas: list[Path]
    valores: pd.Series
    pesos: np.ndarray
    resumen: dict


class ExperimentoPrediccionCaracteristicas(ExperimentoBase):
    def __init__(self, parametros: ParametrosPrediccionCaracteristicas) -> None:
        if not isinstance(parametros, ParametrosPrediccionCaracteristicas):
            raise TypeError("Se requieren ParametrosPrediccionCaracteristicas")
        super().__init__(parametros)
        self.parametros = parametros

    def obtenerSalidasPrevistas(self) -> dict[str, EspecificacionArtefacto]:
        return {MODELO: EspecificacionArtefacto(tipo="pt"), RESUMEN: EspecificacionArtefacto(tipo="json")}

    def _validarEntradas(self, contexto: ContextoExperimento) -> dict:
        validarEntradasPrediccionCaracteristicas(set(contexto.entradas))
        fuentes = {}
        for alias, artefacto in contexto.entradas.items():
            esperado = ENTRADAS_PREDICCION_CARACTERISTICAS[alias]
            if artefacto.tipo != esperado:
                raise ValueError(f"Tipo incorrecto para {alias}: se esperaba {esperado}, llegó {artefacto.tipo}")
            if not artefacto.ruta.is_file():
                raise FileNotFoundError(f"No existe el archivo de entrada {alias}: {artefacto.ruta}")
            sha256 = sha256Archivo(artefacto.ruta)
            if artefacto.metadata.get("sha256") not in (None, sha256):
                raise ValueError(f"El SHA-256 de {alias} no coincide con el artefacto publicado")
            fuentes[alias] = {"ruta": str(artefacto.ruta), "tipo": esperado, "sha256": sha256}
        return fuentes

    def _cargarParticion(self, contexto: ContextoExperimento, nombre: str, fuentes: dict) -> ParticionProcesada:
        npz = contexto.entradas[f"{nombre}_npz"]
        documento = contexto.entradas[f"{nombre}_preprocesamiento"]
        try:
            contrato, raiz = cargarContratoPreprocesamiento(
                documento, npz, fuentes[f"{nombre}_npz"]["sha256"],
                self.parametros.backbone if nombre == "train" else None, contexto.ruta_dataset,
            )
        except (ValueError, OSError) as exc:
            raise ValueError(f"Contrato de preprocesamiento de {nombre} ({documento.ruta}): {exc}") from exc

        datos, calidad = cargarDataset(npz.ruta)
        if datos.empty:
            raise ValueError(f"El NPZ de {nombre} está vacío")
        particion = ParticionProcesada(datos, calidad, raiz, contrato)
        if contrato.procedencia_ordenada:
            validarCorrespondenciaProcesada(contrato.procedencia, datos["rutas_imagenes"].tolist(), raiz)
        fuentes[f"{nombre}_npz"]["raiz_imagenes"] = str(raiz)
        if nombre == "validacion":
            fuentes[f"{nombre}_preprocesamiento"]["contrato"] = contrato.model_dump(mode="json", exclude_none=True)
        return particion

    @staticmethod
    def _validarPacientes(train: ParticionProcesada, validacion: ParticionProcesada | None) -> None:
        for nombre, particion in (("train", train), ("validacion", validacion)):
            if particion is not None:
                estado = particion.calidad["id_paciente"]
                if not estado.eq("valido").all():
                    raise ValueError(
                        f"El NPZ de {nombre} contiene id_paciente ausentes o inválidos "
                        f"en {int(estado.ne('valido').sum())} registros"
                    )
        if validacion is not None:
            compartidos = set(train.datos["id_paciente"]) & set(validacion.datos["id_paciente"])
            if compartidos:
                raise ValueError(f"Pacientes compartidos entre train y validación: {sorted(compartidos)[:8]}")

    @staticmethod
    def _validarImagenesDisjuntas(train: pd.Series, validacion: pd.Series) -> None:
        """Comprueba la identidad física en los NPZ completos sin abrir imágenes."""
        def identificar(rutas: pd.Series) -> dict[tuple[int, int] | Path, Path]:
            archivos = {}
            for ruta in dict.fromkeys(rutas):
                try:
                    informacion = ruta.stat()
                except FileNotFoundError:
                    # La existencia solo es obligatoria si la fila se usa.
                    continue
                if S_ISREG(informacion.st_mode):
                    identidad = (informacion.st_dev, informacion.st_ino) if informacion.st_ino else ruta
                    archivos[identidad] = ruta
            return archivos

        archivos_train = identificar(train)
        archivos_validacion = identificar(validacion)
        compartidos = archivos_train.keys() & archivos_validacion.keys()
        if compartidos:
            ejemplos = nsmallest(8, (
                str(archivos_train[identidad]) if archivos_train[identidad] == archivos_validacion[identidad]
                else f"{archivos_train[identidad]} ⇔ {archivos_validacion[identidad]}"
                for identidad in compartidos
            ))
            raise ValueError(
                f"Imágenes compartidas entre train y validación por identidad física: "
                f"{len(compartidos)} coincidencias ({', '.join(ejemplos)})"
            )

    def _prepararEtiquetas(
        self, particion: ParticionProcesada, nombre: str, vocabulario_train: list[str | int] | None,
        rutas_normalizadas: pd.Series | None = None,
    ) -> tuple[EtiquetasPreparadas, list[str | int]]:
        campo = self.parametros.caracteristica
        estado = particion.calidad[campo]
        validas = estado.eq("valido")
        datos = particion.datos.loc[validas, ["id_paciente", campo]]
        if campo in CARACTERISTICAS_INVARIANTES:
            recuentos = datos.groupby("id_paciente", sort=False)[campo].nunique()
            contradictorios = recuentos[recuentos.gt(1)]
            if not contradictorios.empty:
                raise ValueError(
                    f"Metadatos contradictorios de {campo} en {nombre} para "
                    f"{len(contradictorios)} pacientes: {contradictorios.index[:8].tolist()}"
                )
        seleccion = self.parametros.categorias_incluidas
        excluidas = datos.iloc[:0]
        if seleccion is not None:
            incluidas = datos[campo].isin(seleccion)
            excluidas = datos.loc[~incluidas]
            datos = datos.loc[incluidas]
        vocabulario = vocabulario_train if vocabulario_train is not None else []
        desconocidas = {}
        if campo != "edad":
            if vocabulario_train is None:
                if seleccion is not None and datos.empty:
                    raise ValueError(f"No quedan etiquetas utilizables de {campo} en {nombre} tras la selección")
                if datos[campo].nunique() < 2:
                    raise ValueError(f"Se requieren al menos dos categorías observadas de {campo} en train")
                if campo in VOCABULARIOS_FIJOS:
                    vocabulario = [categoria for categoria in VOCABULARIOS_FIJOS[campo]
                                   if seleccion is None or categoria in seleccion]
                else:
                    vocabulario = sorted(seleccion if seleccion is not None else datos[campo].unique())
            conocidas = datos[campo].isin(vocabulario)
            desconocidas = self._distribucion(datos.loc[~conocidas], campo)
            datos = datos.loc[conocidas]
        if datos.empty:
            raise ValueError(f"No quedan etiquetas utilizables de {campo} en {nombre}")

        if rutas_normalizadas is None:
            rutas_normalizadas = particion.normalizarRutas()
        rutas = rutas_normalizadas.loc[datos.index].tolist()
        if not particion.contrato.procedencia_ordenada:
            validarArchivosImagen(rutas)

        resumen = {
            "imagenes_totales": len(particion.datos),
            "pacientes_totales": particion.datos["id_paciente"].nunique(),
            "imagenes_con_etiqueta_valida": int(validas.sum()),
            "pacientes_con_etiqueta_valida": particion.datos.loc[validas, "id_paciente"].nunique(),
            "imagenes_utilizadas": len(datos),
            "pacientes_utilizados": datos["id_paciente"].nunique(),
            "imagenes_excluidas_ausentes": int(estado.eq("ausente").sum()),
            "imagenes_excluidas_invalidas": int(estado.eq("invalido").sum()),
            "imagenes_excluidas_desconocidas": sum(cuenta["imagenes"] for cuenta in desconocidas.values()),
            "categorias_desconocidas": desconocidas,
        }
        if seleccion is not None:
            pacientes_excluidas = set(excluidas["id_paciente"])
            resumen.update(
                imagenes_excluidas_por_configuracion=len(excluidas),
                pacientes_con_imagenes_excluidas_por_configuracion=len(pacientes_excluidas),
                pacientes_excluidos_por_configuracion=len(pacientes_excluidas - set(datos["id_paciente"])),
                categorias_excluidas_por_configuracion=self._distribucion(excluidas, campo),
            )
        if campo == "edad":
            resumen["edades"] = _resumenNumerico(datos[campo], "edad", "años", "imagen", (25, 75))
        else:
            resumen["distribucion"] = self._distribucion(datos, campo)
            resumen["categorias_sin_ejemplos"] = [
                categoria for categoria in vocabulario if str(categoria) not in resumen["distribucion"]
            ]

        pesos = np.ones(len(datos), dtype=np.float64)
        if self.parametros.ponderar_por_paciente:
            recuentos = Counter(datos["id_paciente"])
            pesos = np.array([1 / recuentos[paciente] for paciente in datos["id_paciente"]])
            pesos /= pesos.mean()
        return EtiquetasPreparadas(rutas, datos[campo], pesos, resumen), vocabulario

    def _advertenciasCategorias(
        self, vocabulario: list[str | int], train: EtiquetasPreparadas, validacion: EtiquetasPreparadas | None,
    ) -> list[str]:
        if not vocabulario:
            return []
        campo = self.parametros.caracteristica
        vacia = {"imagenes": 0, "pacientes": 0}
        avisos = []

        def formatearSoporte(cuenta: dict[str, int]) -> str:
            imagenes, pacientes = cuenta["imagenes"], cuenta["pacientes"]
            return f"{imagenes} {'imagen' if imagenes == 1 else 'imágenes'}, {pacientes} {'paciente' if pacientes == 1 else 'pacientes'}"

        for nombre, etiquetas in (("train", train), ("validación", validacion)):
            if etiquetas is None:
                continue
            distribucion = etiquetas.resumen["distribucion"]
            maximo = max(cuenta["pacientes"] for cuenta in distribucion.values())
            for categoria in vocabulario:
                cuenta = distribucion.get(str(categoria), vacia)
                pacientes = cuenta["pacientes"]
                cabecera = f"{campo} {categoria!r} en {nombre} ({formatearSoporte(cuenta)})"
                if pacientes == 0:
                    motivo = "sin muestras"
                    if nombre == "validación":
                        motivo += " para la selección del checkpoint"
                    elif validacion is not None:
                        en_validacion = validacion.resumen["distribucion"].get(str(categoria))
                        if en_validacion:
                            motivo += f"; presente en validación ({formatearSoporte(en_validacion)})"
                elif pacientes == 1:
                    motivo = "representada por un único paciente; sus imágenes no son observaciones independientes"
                elif pacientes < MIN_PACIENTES_ORIENTATIVO:
                    motivo = f"soporte reducido (umbral orientativo de {MIN_PACIENTES_ORIENTATIVO} pacientes)"
                elif maximo >= FACTOR_DESEQUILIBRIO * pacientes:
                    motivo = f"desequilibrio de soporte respecto a la categoría con {maximo} pacientes"
                else:
                    continue
                avisos.append(f"{cabecera}: {motivo}.")
            for categoria, cuenta in etiquetas.resumen.get("categorias_excluidas_por_configuracion", {}).items():
                avisos.append(
                    f"{campo} {categoria!r} en {nombre}: exclusión solicitada por configuración "
                    f"({formatearSoporte(cuenta)})."
                )
        return avisos

    @staticmethod
    def _distribucion(datos: pd.DataFrame, campo: str) -> dict:
        return {
            str(categoria): {"imagenes": len(grupo), "pacientes": grupo["id_paciente"].nunique()}
            for categoria, grupo in datos.groupby(campo)
        }

    @staticmethod
    def _normalizarEdad(train: EtiquetasPreparadas) -> dict:
        edades = train.valores.to_numpy(dtype=np.float64)
        media = float(np.average(edades, weights=train.pesos))
        desviacion = float(np.sqrt(np.average((edades - media) ** 2, weights=train.pesos)))
        return {
            "media_edad_train": media,
            "desviacion_edad_train": desviacion,
            "escala_edad_train": desviacion if desviacion >= 1e-8 else 1.0,
        }

    def _crearLotes(
        self, embeddings: Tensor, etiquetas: EtiquetasPreparadas, vocabulario: list[str | int],
        normalizacion_edad: dict | None, generador: torch.Generator | None = None,
    ) -> DataLoader:
        if normalizacion_edad is not None:
            valores = etiquetas.valores.to_numpy(dtype=np.float64)
            valores = (valores - normalizacion_edad["media_edad_train"]) / normalizacion_edad["escala_edad_train"]
            objetivo = torch.tensor(valores, dtype=torch.float32).unsqueeze(1)
        else:
            codigos = {categoria: indice for indice, categoria in enumerate(vocabulario)}
            objetivo = torch.tensor([codigos[valor] for valor in etiquetas.valores], dtype=torch.long)
        muestras = TensorDataset(embeddings, objetivo, torch.tensor(etiquetas.pesos, dtype=torch.float32))
        return DataLoader(
            muestras, batch_size=self.parametros.batch_size,
            shuffle=generador is not None, generator=generador,
        )

    def _entrenar(
        self, cabeza: nn.Linear, train: DataLoader, validacion: DataLoader | None,
        dispositivo: torch.device, criterio: nn.Module,
    ) -> tuple[dict[str, Tensor], list[dict], int, str]:
        parametros = self.parametros
        optimizador = torch.optim.AdamW(
            cabeza.parameters(), lr=parametros.learning_rate, weight_decay=parametros.weight_decay,
        )
        historial = []
        mejor_perdida = float("inf")
        mejor_estado = None
        epoca_seleccionada = 0
        motivo_parada = "epocas_completadas"
        for epoca in range(1, parametros.epocas + 1):
            registro = {"epoca": epoca, "perdida_train": recorrerPerdidas(cabeza, train, criterio, dispositivo, optimizador)}
            historial.append(registro)
            if validacion is None:
                continue
            perdida = recorrerPerdidas(cabeza, validacion, criterio, dispositivo)
            registro["perdida_validacion"] = perdida
            if perdida < mejor_perdida:
                mejor_perdida = perdida
                epoca_seleccionada = epoca
                mejor_estado = {clave: valor.detach().cpu().clone() for clave, valor in cabeza.state_dict().items()}
            elif (
                parametros.early_stopping and epoca < parametros.epocas
                and epoca - epoca_seleccionada >= parametros.paciencia
            ):
                motivo_parada = "early_stopping"
                break
        if mejor_estado is None:
            mejor_estado = {clave: valor.detach().cpu() for clave, valor in cabeza.state_dict().items()}
            epoca_seleccionada = len(historial)
        return mejor_estado, historial, epoca_seleccionada, motivo_parada

    def ejecutar(self, contexto: ContextoExperimento) -> ResultadosPrediccionCaracteristicas:
        inicio = time.perf_counter()
        parametros = self.parametros
        fuentes = self._validarEntradas(contexto)
        train = self._cargarParticion(contexto, "train", fuentes)
        validacion = None
        if "validacion_npz" in contexto.entradas:
            validacion = self._cargarParticion(contexto, "validacion", fuentes)
        self._validarPacientes(train, validacion)

        rutas_train = train.normalizarRutas()
        rutas_validacion = None
        if validacion is not None:
            rutas_validacion = validacion.normalizarRutas()
            self._validarImagenesDisjuntas(rutas_train, rutas_validacion)
            misma_ejecucion = mismaEjecucionPreprocesamiento(
                contexto.directorio, contexto.entradas["train_preprocesamiento"],
                contexto.entradas["validacion_preprocesamiento"],
            )
            validarOrigenesDisjuntos(train.contrato.procedencia, validacion.contrato.procedencia, misma_ejecucion=misma_ejecucion)
            asociacion = {"raiz_imagenes", "sha256_npz", "procedencia", "versiones_bibliotecas", "integridad_imagenes", "version_contrato"}
            if train.contrato.geometria.estrategia or validacion.contrato.geometria.estrategia:
                asociacion.update({"geometria", "transformaciones_aplicadas", "perfil", "recorte_marco"})
            if train.contrato.model_dump(exclude=asociacion) != validacion.contrato.model_dump(exclude=asociacion):
                raise ValueError("Train y validación tienen contratos de preprocesamiento incompatibles")
        estados_verificados = {}
        for particion, rutas in ((train, rutas_train), (validacion, rutas_validacion)):
            if particion is not None and particion.contrato.procedencia_ordenada:
                estados_verificados.update(validarImagenesProcesadas(
                    particion.contrato, particion.datos["rutas_imagenes"].tolist(), rutas.tolist(),
                ))
        etiquetas_train, vocabulario = self._prepararEtiquetas(train, "train", None, rutas_train)
        etiquetas_validacion = None
        if validacion is not None:
            etiquetas_validacion, _ = self._prepararEtiquetas(
                validacion, "validación", vocabulario, rutas_validacion,
            )
        regresion = parametros.caracteristica == "edad"
        normalizacion_edad = self._normalizarEdad(etiquetas_train) if regresion else None
        dimension_salida = 1 if regresion else len(vocabulario)
        criterio = nn.SmoothL1Loss(reduction="none") if regresion else nn.CrossEntropyLoss(reduction="none")

        semilla = obtenerSemillaEfectiva(parametros.seed_especifica)
        fijarSemilla(semilla)
        dispositivo = seleccionarDispositivo(parametros.dispositivo_calculo)
        backbone, dimension, pesos = crearBackbone(
            parametros.backbone, dispositivo, identificador_pesos=train.contrato.pesos,
        )
        cabeza = nn.Linear(dimension, dimension_salida).to(dispositivo)

        def prepararLotes(
            particion: ParticionProcesada, etiquetas: EtiquetasPreparadas,
            generador: torch.Generator | None = None,
        ) -> DataLoader:
            vectores = extraerEmbeddings(
                backbone, dimension, ImagenesPreparadas(
                    etiquetas.rutas, particion.contrato,
                    estados_verificados=estados_verificados if particion.contrato.integridad_imagenes is not None else None,
                ),
                dispositivo, parametros.batch_size, parametros.num_workers,
            )
            return self._crearLotes(vectores, etiquetas, vocabulario, normalizacion_edad, generador)

        lotes_train = prepararLotes(train, etiquetas_train, torch.Generator().manual_seed(semilla))
        lotes_validacion = None
        if validacion is not None and etiquetas_validacion is not None:
            lotes_validacion = prepararLotes(validacion, etiquetas_validacion)
        # Libera del dispositivo los parámetros congelados antes de entrenar la cabeza.
        backbone.cpu()
        estado_cabeza, historial, epoca, parada = self._entrenar(
            cabeza, lotes_train, lotes_validacion, dispositivo, criterio,
        )

        metadata = {
            "caracteristica": parametros.caracteristica,
            "tipo_tarea": "regresion" if regresion else "clasificacion_multiclase",
            "backbone": parametros.backbone,
            "pesos": pesos,
            "dimension_embedding": dimension,
            "dimension_salida": dimension_salida,
            "vocabulario": vocabulario,
            "normalizacion_edad": normalizacion_edad,
            "preprocesamiento": train.contrato.model_dump(mode="json", exclude_none=True),
            "metadata_entrenamiento": {
                "categorias_incluidas": parametros.categorias_incluidas,
                "pacientes_sha256_train": sorted(huellasPacientes(train.datos["id_paciente"])),
                **({"pacientes_sha256_validacion": sorted(huellasPacientes(validacion.datos["id_paciente"]))}
                   if validacion is not None else {}),
            },
        }
        checkpoint = {
            "version_formato": FORMATO_CHECKPOINT,
            "metadata": metadata,
            "estado_backbone": backbone.state_dict(),
            "estado_cabeza": estado_cabeza,
        }
        advertencias = []
        if any(p is not None and p.contrato.integridad_imagenes is None for p in (train, validacion)):
            advertencias.append("Algún contrato es histórico y carece de verificación SHA-256 por imagen.")
            if validacion is not None:
                advertencias.append("La comparación entre particiones tiene cobertura limitada para copias binarias de originales.")
        if validacion is None:
            advertencias.append("Entrenamiento fijo sin validación ni early stopping.")
        elif etiquetas_validacion.resumen["categorias_desconocidas"]:
            advertencias.append("La pérdida de validación solo refleja las categorías conocidas en train.")
        advertencias.extend(self._advertenciasCategorias(vocabulario, etiquetas_train, etiquetas_validacion))
        if normalizacion_edad and normalizacion_edad["desviacion_edad_train"] < 1e-8:
            advertencias.append("La desviación de edad de train es casi nula. Se utiliza escala de un año.")
        resumen = {
            "id_experimento": parametros.id,
            "modelo": {
                **metadata, "perdida": type(criterio).__name__,
                "categorias_incluidas": parametros.categorias_incluidas,
            },
            "dispositivo_calculo": str(dispositivo),
            "semilla_efectiva": semilla,
            "fuentes": fuentes,
            "datos": {
                "train": etiquetas_train.resumen,
                "validacion": etiquetas_validacion.resumen if etiquetas_validacion else None,
            },
            "entrenamiento": {
                "optimizador": "AdamW",
                "learning_rate": parametros.learning_rate,
                "weight_decay": parametros.weight_decay,
                "batch_size": parametros.batch_size,
                "num_workers": parametros.num_workers,
                "epocas_solicitadas": parametros.epocas,
                "epocas_ejecutadas": len(historial),
                "ponderar_por_paciente": parametros.ponderar_por_paciente,
                "criterio_ponderacion": (
                    "Igual peso total por paciente en cada partición y en la normalización de edad de train."
                    if parametros.ponderar_por_paciente else "Igual peso por imagen."
                ),
                "early_stopping_solicitado": parametros.early_stopping,
                "early_stopping_aplicado": validacion is not None and parametros.early_stopping,
                "paciencia": parametros.paciencia,
                "criterio_seleccion": "menor_perdida_validacion" if validacion is not None else "ultima_epoca",
                "epoca_seleccionada": epoca,
            },
            "historial": historial,
            "resultado": {
                "epoca_seleccionada": epoca,
                "motivo_parada": parada,
                "advertencias": advertencias,
                "test_utilizado": False,
                "reproducibilidad": {
                    "torch": str(torch.__version__),
                    "cuda": torch.version.cuda,
                    "determinismo": obtenerConfiguracionDeterminismo(),
                    "alcance": "La semilla controla la inicialización y los lotes. CPU, CUDA y distintas versiones pueden dar resultados diferentes.",
                },
            },
        }
        return self._guardarArtefactos(
            Path(contexto.directorio).resolve(), checkpoint, resumen, inicio, contexto.mostrar_imagenes,
        )

    def _guardarArtefactos(
        self, directorio: Path, checkpoint: dict, resumen: dict, inicio: float, mostrar: bool,
    ) -> ResultadosPrediccionCaracteristicas:
        ruta_modelo = directorio / f"{MODELO}.pt"
        ruta_resumen = directorio / f"{RESUMEN}.json"
        artefactos = {}
        fallidos = {}
        referencias = {
            "caracteristica": self.parametros.caracteristica,
            "backbone": self.parametros.backbone,
            "epoca_seleccionada": resumen["resultado"]["epoca_seleccionada"],
        }
        try:
            guardarCheckpoint(checkpoint, ruta_modelo)
            huella = sha256Archivo(ruta_modelo)
            artefactos[MODELO] = Artefacto(
                tipo="pt", ruta=ruta_modelo,
                metadata={**referencias, "pesos": checkpoint["metadata"]["pesos"], "sha256": huella},
            )
            resumen["resultado"]["sha256_checkpoint"] = huella
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            fallidos[MODELO] = ErrorArtefacto(tipo="pt", error=f"{type(exc).__name__}: {exc}")
        resumen["resultado"]["checkpoint_guardado"] = MODELO in artefactos
        resumen["resultado"]["checkpoint"] = ruta_modelo.name if MODELO in artefactos else None
        if MODELO in fallidos:
            resumen["resultado"]["advertencias"].append(fallidos[MODELO].error)
        else:
            ruta_grafico = directorio / "graficos" / "historial_perdidas.png"
            try:
                graficarHistorialPerdidas(
                    resumen["historial"], referencias["epoca_seleccionada"],
                    resumen["resultado"]["motivo_parada"], ruta_grafico, mostrar,
                )
                resumen["resultado"]["grafico_historial_perdidas"] = ruta_grafico.relative_to(directorio).as_posix()
            except (OSError, ValueError, RuntimeError, ImportError) as exc:
                resumen["resultado"]["advertencias"].append(f"No se pudo guardar la gráfica de pérdidas: {exc}")
        resumen["resultado"]["duracion_segundos"] = time.perf_counter() - inicio
        try:
            guardarTexto(json.dumps(resumen, ensure_ascii=False, indent=2, allow_nan=False) + "\n", ruta_resumen)
            artefactos[RESUMEN] = Artefacto(tipo="json", ruta=ruta_resumen, metadata=referencias)
        except (OSError, TypeError, ValueError) as exc:
            fallidos[RESUMEN] = ErrorArtefacto(tipo="json", error=f"{type(exc).__name__}: {exc}")
        return ResultadosPrediccionCaracteristicas(
            duracion=time.perf_counter() - inicio, artefactos=artefactos, artefactos_fallidos=fallidos,
        )
