"""
Created on 10/11/2026
@author: Eric Medina
"""

from __future__ import annotations

from typing import Annotated, Literal, TypeAlias, Union

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from models.mod_artefactos import Artefacto, ErrorArtefacto


# ==========
# RESULTADOS
# ==========

# =============================
# CLASE BASE CON CAMPOS COMUNES
# =============================

class ResultadosExperimentoBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    duracion: float
    artefactos: dict[str, Artefacto] = Field(default_factory=dict) # str es la clave de Referencia Artefacto
    artefactos_fallidos: dict[str, ErrorArtefacto] = Field(default_factory=dict)

    def tieneFallos(self) -> bool:
        return bool(self.artefactos_fallidos)


# =========================================
# INFRAESTRUCTURA: IMPORTACIÓN DE ARTEFACTOS
# =========================================

class ResultadosImportarArtefactos(ResultadosExperimentoBase):
    type: Literal["importar_artefactos"] = "importar_artefactos"


# ============================
# ANÁLISIS DE LA BASE DE DATOS
# ============================

# Auditoría de calidad de datos, imágenes y etiquetas
class ResultadosAuditoriaCalidad(ResultadosExperimentoBase):
    type: Literal["auditoria_calidad"] = "auditoria_calidad"


class ResumenAuditoriaCalidad(BaseModel):
    """Indicadores globales de calidad; no son el estado del experimento."""

    model_config = ConfigDict(extra="forbid")

    estado_calidad: Literal["apto", "requiere_revision", "no_apto"]
    total_imagenes: int = Field(ge=0)
    total_pacientes: int = Field(ge=0)
    imagenes_legibles: int = Field(ge=0)
    imagenes_requieren_revision: int = Field(ge=0)
    porcentaje_imagenes_requieren_revision: float = Field(ge=0, le=100)
    incidencias_totales: int = Field(ge=0)
    incidencias_por_severidad: dict[str, int]
    incidencias_por_categoria: dict[str, int]
    incidencias_por_codigo: dict[str, int]
    imagenes_por_diagnostico_1: dict[str, int]
    imagenes_por_diagnostico_2: dict[str, int]
    imagenes_por_formato: dict[str, int]
    pacientes_por_diagnostico_1: dict[str, int]
    pacientes_por_diagnostico_2: dict[str, int]
    imagenes_por_paciente: dict[str, float]
    grupos_duplicados_exactos: int = Field(ge=0)
    comprobaciones: dict[str, bool]

# Generación de particiones y archivos NPZ/CSV
class ResultadosGenerarParticiones(ResultadosExperimentoBase):
    type: Literal["generar_particiones"] = "generar_particiones"

# Estadísticas descriptivas de pacientes e imágenes
class ResultadosEstadisticasBD(ResultadosExperimentoBase):
    """Publica el resumen y los JSON de los bloques estadísticos activados."""

    type: Literal["estadisticas_bd"] = "estadisticas_bd"

# Análisis de correlaciones y asociaciones entre características y diagnósticos
class ResultadosCorrelaciones(ResultadosExperimentoBase):
    type: Literal["correlaciones"] = "correlaciones"

# Predicción de características del paciente a partir de imágenes
class ResultadosPrediccionCaracteristicas(ResultadosExperimentoBase):
    type: Literal["prediccion_caracteristicas"] = "prediccion_caracteristicas"


class ResultadosEvaluarPrediccionCaracteristicas(ResultadosExperimentoBase):
    type: Literal["evaluar_prediccion_caracteristicas"] = "evaluar_prediccion_caracteristicas"
    incidencias: dict[str, str] = Field(default_factory=dict)

    def tieneFallos(self) -> bool:
        return super().tieneFallos() or bool(self.incidencias)


# ===============================
# ENTRENAMIENTO DE CLASIFICADORES
# ===============================

class ResultadosPreprocesarImagenes(ResultadosExperimentoBase):
    type: Literal["preprocesar_imagenes"] = "preprocesar_imagenes"
    resumen: dict[str, JsonValue] = Field(default_factory=dict)


class ResultadosBaselines(ResultadosExperimentoBase):
    """Publica el resumen y los modelos que se hayan podido entrenar."""

    type: Literal["baselines"] = "baselines"

class ResultadosCompararModelosCongelados(ResultadosExperimentoBase):
    type: Literal["comparar_modelos_congelados"] = "comparar_modelos_congelados"
    incidencias: dict[str, str] = Field(default_factory=dict)

    def tieneFallos(self) -> bool:
        return super().tieneFallos() or bool(self.incidencias)


# Comparación de resoluciones de entrada
class ResultadosCompararResoluciones(ResultadosExperimentoBase):
    type: Literal["comparar_resoluciones"] = "comparar_resoluciones"

# Comparación de estrategias de data augmentation
class ResultadosCompararAumentaciones(ResultadosExperimentoBase):
    type: Literal["comparar_aumentaciones"] = "comparar_aumentaciones"

class ResultadosCompararEnsembles(ResultadosExperimentoBase):
    type: Literal["comparar_ensembles"] = "comparar_ensembles"
    incidencias: dict[str, str] = Field(default_factory=dict)

    def tieneFallos(self) -> bool:
        return super().tieneFallos() or bool(self.incidencias)


# ======================
# FINE-TUNING DE MODELOS
# ======================

# Fine-tuning parcial de capas
class ResultadosFineTuningParcial(ResultadosExperimentoBase):
    type: Literal["fine_tuning_parcial"] = "fine_tuning_parcial"

# Visual Prompt Tuning profundo (VPT-deep)
class ResultadosFineTuningVPT(ResultadosExperimentoBase):
    type: Literal["fine_tuning_vpt"] = "fine_tuning_vpt"

# Fine-tuning mediante LoRA
class ResultadosFineTuningLoRA(ResultadosExperimentoBase):
    type: Literal["fine_tuning_lora"] = "fine_tuning_lora"


# ========================
# EVALUACIÓN DE EMBEDDINGS
# ========================

# Visualización de embeddings mediante UMAP
class ResultadosUMAP(ResultadosExperimentoBase):
    type: Literal["umap"] = "umap"

# Métricas de calidad de embeddings (Silhouette, Davies–Bouldin, Calinski–Harabasz)
class ResultadosMetricasEmbeddings(ResultadosExperimentoBase):
    type: Literal["metricas_embeddings"] = "metricas_embeddings"

# Evaluación mediante k-NN y Neighborhood Purity
class ResultadosEvaluarKNN(ResultadosExperimentoBase):
    type: Literal["evaluar_knn"] = "evaluar_knn"

# Evaluación mediante K-Means (ARI, NMI, AMI)
class ResultadosEvaluarKMeans(ResultadosExperimentoBase):
    type: Literal["evaluar_kmeans"] = "evaluar_kmeans"


# ============================================
# EVALUACIÓN DEL RENDIMIENTO DE CLASIFICADORES
# ============================================

class ResultadosEvaluarClasificadores(ResultadosExperimentoBase):
    type: Literal["evaluar_clasificadores"] = "evaluar_clasificadores"
    incidencias: dict[str, str] = Field(default_factory=dict)

    def tieneFallos(self) -> bool:
        return super().tieneFallos() or bool(self.incidencias)

# Comparación estadística entre modelos mediante bootstrap agrupado por paciente
class ResultadosCompararModelosBootstrap(ResultadosExperimentoBase):
    type: Literal["comparar_modelos_bootstrap"] = "comparar_modelos_bootstrap"

# Evaluación y agregación de predicciones por paciente
class ResultadosEvaluarPacientes(ResultadosExperimentoBase):
    type: Literal["evaluar_pacientes"] = "evaluar_pacientes"

# Análisis de errores de clasificación (FP, FN, etc.)
class ResultadosAnalizarErrores(ResultadosExperimentoBase):
    type: Literal["analizar_errores"] = "analizar_errores"


# =============================
# CALIBRACIÓN DE CLASIFICADORES
# =============================

# Aplicación de métodos de calibración (Temperature, Platt, Isotonic, etc.)
class ResultadosCalibrarModelos(ResultadosExperimentoBase):
    type: Literal["calibrar_modelos"] = "calibrar_modelos"

# Comparación y selección de calibradores
class ResultadosSeleccionarCalibrador(ResultadosExperimentoBase):
    type: Literal["seleccionar_calibrador"] = "seleccionar_calibrador"


# =========================
# EVALUACIÓN DE CALIBRACIÓN
# =========================

# Evaluación del calibrado (ECE, Brier, NLL, etc.)
class ResultadosEvaluarCalibracion(ResultadosExperimentoBase):
    type: Literal["evaluar_calibracion"] = "evaluar_calibracion"

# Análisis de predicciones inseguras y errores con alta confianza
class ResultadosAnalizarPrediccionesInseguras(ResultadosExperimentoBase):
    type: Literal["analizar_predicciones_inseguras"] = "analizar_predicciones_inseguras"

# Evaluación de incertidumbre mediante ensembles
class ResultadosIncertidumbreEnsemble(ResultadosExperimentoBase):
    type: Literal["incertidumbre_ensemble"] = "incertidumbre_ensemble"


# =======================
# APLICACIÓN DE XAI LOCAL
# =======================

# Generación de explicaciones locales mediante métodos XAI
class ResultadosGenerarXAILocal(ResultadosExperimentoBase):
    type: Literal["generar_xai_local"] = "generar_xai_local"


# =======================
# EVALUACIÓN DE XAI LOCAL
# =======================

# Sanity checks: aleatorización de pesos y etiquetas
class ResultadosSanityChecksXAI(ResultadosExperimentoBase):
    type: Literal["sanity_checks_xai"] = "sanity_checks_xai"

# Evaluación de fidelidad mediante SaCo
class ResultadosSaCo(ResultadosExperimentoBase):
    type: Literal["saco"] = "saco"

# Evaluación de fidelidad mediante Deletion, Insertion y otras métricas
class ResultadosFidelidadXAI(ResultadosExperimentoBase):
    type: Literal["fidelidad_xai"] = "fidelidad_xai"

# Evaluación de estabilidad de explicaciones
class ResultadosEstabilidadXAI(ResultadosExperimentoBase):
    type: Literal["estabilidad_xai"] = "estabilidad_xai"

# Revisión clínica de explicaciones XAI
class ResultadosRevisionClinicaXAI(ResultadosExperimentoBase):
    type: Literal["revision_clinica_xai"] = "revision_clinica_xai"


# ======================
# ANÁLISIS DE XAI GLOBAL
# ======================

# Análisis global de patrones de explicaciones
class ResultadosPatronesXAIGlobal(ResultadosExperimentoBase):
    type: Literal["patrones_xai_global"] = "patrones_xai_global"

# Detección de shortcuts mediante modificaciones controladas de imágenes
class ResultadosShortcutsManual(ResultadosExperimentoBase):
    type: Literal["shortcuts_manual"] = "shortcuts_manual"

# Generación y evaluación de contrafactuales mediante GANterfactual/CycleGAN
class ResultadosGANterfactual(ResultadosExperimentoBase):
    type: Literal["ganterfactual"] = "ganterfactual"


# =========================================
# EVALUACIÓN FINAL: TESTS INTERNO Y EXTERNO
# =========================================

# Reentrenamiento del modelo final con el protocolo seleccionado
class ResultadosReentrenarModeloFinal(ResultadosExperimentoBase):
    type: Literal["reentrenar_modelo_final"] = "reentrenar_modelo_final"

# Estadísticas descriptivas del conjunto de test
class ResultadosEstadisticasTestDescriptivas(ResultadosExperimentoBase):
    type: Literal["estadisticas_test_descriptivas"] = "estadisticas_test_descriptivas"

# Evaluación sobre test interno
class ResultadosTestInterno(ResultadosExperimentoBase):
    type: Literal["test_interno"] = "test_interno"

# Evaluación sobre test externo independiente
class ResultadosTestExterno(ResultadosExperimentoBase):
    type: Literal["test_externo"] = "test_externo"

# Evaluación por subgrupos demográficos y de adquisición
class ResultadosEvaluacionSubgrupos(ResultadosExperimentoBase):
    type: Literal["evaluacion_subgrupos"] = "evaluacion_subgrupos"


# =================================
# REPRODUCIBILIDAD Y VERIFICACIONES
# =================================

# Comprobación del entorno y reproducibilidad
class ResultadosComprobarEntorno(ResultadosExperimentoBase):
    type: Literal["comprobar_entorno"] = "comprobar_entorno"

# Verificación de consistencia del modelo al guardar y cargar checkpoints
class ResultadosVerificarConsistenciaCheckpoint(ResultadosExperimentoBase):
    type: Literal["verificar_consistencia_checkpoint"] = "verificar_consistencia_checkpoint"


# ============================
# UNIÓN DE RESULTADOS POR TIPO
# ============================

ResultadosExperimento: TypeAlias  = Annotated[
    Union[
        ResultadosImportarArtefactos,
        # ============================
        # ANÁLISIS DE LA BASE DE DATOS
        # ============================
        ResultadosAuditoriaCalidad,
        ResultadosGenerarParticiones,
        ResultadosEstadisticasBD,
        ResultadosCorrelaciones,
        ResultadosPrediccionCaracteristicas,
        ResultadosEvaluarPrediccionCaracteristicas,

        # ===============================
        # ENTRENAMIENTO DE CLASIFICADORES
        # ===============================
        ResultadosPreprocesarImagenes,
        ResultadosBaselines,
        ResultadosCompararModelosCongelados,
        ResultadosCompararResoluciones,
        ResultadosCompararAumentaciones,
        ResultadosCompararEnsembles,

        # ======================
        # FINE-TUNING DE MODELOS
        # ======================
        ResultadosFineTuningParcial,
        ResultadosFineTuningVPT,
        ResultadosFineTuningLoRA,

        # ========================
        # EVALUACIÓN DE EMBEDDINGS
        # ========================
        ResultadosUMAP,
        ResultadosMetricasEmbeddings,
        ResultadosEvaluarKNN,
        ResultadosEvaluarKMeans,

        # ============================================
        # EVALUACIÓN DEL RENDIMIENTO DE CLASIFICADORES
        # ============================================
        ResultadosEvaluarClasificadores,
        ResultadosCompararModelosBootstrap,
        ResultadosEvaluarPacientes,
        ResultadosAnalizarErrores,

        # =============================
        # CALIBRACIÓN DE CLASIFICADORES
        # =============================
        ResultadosCalibrarModelos,
        ResultadosSeleccionarCalibrador,

        # =========================
        # EVALUACIÓN DE CALIBRACIÓN
        # =========================
        ResultadosEvaluarCalibracion,
        ResultadosAnalizarPrediccionesInseguras,
        ResultadosIncertidumbreEnsemble,

        # =======================
        # APLICACIÓN DE XAI LOCAL
        # =======================
        ResultadosGenerarXAILocal,

        # =======================
        # EVALUACIÓN DE XAI LOCAL
        # =======================
        ResultadosSanityChecksXAI,
        ResultadosSaCo,
        ResultadosFidelidadXAI,
        ResultadosEstabilidadXAI,
        ResultadosRevisionClinicaXAI,

        # ======================
        # ANÁLISIS DE XAI GLOBAL
        # ======================
        ResultadosPatronesXAIGlobal,
        ResultadosShortcutsManual,
        ResultadosGANterfactual,

        # =========================================
        # EVALUACIÓN FINAL: TESTS INTERNO Y EXTERNO
        # =========================================
        ResultadosReentrenarModeloFinal,
        ResultadosEstadisticasTestDescriptivas,
        ResultadosTestInterno,
        ResultadosTestExterno,
        ResultadosEvaluacionSubgrupos,

        # =================================
        # REPRODUCIBILIDAD Y VERIFICACIONES
        # =================================
        ResultadosComprobarEntorno,
        ResultadosVerificarConsistenciaCheckpoint,
    ],
    Field(discriminator="type")
]

# =====================
# REGISTRO DE EJECUCIÓN
# =====================

EstadoExperimento = Literal[
    "exitoso",
    "con_fallos",
    "fallido",
    "bloqueado",
    "cancelado"
]

class RegistroEjecucionExperimento(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id_experimento: Annotated[int, Field(ge=0)]
    resultados: ResultadosExperimento | None = None
    estado: EstadoExperimento
    error: ErrorEjecucion | None = None

    @model_validator(mode="after")
    def validarCoherencia(self):

        # Los experimentos exitosos o con fallos parciales
        # deben contener resultados.
        if self.estado in ("exitoso", "con_fallos"):

            if self.resultados is None:
                raise ValueError(
                    f"El experimento {self.id_experimento} "
                    f"tiene estado '{self.estado}', "
                    "pero no contiene resultados."
                )

            if self.error is not None:
                raise ValueError(
                    "Los estados 'exitoso' y 'con_fallos' "
                    "no deben contener un ErrorEjecucion."
                )

            # Los fallos parciales deben estar detallados en los resultados.
            if self.estado == "exitoso":
                if self.resultados.tieneFallos():
                    raise ValueError(
                        "Un experimento exitoso no puede "
                        "contener artefactos fallidos ni incidencias."
                    )

            if self.estado == "con_fallos":
                if not self.resultados.tieneFallos():
                    raise ValueError(
                        "Un experimento con fallos debe "
                        "declarar al menos un artefacto fallido o una incidencia."
                    )

        # Un fallo completo puede conservar resultados
        # para diagnóstico, pero siempre debe tener error.
        elif self.estado == "fallido":

            if self.error is None:
                raise ValueError(
                    "Un experimento fallido debe contener "
                    "un ErrorEjecucion."
                )

        # Los experimentos bloqueados y cancelados
        # no han ejecutado su método ejecutar().
        elif self.estado in ("bloqueado", "cancelado"):

            if self.resultados is not None:
                raise ValueError(
                    f"Un experimento '{self.estado}' "
                    "no puede contener resultados."
                )

            if self.error is not None:
                raise ValueError(
                    f"Un experimento '{self.estado}' "
                    "no debe contener ErrorEjecucion."
                )

        return self


class ErrorEjecucion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    
    tipo: str
    mensaje: str
