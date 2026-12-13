"""
Created on 10/11/2026
@author: Eric Medina
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Annotated, Literal, TypeAlias, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
    ValidationInfo,
)

from models.mod_artefactos import ReferenciaArtefacto
from models.mod_clasificadores import ClasificadorLinear, EnteroPositivo
from models.mod_comparacion_congelados import (
    GridClasificador, GridEntrenamiento, GuardadoModelos, OpcionesComparacion,
)
from models.mod_comparacion_ensembles import (
    CombinacionesAutomaticas, DefinicionEnsemble, EvaluacionEnsembles, PredictorCandidato,
)
from models.mod_metricas_clasificacion import GraficosComparativos, SeleccionMetricasClasificacion
from src.utils import utils_preprocesamiento as preprocesamiento
from models.modelos import CampoDiagnostico, Seed

# ============
# EXPERIMENTOS
# ============

# =================================
# CLASE BASE CON PARÁMETROS COMUNES
# =================================

class ParametrosExperimentoBase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: Annotated[int, Field(ge=0)]
    dependencias: list[DependenciaParametrosExperimento] = Field(default_factory=list)
    seed_especifica: Seed | None = None

    @field_validator("dependencias")
    @classmethod
    def validarDependencias(
        cls, dependencias: list[DependenciaParametrosExperimento]
    ) -> list[DependenciaParametrosExperimento]:
        """Exige productores distintos y nombres de entrada únicos para todo el experimento."""

        ids_vistos = set()
        nombres_vistos = set()

        for dependencia in dependencias:
            if dependencia.id_experimento in ids_vistos:
                raise ValueError(
                    f"El experimento {dependencia.id_experimento} aparece "
                    f"más de una vez en las dependencias"
                )

            ids_vistos.add(dependencia.id_experimento)

            # La clave de salida actúa como nombre de entrada si no hay alias.
            for artefacto in dependencia.artefactos:
                nombre = artefacto.entrada if artefacto.entrada is not None else artefacto.clave

                if nombre in nombres_vistos:
                    raise ValueError(
                        f"El nombre '{nombre}' "
                        f"aparece más de una vez en las dependencias"
                    )

                nombres_vistos.add(nombre)

        return dependencias

    @model_validator(mode="after")
    def validarDependenciasPropias(self):
        for dependencia in self.dependencias:
            if dependencia.id_experimento == self.id:
                raise ValueError(
                    f"El experimento {self.id} no puede "
                    "depender de sí mismo"
                )

        return self


# Dependencias

class DependenciaParametrosExperimento(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id_experimento: Annotated[int, Field(ge=0)]
    artefactos: list[ReferenciaArtefacto] = Field(default_factory=list)


# =========================================
# INFRAESTRUCTURA: IMPORTACIÓN DE ARTEFACTOS
# =========================================

class SolicitudImportacionArtefacto(BaseModel):
    """Salida de un experimento previo que se publica con una nueva clave."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    clave_origen: str = Field(min_length=1)
    clave_salida: str = Field(
        min_length=1,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$"
    )
    tipo: str = Field(min_length=1)


class ParametrosImportarArtefactos(ParametrosExperimentoBase):
    """Importa artefactos de UN experimento de UNA ejecución anterior."""

    type: Literal["importar_artefactos"] = "importar_artefactos"
    ruta_run_origen: Path
    id_experimento_origen: Annotated[int, Field(ge=0)]
    artefactos_a_importar: list[SolicitudImportacionArtefacto] = Field(min_length=1)

    @field_validator("ruta_run_origen", mode="before")
    @classmethod
    def validarRunOrigen(cls, valor: str | Path, info: ValidationInfo) -> Path:
        """Resuelve las rutas relativas respecto al JSON de configuración.

        Si se crea el modelo directamente en Python, utiliza el directorio
        de trabajo actual. No comprueba la existencia de la ejecución origen.
        """
        if not isinstance(valor, (str, Path)):
            return valor  # Pydantic validará y rechazará el tipo incorrecto.

        if isinstance(valor, str) and not valor.strip():
            raise ValueError("La ruta de la ejecución de origen no puede estar vacía")

        ruta = Path(valor).expanduser()
        if not ruta.is_absolute():
            contexto = info.context if isinstance(info.context, dict) else {}
            directorio_base = Path(
                contexto.get("directorio_configuracion", Path.cwd())
            )
            ruta = directorio_base / ruta

        return ruta.resolve()

    @field_validator("artefactos_a_importar")
    @classmethod
    def validarClavesImportacion(
        cls, solicitudes: list[SolicitudImportacionArtefacto]
    ) -> list[SolicitudImportacionArtefacto]:
        origenes: set[str] = set()
        salidas: set[str] = set()
        for solicitud in solicitudes:
            if solicitud.clave_origen in origenes:
                raise ValueError(
                    f"Clave de origen duplicada: {solicitud.clave_origen}"
                )
            if solicitud.clave_salida in salidas:
                raise ValueError(
                    f"Clave de salida duplicada: {solicitud.clave_salida}"
                )
            origenes.add(solicitud.clave_origen)
            salidas.add(solicitud.clave_salida)
        return solicitudes


# ============================
# ANÁLISIS DE LA BASE DE DATOS
# ============================

TIPOS_EDA_BRISC = frozenset({
    "auditoria_calidad", "estadisticas_bd", "extraer_caracteristicas",
    "correlaciones", "generar_particiones",
})
ENTRADA_CARACTERISTICAS = "caracteristicas_imagenes"


class ParametrosEDABRISC(ParametrosExperimentoBase):
    formato_graficos: Literal["png", "svg"] = "png"


class ParametrosAuditoriaCalidad(ParametrosEDABRISC):
    type: Literal["auditoria_calidad"] = "auditoria_calidad"


class ParametrosGenerarParticiones(ParametrosEDABRISC):
    type: Literal["generar_particiones"] = "generar_particiones"
    n_folds: int = Field(default=5, ge=2, strict=True)


class ParametrosEstadisticasBD(ParametrosEDABRISC):
    type: Literal["estadisticas_bd"] = "estadisticas_bd"


class ParametrosExtraerCaracteristicas(ParametrosEDABRISC):
    type: Literal["extraer_caracteristicas"] = "extraer_caracteristicas"


class ParametrosCorrelaciones(ParametrosEDABRISC):
    type: Literal["correlaciones"] = "correlaciones"

    @model_validator(mode="after")
    def validarEntradaCaracteristicas(self):
        alias = {
            referencia.entrada if referencia.entrada is not None else referencia.clave
            for dependencia in self.dependencias for referencia in dependencia.artefactos
        }
        if alias != {ENTRADA_CARACTERISTICAS}:
            raise ValueError(f"correlaciones requiere la entrada {ENTRADA_CARACTERISTICAS}")
        return self


BackboneVisual = Literal["resnet50", "vit_b_16", "convnext_base", "dinov2_vitb14"]
ModalidadEvaluacion = Literal["imagen", "imagen_ponderada_paciente", "paciente_agregado"]


class BootstrapEvaluacion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    activar: bool = Field(default=True, strict=True)
    numero_remuestreos: int = Field(default=2000, ge=2, le=100_000, strict=True)
    nivel_confianza: float = Field(default=0.95, gt=0, lt=1, strict=True)
    comparar_baselines: bool = Field(default=True, strict=True)


class OpcionesEvaluacionPacientes(BaseModel):
    modalidades_evaluacion: tuple[ModalidadEvaluacion, ...] = Field(default=("imagen",), min_length=1)
    bootstrap: BootstrapEvaluacion | None = None

    @field_validator("modalidades_evaluacion")
    @classmethod
    def validarModalidadesUnicas(cls, modalidades: tuple[ModalidadEvaluacion, ...]) -> tuple[ModalidadEvaluacion, ...]:
        if len(set(modalidades)) != len(modalidades):
            raise ValueError("Las modalidades de evaluación deben ser únicas")
        return modalidades


# ===============================
# ENTRENAMIENTO DE CLASIFICADORES
# ===============================

ASIGNACIONES_BRISC = "asignaciones_particiones"
GANADORA_BRISC = "configuracion_ganadora"
ENTRADAS_PREPROCESADAS_BRISC = {
    "dataset_preprocesado": "csv",
    "configuracion_preprocesamiento": "json",
    "imagenes_preprocesadas": "directorio",
}
TIPOS_ENTRENAMIENTO_BRISC = frozenset({
    "baselines", "preprocesar_imagenes", "comparar_modelos_congelados", "entrenar_modelo_final",
})


class ParametrosEntrenamientoBRISC(ParametrosExperimentoBase):
    def tiposEntradas(self) -> dict[str, str]:
        return {ASIGNACIONES_BRISC: "csv"}

    @model_validator(mode="after")
    def validarEntradasBRISC(self):
        alias = {r.entrada if r.entrada is not None else r.clave
                 for dependencia in self.dependencias for r in dependencia.artefactos}
        previstos = self.tiposEntradas().keys()
        if alias != previstos:
            raise ValueError(f"Entradas BRISC incorrectas. Faltan {sorted(previstos - alias)}. Sobran {sorted(alias - previstos)}.")
        return self


class ParametrosPreprocesarImagenes(ParametrosEntrenamientoBRISC):
    type: Literal["preprocesar_imagenes"] = "preprocesar_imagenes"
    backbone: BackboneVisual
    pesos: str | None = None
    resolucion: EnteroPositivo = 224
    num_workers: int = Field(default=0, ge=0, strict=True)
    generar_muestras_visuales: bool = Field(default=False, strict=True)
    numero_muestras_visuales: EnteroPositivo = 8

    @model_validator(mode="after")
    def validarPerfil(self):
        preprocesamiento.obtenerPerfilBackbone(self.backbone, self.pesos)
        preprocesamiento.validarResolucionBackbone(self.backbone, self.resolucion, self.resolucion)
        return self


class ParametrosBaselines(ParametrosEntrenamientoBRISC):
    type: Literal["baselines"] = "baselines"


class EntradaBackboneCongelado(OpcionesComparacion):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$", max_length=48)
    backbone: BackboneVisual
    pesos: str | None = None
    batch_size_embeddings: EnteroPositivo | None = None
    dataset_preprocesado: str = Field(min_length=1)
    configuracion_preprocesamiento: str = Field(min_length=1)
    imagenes_preprocesadas: str = Field(min_length=1)

    @model_validator(mode="after")
    def validarPesos(self):
        preprocesamiento.obtenerPerfilBackbone(self.backbone, self.pesos)
        return self


class ParametrosCompararModelosCongelados(ParametrosEntrenamientoBRISC):
    type: Literal["comparar_modelos_congelados"] = "comparar_modelos_congelados"
    backbones: list[EntradaBackboneCongelado] = Field(min_length=1)
    clasificadores: list[GridClasificador] = Field(min_length=1, default_factory=lambda: [ClasificadorLinear()])
    grid_entrenamiento: GridEntrenamiento = Field(default_factory=GridEntrenamiento)
    guardado_modelos: GuardadoModelos = Field(default_factory=GuardadoModelos)
    dispositivo_calculo: Literal["auto", "cpu", "cuda"] = "auto"
    num_workers: int = Field(default=0, ge=0, strict=True)
    batch_size_embeddings: EnteroPositivo = 16
    guardar_embeddings: bool = Field(default=False, strict=True)
    graficos: GraficosComparativos = Field(default_factory=GraficosComparativos)

    def tiposEntradas(self) -> dict[str, str]:
        if len({entrada.id for entrada in self.backbones}) != len(self.backbones):
            raise ValueError("Los identificadores de backbone deben ser únicos")
        tipos = super().tiposEntradas()
        for entrada in self.backbones:
            for clave, tipo in ENTRADAS_PREPROCESADAS_BRISC.items():
                alias = getattr(entrada, clave)
                if alias in tipos:
                    raise ValueError(f"Alias de preprocesamiento repetido: {alias}")
                tipos[alias] = tipo
        return tipos


class ParametrosEntrenarModeloFinal(ParametrosEntrenamientoBRISC):
    type: Literal["entrenar_modelo_final"] = "entrenar_modelo_final"
    dispositivo_calculo: Literal["auto", "cpu", "cuda"] = "auto"
    num_workers: int = Field(default=0, ge=0, strict=True)

    def tiposEntradas(self) -> dict[str, str]:
        return {GANADORA_BRISC: "json", **ENTRADAS_PREPROCESADAS_BRISC}


# Comparación de resoluciones de entrada
class ParametrosCompararResoluciones(ParametrosExperimentoBase):
    type: Literal["comparar_resoluciones"] = "comparar_resoluciones"

# Comparación de estrategias de data augmentation
class ParametrosCompararAumentaciones(ParametrosExperimentoBase):
    type: Literal["comparar_aumentaciones"] = "comparar_aumentaciones"

class ParametrosCompararEnsembles(ParametrosExperimentoBase):
    type: Literal["comparar_ensembles"] = "comparar_ensembles"
    predictores: list[PredictorCandidato] = Field(min_length=2)
    ensembles_explicitos: list[DefinicionEnsemble] = Field(default_factory=list)
    combinaciones_automaticas: CombinacionesAutomaticas | None = None
    evaluacion: EvaluacionEnsembles = Field(default_factory=EvaluacionEnsembles)
    graficos: GraficosComparativos = Field(default_factory=GraficosComparativos)

    @model_validator(mode="after")
    def validarComparacion(self):
        ids = {p.id for p in self.predictores}
        ids_explicitos = {e.id for e in self.ensembles_explicitos}
        if (
            len(ids) != len(self.predictores) or len(ids_explicitos) != len(self.ensembles_explicitos)
            or ids & ids_explicitos
        ):
            raise ValueError("Los identificadores de predictores y ensembles deben ser únicos")
        if "folds" in ids_explicitos:
            raise ValueError("El identificador de ensemble 'folds' colisiona con el artefacto resultados_folds")
        alias = {p.predicciones_oof for p in self.predictores}
        if len(alias) != len(self.predictores):
            raise ValueError("Cada predictor debe tener un alias OOF distinto")
        referencias = [
            (d.id_experimento, r) for d in self.dependencias for r in d.artefactos
        ]
        declarados = {r.clave if r.entrada is None else r.entrada for _, r in referencias}
        if alias != declarados:
            raise ValueError(
                f"Alias OOF incorrectos. Faltantes: {sorted(alias - declarados)}. "
                f"No previstos: {sorted(declarados - alias)}"
            )
        if len({(i, r.clave) for i, r in referencias}) != len(referencias):
            raise ValueError("Dos alias OOF hacen referencia a la misma salida")
        for ensemble in self.ensembles_explicitos:
            if desconocidos := set(ensemble.miembros) - ids:
                raise ValueError(f"{ensemble.id}: miembros desconocidos: {sorted(desconocidos)}")
        if self.combinaciones_automaticas:
            if max(self.combinaciones_automaticas.numero_predictores) > len(ids):
                raise ValueError("El tamaño automático supera el número de predictores")
        elif not self.ensembles_explicitos:
            raise ValueError("Debe declararse al menos un ensemble explícito o automático")
        return self


# ======================
# FINE-TUNING DE MODELOS
# ======================

# Fine-tuning parcial de capas
class ParametrosFineTuningParcial(ParametrosExperimentoBase):
    type: Literal["fine_tuning_parcial"] = "fine_tuning_parcial"
    

# Visual Prompt Tuning profundo (VPT-deep)
class ParametrosFineTuningVPT(ParametrosExperimentoBase):
    type: Literal["fine_tuning_vpt"] = "fine_tuning_vpt"

# Fine-tuning mediante LoRA
class ParametrosFineTuningLoRA(ParametrosExperimentoBase):
    type: Literal["fine_tuning_lora"] = "fine_tuning_lora"


# ========================
# EVALUACIÓN DE EMBEDDINGS
# ========================

# Visualización de embeddings mediante UMAP
class ParametrosUMAP(ParametrosExperimentoBase):
    type: Literal["umap"] = "umap"

# Métricas de calidad de embeddings (Silhouette, Davies–Bouldin, Calinski–Harabasz)
class ParametrosMetricasEmbeddings(ParametrosExperimentoBase):
    type: Literal["metricas_embeddings"] = "metricas_embeddings"

# Evaluación mediante k-NN y Neighborhood Purity
class ParametrosEvaluarKNN(ParametrosExperimentoBase):
    type: Literal["evaluar_knn"] = "evaluar_knn"

# Evaluación mediante K-Means (ARI, NMI, AMI)
class ParametrosEvaluarKMeans(ParametrosExperimentoBase):
    type: Literal["evaluar_kmeans"] = "evaluar_kmeans"


# ============================================
# EVALUACIÓN DEL RENDIMIENTO DE CLASIFICADORES
# ============================================

class ParametrosEvaluarClasificadores(
    ParametrosExperimentoBase, SeleccionMetricasClasificacion, OpcionesEvaluacionPacientes,
):
    type: Literal["evaluar_clasificadores"] = "evaluar_clasificadores"
    batch_size: int = Field(default=32, gt=0, strict=True)
    dispositivo_calculo: Literal["auto", "cpu", "cuda"] = "auto"
    num_workers: int = Field(default=0, ge=0, strict=True)

    @model_validator(mode="after")
    def validarDependenciasEvaluacion(self):
        self.tiposEntradas({
            referencia.clave if referencia.entrada is None else referencia.entrada
            for dependencia in self.dependencias for referencia in dependencia.artefactos
        })
        return self

    @staticmethod
    def tiposEntradas(alias: set[str]) -> dict[str, tuple[str, ...]]:
        obligatorios = {"modelo", "evaluacion_npz"}
        if faltantes := obligatorios - alias:
            raise ValueError(f"Faltan entradas obligatorias: {sorted(faltantes)}")
        tipos_modelo = ("json", "pt")
        tipos = {"modelo": tipos_modelo, "evaluacion_npz": ("npz",)}
        opcionales = {"evaluacion_preprocesamiento": ("json",), "calibrador": ("json",), "umbral": ("json",)}
        for baseline in sorted(alias):
            if re.fullmatch(r"baseline_[A-Za-z0-9][A-Za-z0-9_-]*", baseline):
                tipos[baseline] = tipos_modelo
                npz = f"evaluacion_{baseline}_npz"
                opcionales[npz] = ("npz",)
                if npz in alias:
                    opcionales[f"evaluacion_{baseline}_preprocesamiento"] = ("json",)
                opcionales[f"calibrador_{baseline}"] = ("json",)
                opcionales[f"umbral_{baseline}"] = ("json",)
        tipos.update({nombre: opcionales[nombre] for nombre in sorted(alias & opcionales.keys())})
        if desconocidos := alias - tipos.keys():
            raise ValueError(f"Entradas desconocidas o sin el baseline correspondiente: {sorted(desconocidos)}")
        return tipos

# Comparación estadística entre modelos mediante bootstrap agrupado por paciente
class ParametrosCompararModelosBootstrap(ParametrosExperimentoBase):
    type: Literal["comparar_modelos_bootstrap"] = "comparar_modelos_bootstrap"

# Evaluación y agregación de predicciones por paciente
class ParametrosEvaluarPacientes(ParametrosExperimentoBase):
    type: Literal["evaluar_pacientes"] = "evaluar_pacientes"

# Análisis de errores de clasificación (FP, FN, etc.)
class ParametrosAnalizarErrores(ParametrosExperimentoBase):
    type: Literal["analizar_errores"] = "analizar_errores"


# =============================
# CALIBRACIÓN DE CLASIFICADORES
# =============================

# Aplicación de métodos de calibración (Temperature, Platt, Isotonic, etc.)
class ParametrosCalibrarModelos(ParametrosExperimentoBase):
    type: Literal["calibrar_modelos"] = "calibrar_modelos"

# Comparación y selección de calibradores
class ParametrosSeleccionarCalibrador(ParametrosExperimentoBase):
    type: Literal["seleccionar_calibrador"] = "seleccionar_calibrador"


# =========================
# EVALUACIÓN DE CALIBRACIÓN
# =========================

# Evaluación del calibrado (ECE, Brier, NLL, etc.)
class ParametrosEvaluarCalibracion(ParametrosExperimentoBase):
    type: Literal["evaluar_calibracion"] = "evaluar_calibracion"

# Análisis de predicciones inseguras y errores con alta confianza
class ParametrosAnalizarPrediccionesInseguras(ParametrosExperimentoBase):
    type: Literal["analizar_predicciones_inseguras"] = "analizar_predicciones_inseguras"

# Evaluación de incertidumbre mediante ensembles
class ParametrosIncertidumbreEnsemble(ParametrosExperimentoBase):
    type: Literal["incertidumbre_ensemble"] = "incertidumbre_ensemble"


# =======================
# APLICACIÓN DE XAI LOCAL
# =======================

# Generación de explicaciones locales mediante métodos XAI
class ParametrosGenerarXAILocal(ParametrosExperimentoBase):
    type: Literal["generar_xai_local"] = "generar_xai_local"


# =======================
# EVALUACIÓN DE XAI LOCAL
# =======================

# Sanity checks: aleatorización de pesos y etiquetas
class ParametrosSanityChecksXAI(ParametrosExperimentoBase):
    type: Literal["sanity_checks_xai"] = "sanity_checks_xai"

# Evaluación de fidelidad mediante SaCo
class ParametrosSaCo(ParametrosExperimentoBase):
    type: Literal["saco"] = "saco"

# Evaluación de fidelidad mediante Deletion, Insertion y otras métricas
class ParametrosFidelidadXAI(ParametrosExperimentoBase):
    type: Literal["fidelidad_xai"] = "fidelidad_xai"

# Evaluación de estabilidad de explicaciones
class ParametrosEstabilidadXAI(ParametrosExperimentoBase):
    type: Literal["estabilidad_xai"] = "estabilidad_xai"

# Revisión clínica de explicaciones XAI
class ParametrosRevisionClinicaXAI(ParametrosExperimentoBase):
    type: Literal["revision_clinica_xai"] = "revision_clinica_xai"


# ======================
# ANÁLISIS DE XAI GLOBAL
# ======================

# Análisis global de patrones de explicaciones
class ParametrosPatronesXAIGlobal(ParametrosExperimentoBase):
    type: Literal["patrones_xai_global"] = "patrones_xai_global"

# Detección de shortcuts mediante modificaciones controladas de imágenes
class ParametrosShortcutsManual(ParametrosExperimentoBase):
    type: Literal["shortcuts_manual"] = "shortcuts_manual"

# Generación y evaluación de contrafactuales mediante GANterfactual/CycleGAN
class ParametrosGANterfactual(ParametrosExperimentoBase):
    type: Literal["ganterfactual"] = "ganterfactual"


# =========================================
# EVALUACIÓN FINAL: TESTS INTERNO Y EXTERNO
# =========================================

# Reentrenamiento del modelo final con el protocolo seleccionado
class ParametrosReentrenarModeloFinal(ParametrosExperimentoBase):
    type: Literal["reentrenar_modelo_final"] = "reentrenar_modelo_final"

# Estadísticas descriptivas del conjunto de test
class ParametrosEstadisticasTestDescriptivas(ParametrosExperimentoBase):
    type: Literal["estadisticas_test_descriptivas"] = "estadisticas_test_descriptivas"

# Evaluación sobre test interno
class ParametrosTestInterno(ParametrosExperimentoBase):
    type: Literal["test_interno"] = "test_interno"

# Evaluación sobre test externo independiente
class ParametrosTestExterno(ParametrosExperimentoBase):
    type: Literal["test_externo"] = "test_externo"

# Evaluación por subgrupos demográficos y de adquisición
class ParametrosEvaluacionSubgrupos(ParametrosExperimentoBase):
    type: Literal["evaluacion_subgrupos"] = "evaluacion_subgrupos"


# =================================
# REPRODUCIBILIDAD Y VERIFICACIONES
# =================================

# Comprobación del entorno y reproducibilidad
class ParametrosComprobarEntorno(ParametrosExperimentoBase):
    type: Literal["comprobar_entorno"] = "comprobar_entorno"

# Verificación de consistencia del modelo al guardar y cargar checkpoints
class ParametrosVerificarConsistenciaCheckpoint(ParametrosExperimentoBase):
    type: Literal["verificar_consistencia_checkpoint"] = "verificar_consistencia_checkpoint"


# ============================
# UNIÓN DE PARÁMETROS POR TIPO
# ============================


ParametrosExperimento: TypeAlias = Annotated[
    Union[
        ParametrosImportarArtefactos,
        # ============================
        # ANÁLISIS DE LA BASE DE DATOS
        # ============================
        ParametrosAuditoriaCalidad,
        ParametrosGenerarParticiones,
        ParametrosEstadisticasBD,
        ParametrosExtraerCaracteristicas,
        ParametrosCorrelaciones,

        # ===============================
        # ENTRENAMIENTO DE CLASIFICADORES
        # ===============================
        ParametrosPreprocesarImagenes,
        ParametrosBaselines,
        ParametrosCompararModelosCongelados,
        ParametrosEntrenarModeloFinal,
        ParametrosCompararResoluciones,
        ParametrosCompararAumentaciones,
        ParametrosCompararEnsembles,

        # ======================
        # FINE-TUNING DE MODELOS
        # ======================
        ParametrosFineTuningParcial,
        ParametrosFineTuningVPT,
        ParametrosFineTuningLoRA,

        # ========================
        # EVALUACIÓN DE EMBEDDINGS
        # ========================
        ParametrosUMAP,
        ParametrosMetricasEmbeddings,
        ParametrosEvaluarKNN,
        ParametrosEvaluarKMeans,

        # ============================================
        # EVALUACIÓN DEL RENDIMIENTO DE CLASIFICADORES
        # ============================================
        ParametrosEvaluarClasificadores,
        ParametrosCompararModelosBootstrap,
        ParametrosEvaluarPacientes,
        ParametrosAnalizarErrores,

        # =============================
        # CALIBRACIÓN DE CLASIFICADORES
        # =============================
        ParametrosCalibrarModelos,
        ParametrosSeleccionarCalibrador,

        # =========================
        # EVALUACIÓN DE CALIBRACIÓN
        # =========================
        ParametrosEvaluarCalibracion,
        ParametrosAnalizarPrediccionesInseguras,
        ParametrosIncertidumbreEnsemble,

        # =======================
        # APLICACIÓN DE XAI LOCAL
        # =======================
        ParametrosGenerarXAILocal,

        # =======================
        # EVALUACIÓN DE XAI LOCAL
        # =======================
        ParametrosSanityChecksXAI,
        ParametrosSaCo,
        ParametrosFidelidadXAI,
        ParametrosEstabilidadXAI,
        ParametrosRevisionClinicaXAI,

        # ======================
        # ANÁLISIS DE XAI GLOBAL
        # ======================
        ParametrosPatronesXAIGlobal,
        ParametrosShortcutsManual,
        ParametrosGANterfactual,

        # =========================================
        # EVALUACIÓN FINAL: TESTS INTERNO Y EXTERNO
        # =========================================
        ParametrosReentrenarModeloFinal,
        ParametrosEstadisticasTestDescriptivas,
        ParametrosTestInterno,
        ParametrosTestExterno,
        ParametrosEvaluacionSubgrupos,

        # =================================
        # REPRODUCIBILIDAD Y VERIFICACIONES
        # =================================
        ParametrosComprobarEntorno,
        ParametrosVerificarConsistenciaCheckpoint,
    ],
    Field(discriminator="type")
]





# Modelos pendientes de integración con el pipeline.
