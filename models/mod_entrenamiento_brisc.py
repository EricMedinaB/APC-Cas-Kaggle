"""Contratos versionados de los artefactos de entrenamiento de BRISC."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from models.mod_clasificadores import ConfiguracionClasificador, EnteroPositivo
from models.mod_comparacion_congelados import HiperparametrosCabeza
from models.mod_experimentos import BackboneVisual
from src.utils.utils_brisc import DIAGNOSTICOS
from src.utils.utils_entrenamiento import NormalizacionTensor, ResolucionImagen
from src.utils.utils_preprocesamiento import obtenerPerfilBackbone, validarResolucionBackbone

Huella = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
POLITICA_PADDING = "media_individual_redondeo_par_centrado"


class ContratoBRISC(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ProcedenciaTrainBRISC(ContratoBRISC):
    sha256_manifest: Huella
    sha256_dataset: Huella
    sha256_asignaciones: Huella


class PreprocesamientoBRISC(ContratoBRISC):
    version_contrato: Literal[4] = 4
    backbone: BackboneVisual
    pesos: str
    resolucion_salida: ResolucionImagen
    interpolacion: Literal["bilinear", "bicubica"]
    geometria: Literal["resize_proporcional_padding"] = "resize_proporcional_padding"
    correccion_exif: Literal[True] = True
    modo_color: Literal["RGB"] = "RGB"
    formato_imagen: Literal["png"] = "png"
    padding: Literal[POLITICA_PADDING] = POLITICA_PADDING
    normalizacion_tensor: NormalizacionTensor
    procedencia: ProcedenciaTrainBRISC
    sha256_indice: Huella
    sha256_imagenes: Huella

    @model_validator(mode="after")
    def validarPerfil(self):
        perfil = obtenerPerfilBackbone(self.backbone, self.pesos)
        resolucion = self.resolucion_salida
        validarResolucionBackbone(self.backbone, resolucion.ancho, resolucion.alto)
        normalizacion = self.normalizacion_tensor
        if (self.interpolacion != perfil.interpolacion or not normalizacion.aplicada
                or normalizacion.escalado != "uint8_a_0_1"
                or normalizacion.media != perfil.media or normalizacion.desviacion != perfil.desviacion):
            raise ValueError("La interpolación o normalización no corresponde a los pesos del backbone")
        return self


class ReferenciaPesosBRISC(ContratoBRISC):
    identificador: str
    repositorio: str
    revision: str
    url: str
    sha256: Huella


class ConfiguracionGanadoraBRISC(ContratoBRISC):
    """Configuración reproducible de una candidata completa y su perfil exacto."""

    version_contrato: Literal[1] = 1
    id_configuracion: str = Field(pattern=r"^c[0-9]{3,}$")
    entrada_backbone: str
    preprocesamiento: PreprocesamientoBRISC
    sha256_preprocesamiento: Huella
    pesos: ReferenciaPesosBRISC
    clasificador: ConfiguracionClasificador
    hiperparametros: HiperparametrosCabeza
    batch_size_embeddings: EnteroPositivo
    optimizador: Literal["AdamW"] = "AdamW"
    perdida: Literal["CrossEntropyLoss"] = "CrossEntropyLoss"
    vocabulario: tuple[str, ...] = DIAGNOSTICOS
    metrica: Literal["balanced_misclassification_cost"] = "balanced_misclassification_cost"
    matriz_costes: list[list[float]]
    bmc_media: float = Field(ge=0, le=4, allow_inf_nan=False)
    bmc_desviacion: float = Field(ge=0, allow_inf_nan=False)
    f1_macro_media: float = Field(ge=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def validarConfiguracion(self):
        from src.utils.metricas_brisc import matrizCostes

        if self.vocabulario != DIAGNOSTICOS or self.matriz_costes != matrizCostes().tolist():
            raise ValueError("La selección debe usar el vocabulario canónico y la matriz BMC principal")
        if self.pesos.identificador != self.preprocesamiento.pesos:
            raise ValueError("Los pesos seleccionados no corresponden al preprocesamiento")
        return self
