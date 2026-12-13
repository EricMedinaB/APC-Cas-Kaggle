"""
Created on 09/12/2026
@author: Eric Medina

Perfiles de entrada y transformaciones geométricas de imágenes.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Literal

from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field, model_validator


EstrategiaGeometrica = Literal["resize_directo", "resize_padding", "evaluacion_nativa"]
Dimensiones = tuple[int, int]
Rectangulo = tuple[int, int, int, int]
ColorRGB = tuple[int, int, int]
TRANSFORMACIONES_INICIALES = ("correccion_orientacion", "conversion_rgb")
TRANSFORMACIONES_NATIVAS = (*TRANSFORMACIONES_INICIALES, "redimensionado", "recorte_central")
MEDIA_IMAGENET = (0.485, 0.456, 0.406)
DESVIACION_IMAGENET = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class PerfilBackbone:
    pesos: str
    dimension: int
    lado_corto: int | None
    interpolacion: Literal["bilinear", "bicubica"] = "bilinear"
    resolucion_nativa: int = 224
    media: tuple[float, float, float] = MEDIA_IMAGENET
    desviacion: tuple[float, float, float] = DESVIACION_IMAGENET


PERFILES_BACKBONE = MappingProxyType({
    "resnet50": PerfilBackbone("IMAGENET1K_V2", 2048, 232),
    "vit_b_16": PerfilBackbone("IMAGENET1K_V1", 768, 256),
    "convnext_base": PerfilBackbone("IMAGENET1K_V1", 1024, 232),
    "dinov2_vitb14": PerfilBackbone("dinov2_vitb14", 768, 256, "bicubica"),
})
PERFILES_HISTORICOS = MappingProxyType({
    "resnet50": PerfilBackbone("IMAGENET1K_V1", 2048, 256),
    "dinov2_vitb14": PerfilBackbone("dinov2_vitb14_lvd142m", 768, None, "bicubica"),
})


def obtenerPerfilBackbone(nombre: str, pesos: str | None = None) -> PerfilBackbone:
    """Resuelve por arquitectura e identificador de pesos explícito."""
    predeterminado = PERFILES_BACKBONE[nombre]
    if pesos is None or pesos == predeterminado.pesos:
        return predeterminado
    historico = PERFILES_HISTORICOS.get(nombre)
    if historico is not None and pesos == historico.pesos:
        return historico
    raise ValueError(f"El contrato debe corresponder a {nombre} con pesos reconocidos ({predeterminado.pesos}): {pesos}")


def validarResolucionBackbone(nombre: str, ancho: int, alto: int) -> None:
    if min(ancho, alto) < 1:
        raise ValueError("La resolución debe ser positiva")
    if nombre == "vit_b_16" and (ancho, alto) != (224, 224):
        raise ValueError("ViT-B/16 de TorchVision requiere una resolución de 224 × 224")
    if nombre == "convnext_base" and min(ancho, alto) < 32:
        raise ValueError("ConvNeXt-Base requiere al menos 32 píxeles por eje (stride 4 y tres reducciones por 2)")
    if nombre == "dinov2_vitb14" and (ancho % 14 or alto % 14):
        raise ValueError("La resolución de DINOv2 debe ser múltiplo de 14 en ambos ejes")


Proporcion = Annotated[float, Field(ge=0, lt=1, allow_inf_nan=False)]
Aspecto = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class MargenesRecorte(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    izquierda: Proporcion
    derecha: Proporcion
    arriba: Proporcion
    abajo: Proporcion

    @model_validator(mode="after")
    def validarSumas(self):
        if self.izquierda + self.derecha >= 1 or self.arriba + self.abajo >= 1:
            raise ValueError("La suma de los márgenes de cada eje debe ser inferior a uno")
        return self


class PerfilRecorteMarco(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    margenes: MargenesRecorte | None = None
    aspecto_minimo: Aspecto | None = None
    aspecto_maximo: Aspecto | None = None

    @model_validator(mode="after")
    def validarAspecto(self):
        if self.aspecto_minimo is not None and self.aspecto_maximo is not None and self.aspecto_minimo > self.aspecto_maximo:
            raise ValueError("La relación de aspecto mínima debe ser menor o igual que la máxima")
        return self


# Registrar Medicam1000 aquí cuando sus márgenes estén validados con imágenes reales.
# PerfilRecorteMarco() identifica un dispositivo conocido sin marco.
PERFILES_RECORTE_MARCO = MappingProxyType({})


class ConfiguracionRecorteMarco(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    solicitado: bool = Field(strict=True)
    perfil_explicito: str | None = None
    perfiles: dict[str, PerfilRecorteMarco] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validarPerfiles(self):
        if not self.solicitado and (self.perfil_explicito is not None or self.perfiles):
            raise ValueError("Los perfiles requieren recortar_marco=true")
        if self.perfil_explicito is not None and set(self.perfiles) != {self.perfil_explicito}:
            raise ValueError("El contrato debe registrar los valores del perfil explícito de recorte")
        return self


class GeometriaImagen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    estrategia: EstrategiaGeometrica | None = Field(default=None, exclude_if=lambda v: v is None)
    lado_corto: int | None = Field(default=None, gt=0, strict=True, exclude_if=lambda v: v is None)
    interpolacion: Literal["bilinear", "bicubica"]
    antialias: Literal[True]
    conservar_aspecto: bool | None = Field(default=None, strict=True, exclude_if=lambda v: v is None)
    center_crop: Dimensiones | None = Field(default=None, exclude_if=lambda v: v is None)
    antialias_efectivo: Literal["pillow_siempre_activo"] | None = Field(default=None, exclude_if=lambda v: v is None)
    color_padding: tuple[Annotated[int, Field(ge=0, le=255, strict=True)], ...] | None = Field(
        default=None, min_length=3, max_length=3, exclude_if=lambda v: v is None,
    )

    @model_validator(mode="after")
    def validarEstrategia(self):
        if self.estrategia in (None, "evaluacion_nativa"):
            if self.lado_corto is None or self.color_padding is not None or self.conservar_aspecto is False:
                raise ValueError("La evaluación nativa requiere lado corto y conservación del aspecto")
            if self.estrategia is not None and (self.center_crop is None or self.conservar_aspecto is not True):
                raise ValueError("La evaluación nativa requiere CenterCrop y conservación del aspecto")
        elif (
            self.lado_corto is not None or self.center_crop is not None
            or self.conservar_aspecto is not (self.estrategia == "resize_padding")
            or (self.color_padding is not None) != (self.estrategia == "resize_padding")
        ):
            raise ValueError(f"Geometría incompatible con {self.estrategia}")
        return self


def obtenerGeometria(
    nombre: str, perfil: PerfilBackbone, estrategia: EstrategiaGeometrica, resolucion: int | None,
) -> GeometriaImagen:
    lado = perfil.resolucion_nativa if resolucion is None else resolucion
    validarResolucionBackbone(nombre, lado, lado)
    campos = dict(estrategia=estrategia, interpolacion=perfil.interpolacion, antialias=True, antialias_efectivo="pillow_siempre_activo")
    if estrategia == "evaluacion_nativa":
        if lado != perfil.resolucion_nativa or perfil.lado_corto is None:
            raise ValueError(f"evaluacion_nativa de {nombre} requiere su resolución nativa de {perfil.resolucion_nativa} × {perfil.resolucion_nativa}")
        return GeometriaImagen(**campos, lado_corto=perfil.lado_corto, center_crop=(lado, lado), conservar_aspecto=True)
    if estrategia == "resize_padding":
        return GeometriaImagen(**campos, conservar_aspecto=True, color_padding=tuple(round(v * 255) for v in perfil.media))
    return GeometriaImagen(**campos, conservar_aspecto=False)


def transformacionesGeometricas(estrategia: EstrategiaGeometrica, recortar_marco: bool) -> tuple[str, ...]:
    etapas = (*TRANSFORMACIONES_INICIALES, "recorte_marco") if recortar_marco else TRANSFORMACIONES_INICIALES
    if estrategia == "evaluacion_nativa":
        return (*etapas, "redimensionado", "recorte_central")
    if estrategia == "resize_padding":
        return (*etapas, "redimensionado", "padding")
    return (*etapas, "redimensionado")


class GeometriaAplicada(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    dimensiones_originales: Dimensiones
    orientacion_exif: int | None
    recorte_marco_solicitado: bool
    recorte_marco_aplicado: bool
    perfil_recorte: str | None
    motivo_sin_recorte: str | None
    region_recortada: Rectangulo | None
    dimensiones_redimensionadas: Dimensiones
    recorte_central: Rectangulo | None
    padding: Rectangulo
    dimensiones_finales: Dimensiones


def regionRecorte(dimensiones: Dimensiones, perfil: PerfilRecorteMarco) -> tuple[Rectangulo | None, str | None]:
    margenes = perfil.margenes
    if margenes is None:
        return None, "dispositivo_sin_marco"
    ancho, alto = dimensiones
    aspecto = ancho / alto
    if ((perfil.aspecto_minimo is not None and aspecto < perfil.aspecto_minimo)
            or (perfil.aspecto_maximo is not None and aspecto > perfil.aspecto_maximo)):
        return None, "aspecto_fuera_de_perfil"
    x0, y0 = round(ancho * margenes.izquierda), round(alto * margenes.arriba)
    x1, y1 = ancho - round(ancho * margenes.derecha), alto - round(alto * margenes.abajo)
    if not (0 <= x0 < x1 <= ancho and 0 <= y0 < y1 <= alto):
        return None, "rectangulo_vacio"
    return (x0, y0, x1, y1), None


def aplicarGeometria(
    imagen: Image.Image, geometria: GeometriaImagen, salida: Dimensiones, *,
    recorte_solicitado: bool, perfil: str | None, motivo: str | None, orientacion_exif: int | None,
) -> tuple[Image.Image, GeometriaAplicada]:
    """Opera sobre RGB orientado. Las coordenadas registradas son las usadas por Pillow."""
    region = None
    if perfil is not None:
        region, motivo = regionRecorte(imagen.size, PERFILES_RECORTE_MARCO[perfil])
    entrada = imagen.crop(region) if region else imagen
    ancho, alto = entrada.size
    ancho_final, alto_final = salida
    central = None
    padding = (0, 0, 0, 0)
    metodo = Image.Resampling.BICUBIC if geometria.interpolacion == "bicubica" else Image.Resampling.BILINEAR

    if geometria.estrategia == "evaluacion_nativa":
        # Equivalente a Resize(lado_corto) y CenterCrop de TorchVision para PIL.
        lado = geometria.lado_corto
        redimensionadas = (lado, lado * alto // ancho) if ancho <= alto else (lado * ancho // alto, lado)
        x, y = round((redimensionadas[0] - ancho_final) / 2), round((redimensionadas[1] - alto_final) / 2)
        central = (x, y, x + ancho_final, y + alto_final)
        final = entrada.resize(redimensionadas, metodo).crop(central)
    elif geometria.estrategia == "resize_padding":
        escala = min(ancho_final / ancho, alto_final / alto)
        nuevo_ancho, nuevo_alto = max(1, round(ancho * escala)), max(1, round(alto * escala))
        redimensionadas = nuevo_ancho, nuevo_alto
        horizontal, vertical = ancho_final - nuevo_ancho, alto_final - nuevo_alto
        izquierda, arriba = horizontal // 2, vertical // 2
        padding = izquierda, arriba, horizontal - izquierda, vertical - arriba
        final = ImageOps.expand(entrada.resize(redimensionadas, metodo), padding, fill=geometria.color_padding)
    else:
        redimensionadas = salida
        final = entrada.resize(salida, metodo)

    registro = GeometriaAplicada(
        dimensiones_originales=imagen.size, orientacion_exif=orientacion_exif,
        recorte_marco_solicitado=recorte_solicitado, recorte_marco_aplicado=region is not None,
        perfil_recorte=perfil, motivo_sin_recorte=motivo, region_recortada=region,
        dimensiones_redimensionadas=redimensionadas, recorte_central=central, padding=padding,
        dimensiones_finales=final.size,
    )
    return final, registro
