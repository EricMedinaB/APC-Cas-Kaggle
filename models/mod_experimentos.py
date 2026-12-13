"""
Created on 10/11/2026
@author: Eric Medina
"""

from __future__ import annotations

from itertools import combinations, product
from math import fsum, isclose
from pathlib import Path
import re
from typing import Annotated, Literal, TypeAlias, Union, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    TypeAdapter,
    field_validator,
    model_serializer,
    model_validator,
    ValidationInfo,
)

from models.mod_artefactos import ReferenciaArtefacto
from models.mod_clasificadores import ClasificadorLinear, EnteroPositivo
from models.mod_comparacion_congelados import (
    EvaluacionCongelados, FoldCongelado, GraficosCongelados, GridClasificador, GridEntrenamiento,
    GuardadoModelos, OpcionesAdam, OpcionesComparacion, OptimizadorCongelado,
)
from models.mod_comparacion_ensembles import (
    CombinacionesAutomaticas, DefinicionEnsemble, EvaluacionEnsembles, PredictorCandidato,
)
from models.mod_metricas_clasificacion import GraficosComparativos, METRICAS_CLASIFICACION, SeleccionMetricasClasificacion
from src.utils import utils_preprocesamiento as preprocesamiento
from models.modelos import CampoDiagnostico, Diagnostico1, Diagnostico2, MapeoClases, Seed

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

# Auditoría de calidad de datos, imágenes y etiquetas
class ParametrosAuditoriaCalidad(ParametrosExperimentoBase):
    """Audita el dataset canónico: Diagnostico1/Diagnostico2/id_paciente/imagen."""

    type: Literal["auditoria_calidad"] = "auditoria_calidad"
    diagnosticos_1_permitidos: list[str] = Field(
        default_factory=lambda: list(get_args(Diagnostico1)), min_length=1
    )
    diagnosticos_2_permitidos: Annotated[list[str], Field(min_length=1)] | None = None
    extensiones_permitidas: list[str] = Field(
        default_factory=lambda: [".jpg", ".jpeg", ".png", ".tif", ".tiff"],
        min_length=1,
    )
    comprobar_duplicados_exactos: bool = True
    comprobar_calidad_visual: bool = False

    @field_validator("diagnosticos_1_permitidos", "diagnosticos_2_permitidos")
    @classmethod
    def validarDiagnosticosPermitidos(cls, valores: list[str] | None) -> list[str] | None:
        if valores is None:
            return None
        if any(not v.strip() or v != v.strip() or v in (".", "..") or "/" in v or "\\" in v for v in valores):
            raise ValueError("Los diagnósticos deben ser nombres de carpeta válidos y no vacíos")
        if len(set(valores)) != len(valores):
            raise ValueError("No se permiten diagnósticos duplicados")
        return valores

    @field_validator("extensiones_permitidas")
    @classmethod
    def validarExtensionesPermitidas(cls, valores: list[str]) -> list[str]:
        normalizadas = [valor.lower() for valor in valores]
        if any(not re.fullmatch(r"\.[a-z0-9]+", valor) for valor in normalizadas):
            raise ValueError("Cada extensión debe comenzar con punto y contener letras o números")
        if len(set(normalizadas)) != len(normalizadas):
            raise ValueError("No se permiten extensiones duplicadas")
        return normalizadas

# Generación de particiones y archivos NPZ/CSV
SALIDAS_RESERVADAS_PARTICIONES = frozenset({
    "resumen_particiones", "imagenes_excluidas", "asignaciones_particiones", "dataset_completo",
})

# La auditoría publica estos códigos en el CSV, sin un catálogo propio exportado.
CODIGOS_AUDITORIA_CALIDAD = frozenset({
    "directorio_inaccesible", "enlace_simbolico", "diagnostico_1_desconocido",
    "diagnostico_2_desconocido", "id_paciente_invalido", "carpeta_inesperada",
    "carpeta_paciente_vacia", "archivo_fuera_estructura", "extension_no_permitida",
    "id_paciente_duplicado", "dataset_sin_imagenes", "archivo_vacio", "imagen_corrupta",
    "formato_extension_inconsistente", "archivo_inaccesible", "resolucion_baja",
    "exposicion_sospechosa", "posible_desenfoque", "id_imagen_duplicado",
    "duplicado_entre_pacientes", "duplicado_mismo_paciente", "duplicado_diagnosticos_diferentes",
})

ENTRADAS_GENERAR_PARTICIONES = {
    "dataset_npz": "npz", "csv_pacientes": "csv", "csv_imagenes": "csv",
    "inventario_auditado": "csv", "incidencias_calidad": "csv",
}
ENTRADAS_AUDITORIA_PARTICIONES = frozenset({"inventario_auditado", "incidencias_calidad"})


class DefinicionParticion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    nombre: str = Field(max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    proporcion: float = Field(gt=0, lt=1)

    @field_validator("nombre")
    @classmethod
    def validarNombre(cls, nombre: str) -> str:
        if nombre.casefold() in SALIDAS_RESERVADAS_PARTICIONES or re.fullmatch(
            r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", nombre, re.IGNORECASE
        ):
            raise ValueError(f"Nombre de partición reservado: {nombre}")
        return nombre


EtiquetasOriginales = Annotated[list[Diagnostico2], Field(min_length=1)]
AgrupacionesClases = dict[CampoDiagnostico, Annotated[dict[Diagnostico2, EtiquetasOriginales], Field(min_length=1)]]


def crearMapeoClases(agrupaciones: AgrupacionesClases) -> MapeoClases:
    mapeo: MapeoClases = {}
    for campo, grupos in agrupaciones.items():
        clases: dict[str, str] = {}
        for clase, originales in grupos.items():
            for original in originales:
                anterior = clases.get(original)
                if anterior is not None and anterior != clase:
                    raise ValueError(f"{campo}: la etiqueta {original!r} pertenece a {anterior!r} y {clase!r}")
                clases[original] = clase
        mapeo[campo] = clases
    return mapeo


class ParametrosGenerarParticiones(ParametrosExperimentoBase):
    type: Literal["generar_particiones"] = "generar_particiones"
    origen: Literal["carpeta", "npz"] = "carpeta"
    ruta_origen: Path | None = None
    estructura_directorios: Literal["canonica", "por_centro"] = "canonica"
    nivel_directorio_incompleto: Literal["subtipo", "paciente"] | None = None
    directorios_excluidos: list[str] = Field(default_factory=list)
    ruta_csv_pacientes: Path | None = None
    ruta_csv_imagenes: Path | None = None
    permitir_subconjunto_auditado: bool = False
    filtros: dict[CampoDiagnostico, EtiquetasOriginales] = Field(default_factory=dict)
    agrupaciones_clases: AgrupacionesClases = Field(default_factory=dict)
    particiones: list[DefinicionParticion] = Field(
        default_factory=lambda: [
            DefinicionParticion(nombre="train", proporcion=0.6),
            DefinicionParticion(nombre="validacion", proporcion=0.2),
            DefinicionParticion(nombre="test", proporcion=0.2),
        ],
    )
    separar_por_paciente: bool = True
    unidad_proporcion: Literal["pacientes", "imagenes"] = "pacientes"
    estratificar_por: Literal["diagnostico1", "diagnostico2", "ninguno"] = "diagnostico1"
    generar_dataset_completo: bool = False
    politica_incidencias: Literal[
        "excluir_no_aptas", "solo_advertir", "excluir_con_revision"
    ] = "excluir_no_aptas"
    excluir_codigos_adicionales: list[str] = Field(default_factory=list)

    @field_validator("ruta_origen", "ruta_csv_pacientes", "ruta_csv_imagenes", mode="before")
    @classmethod
    def resolverRutaParticiones(cls, valor: str | Path | None, info: ValidationInfo):
        if not isinstance(valor, (str, Path)):
            return valor
        if isinstance(valor, str) and not valor.strip():
            raise ValueError("Una ruta de entrada no puede estar vacía")
        contexto = info.context if isinstance(info.context, dict) else {}
        base = Path(contexto.get("directorio_configuracion", Path.cwd()))
        return (base / Path(valor).expanduser()).resolve()

    @field_validator("particiones")
    @classmethod
    def validarParticiones(cls, particiones: list[DefinicionParticion]) -> list[DefinicionParticion]:
        if not particiones:
            return particiones
        if len(particiones) < 2:
            raise ValueError("El reparto requiere al menos dos particiones")
        nombres = {particion.nombre.casefold() for particion in particiones}
        if len(nombres) != len(particiones):
            raise ValueError("Los nombres de partición deben ser únicos")
        if not isclose(fsum(p.proporcion for p in particiones), 1, rel_tol=0, abs_tol=1e-9):
            raise ValueError("Las proporciones de las particiones deben sumar uno")
        return particiones

    @field_validator("directorios_excluidos")
    @classmethod
    def validarDirectoriosExcluidos(cls, directorios: list[str]) -> list[str]:
        for nombre in directorios:
            if not nombre.strip() or nombre != nombre.strip() or re.search(r"[/\\:\x00]", nombre) or nombre in (".", ".."):
                raise ValueError("Los directorios excluidos deben indicarse por nombre simple")
        return directorios

    @field_validator("excluir_codigos_adicionales")
    @classmethod
    def validarCodigosExclusion(cls, codigos: list[str]) -> list[str]:
        desconocidos = set(codigos) - CODIGOS_AUDITORIA_CALIDAD
        if desconocidos:
            raise ValueError(f"Códigos de auditoría desconocidos: {sorted(desconocidos)}")
        return codigos

    @model_validator(mode="after")
    def validarEntradasParticiones(self):
        if self.particiones:
            if not self.separar_por_paciente and self.unidad_proporcion != "imagenes":
                raise ValueError("El reparto por imagen requiere unidad_proporcion='imagenes'")
        elif not self.generar_dataset_completo:
            raise ValueError("Sin particiones se requiere generar_dataset_completo=True")
        clases = self.mapeoClases()
        originales_d1 = set(self.filtros.get("diagnostico1", ())) | clases.get("diagnostico1", {}).keys()
        if desconocidas := originales_d1 - set(get_args(Diagnostico1)):
            raise ValueError(f"Etiquetas originales no reconocidas de diagnostico1: {sorted(desconocidas)}")
        productores = {
            (referencia.entrada if referencia.entrada is not None else referencia.clave): dependencia.id_experimento
            for dependencia in self.dependencias for referencia in dependencia.artefactos
        }
        validarEntradasGenerarParticiones(self, set(productores))
        if len({productores[alias] for alias in ENTRADAS_AUDITORIA_PARTICIONES & productores.keys()}) > 1:
            raise ValueError("Los dos artefactos de auditoría deben proceder del mismo productor")
        return self

    def mapeoClases(self) -> MapeoClases:
        return crearMapeoClases(self.agrupaciones_clases)


def validarEntradasGenerarParticiones(parametros: ParametrosGenerarParticiones, alias: set[str]) -> None:
    """Comprueba la configuración y también los contextos creados directamente."""
    if desconocidos := alias - ENTRADAS_GENERAR_PARTICIONES.keys():
        raise ValueError(f"Entradas desconocidas para generar_particiones: {sorted(desconocidos)}")
    if alias & ENTRADAS_AUDITORIA_PARTICIONES and not ENTRADAS_AUDITORIA_PARTICIONES <= alias:
        raise ValueError("La auditoría requiere inventario_auditado e incidencias_calidad juntos")
    if ENTRADAS_AUDITORIA_PARTICIONES <= alias and parametros.estructura_directorios == "por_centro":
        raise ValueError(
            "La auditoría actual es incompatible con estructura_directorios='por_centro': "
            "solo interpreta la estructura canónica y no puede garantizar sus incidencias por centro. "
            "Normaliza el dataset antes de auditarlo."
        )
    if parametros.origen != "npz" and "dataset_npz" in alias:
        raise ValueError("La entrada dataset_npz requiere origen='npz'")
    for campo, ruta in (
        ("dataset_npz", parametros.ruta_origen),
        ("csv_pacientes", parametros.ruta_csv_pacientes),
        ("csv_imagenes", parametros.ruta_csv_imagenes),
    ):
        if campo in alias and ruta is not None:
            raise ValueError(f"Indica una ruta o un artefacto para {campo}")

# Estadísticas descriptivas de pacientes e imágenes
class ParametrosEstadisticasBD(ParametrosExperimentoBase):
    type: Literal["estadisticas_bd"] = "estadisticas_bd"
    nombre_conjunto: str
    calcular_estadisticas_generales: bool = Field(default=True, strict=True)
    calcular_distribuciones_diagnosticos: bool = Field(default=True, strict=True)
    calcular_estadisticas_demograficas: bool = Field(default=True, strict=True)
    calcular_estadisticas_centros_dispositivos: bool = Field(default=True, strict=True)
    calcular_estadisticas_temporales: bool = Field(default=True, strict=True)
    calcular_completitud_metadatos: bool = Field(default=True, strict=True)
    intervalos_edad: list[int] = Field(
        default_factory=lambda: [0, 18, 30, 40, 50, 60, 70, 80, 120], min_length=2
    )
    granularidad_temporal: Literal["anyo", "mes"] = "anyo"
    generar_graficos: bool = Field(default=True, strict=True)
    formato_graficos: Literal["png", "svg"] = "png"

    @field_validator("nombre_conjunto")
    @classmethod
    def validarNombreConjunto(cls, nombre: str) -> str:
        nombre = nombre.strip()
        if not nombre:
            raise ValueError("El nombre del conjunto no puede estar vacío")
        return nombre

    @field_validator("intervalos_edad")
    @classmethod
    def validarIntervalosEdad(cls, limites: list[int]) -> list[int]:
        if any(inferior >= superior for inferior, superior in zip(limites, limites[1:])):
            raise ValueError("Los límites de edad deben ser estrictamente crecientes")
        return limites

ATRIBUTOS_CORRELACIONES = ("edad", "sexo", "centro", "dispositivo", "fototipo", "pelo_afro")
DIAGNOSTICOS_CORRELACIONES = ("diagnostico1", "diagnostico2")


CampoFiltroCorrelaciones = Literal["sexo", "diagnostico1", "diagnostico2", "centro", "dispositivo", "fototipo", "pelo_afro"]
CategoriasFiltro = Annotated[list[StrictStr | StrictInt | StrictFloat | StrictBool], Field(min_length=1)]


# Análisis de correlaciones y asociaciones entre características y diagnósticos
class ParametrosCorrelaciones(ParametrosExperimentoBase):
    type: Literal["correlaciones"] = "correlaciones"
    nombre_conjunto: str
    calcular_edad: bool = Field(default=True, strict=True)
    calcular_sexo: bool = Field(default=True, strict=True)
    calcular_centro: bool = Field(default=True, strict=True)
    calcular_dispositivo: bool = Field(default=True, strict=True)
    calcular_fototipo: bool = Field(default=True, strict=True)
    calcular_pelo_afro: bool = Field(default=True, strict=True)
    calcular_diagnostico1: bool = Field(default=True, strict=True)
    calcular_diagnostico2: bool = Field(default=True, strict=True)
    calcular_entre_atributos: bool = Field(default=False, strict=True)
    pares_atributos: list[tuple[str, str]] | None = None
    unidad_analisis: Literal["paciente", "imagen"] = "paciente"
    generar_graficos: bool = Field(default=True, strict=True)
    formato_graficos: Literal["png", "svg"] = "png"
    ajustar_valores_p: bool = Field(default=True, strict=True)
    filtros: dict[CampoFiltroCorrelaciones, CategoriasFiltro] = Field(default_factory=dict)
    agrupaciones_clases: AgrupacionesClases = Field(default_factory=dict)
    usar_clases_experimentales: bool = Field(default=False, strict=True)

    @field_validator("filtros")
    @classmethod
    def normalizarFiltros(cls, filtros: dict[CampoFiltroCorrelaciones, CategoriasFiltro]) -> dict:
        from src.utils.utils_dataset import EQUIVALENCIAS_DIAGNOSTICO1, MARCADORES_AUSENCIA, SEXOS, normalizarPeloAfro

        subtipo = TypeAdapter(Diagnostico2)
        normalizados = {}
        for campo, categorias in filtros.items():
            valores = []
            for valor in categorias:
                if campo == "fototipo":
                    coincidencia = re.fullmatch(r"([1-6])(?:\.0+)?", str(valor).strip())
                    normalizado = int(coincidencia[1]) if coincidencia else None
                elif campo == "pelo_afro":
                    normalizado = normalizarPeloAfro(str(valor))
                elif not isinstance(valor, str) or valor.strip().casefold() in MARCADORES_AUSENCIA:
                    normalizado = None
                elif campo == "sexo":
                    normalizado = valor if valor in SEXOS else None
                elif campo in DIAGNOSTICOS_CORRELACIONES:
                    normalizado = subtipo.validate_python(valor)
                    if campo == "diagnostico1":
                        normalizado = EQUIVALENCIAS_DIAGNOSTICO1.get(valor, valor)
                else:
                    normalizado = valor
                if normalizado is None or normalizado == "":
                    raise ValueError(f"Categoría inválida para el filtro {campo}: {valor!r}")
                valores.append(normalizado)
            normalizados[campo] = list(dict.fromkeys(valores))
        return normalizados

    def validarClasesYFiltros(self, clases: MapeoClases, *, comprobar_filtro_d1: bool = True) -> None:
        principales = set(get_args(Diagnostico1))
        mapeo_d1 = clases.get("diagnostico1", {})
        if desconocidas := mapeo_d1.keys() - principales:
            raise ValueError(f"Etiquetas originales no reconocidas de diagnostico1: {sorted(desconocidas)}")
        for campo, mapeo in clases.items():
            destinos = set(mapeo.values())
            if encadenadas := {c for c in destinos if mapeo.get(c, c) != c}:
                raise ValueError(f"{campo}: destinos de agrupación encadenados: {sorted(encadenadas)}")
            if campo == "diagnostico1" and (colisiones := (destinos & principales) - mapeo.keys()):
                raise ValueError(f"{campo}: colisión con etiquetas originales: {sorted(colisiones)}")
            if excluidas := set(self.filtros.get(campo, ())) & (mapeo.keys() - destinos):
                raise ValueError(f"{campo}: filtra por la clase experimental de {sorted(excluidas)}")
        permitidas = {mapeo_d1.get(c, c) for c in principales}
        if comprobar_filtro_d1:
            if invalidas := set(self.filtros.get("diagnostico1", ())) - permitidas:
                raise ValueError(f"Categorías inválidas para el filtro diagnostico1: {sorted(invalidas)}")

    @field_validator("nombre_conjunto")
    @classmethod
    def validarNombreConjunto(cls, nombre: str) -> str:
        if not nombre.strip():
            raise ValueError("El nombre del conjunto no puede estar vacío")
        return nombre.strip()

    def obtenerParesActivos(self) -> list[tuple[str, str]]:
        atributos = [campo for campo in ATRIBUTOS_CORRELACIONES if getattr(self, f"calcular_{campo}")]
        diagnosticos = [campo for campo in DIAGNOSTICOS_CORRELACIONES if getattr(self, f"calcular_{campo}")]
        pares = list(product(atributos, diagnosticos))
        if self.calcular_entre_atributos:
            seleccion = None if self.pares_atributos is None else set(map(frozenset, self.pares_atributos))
            pares.extend(
                (a, b) for a, b in combinations(atributos, 2)
                if seleccion is None or frozenset((a, b)) in seleccion
            )
        return pares

    @model_validator(mode="after")
    def validarAnalisisCorrelaciones(self):
        explicitas = crearMapeoClases(self.agrupaciones_clases)
        self.validarClasesYFiltros(
            explicitas, comprobar_filtro_d1=not self.usar_clases_experimentales or "diagnostico1" in explicitas,
        )
        entradas = [
            referencia.clave if referencia.entrada is None else referencia.entrada
            for dependencia in self.dependencias for referencia in dependencia.artefactos
        ]
        if self.dependencias and entradas != ["dataset_npz"]:
            raise ValueError("Correlaciones requiere una única entrada con el alias 'dataset_npz'")
        if self.pares_atributos is not None and not self.calcular_entre_atributos:
            raise ValueError("pares_atributos requiere calcular_entre_atributos=True")
        vistos: set[frozenset[str]] = set()
        for a, b in self.pares_atributos or []:
            if a not in ATRIBUTOS_CORRELACIONES or b not in ATRIBUTOS_CORRELACIONES:
                raise ValueError(f"La pareja {(a, b)} debe contener dos atributos conocidos")
            if a == b:
                raise ValueError(f"No se permite analizar '{a}' consigo mismo")
            if not getattr(self, f"calcular_{a}") or not getattr(self, f"calcular_{b}"):
                raise ValueError(f"La pareja {(a, b)} incluye un atributo desactivado")
            pareja = frozenset((a, b))
            if pareja in vistos:
                raise ValueError(f"Pareja de atributos repetida: {(a, b)}")
            vistos.add(pareja)
        if not self.obtenerParesActivos():
            raise ValueError("Debe seleccionarse al menos un análisis de correlaciones")
        return self

# Predicción de características del paciente a partir de imágenes
BackboneVisual = Literal["resnet50", "vit_b_16", "convnext_base", "dinov2_vitb14"]
CaracteristicaPredicha = Literal["edad", "sexo", "centro", "dispositivo", "fototipo", "pelo_afro"]
ENTRADAS_PREDICCION_CARACTERISTICAS = {
    "train_npz": "npz",
    "train_preprocesamiento": "json",
    "validacion_npz": "npz",
    "validacion_preprocesamiento": "json",
}


def validarEntradasPrediccionCaracteristicas(alias: set[str]) -> None:
    """Comprueba los alias declarados y los recibidos en el contexto."""
    if desconocidos := alias - ENTRADAS_PREDICCION_CARACTERISTICAS.keys():
        raise ValueError(f"Entradas desconocidas para prediccion_caracteristicas: {sorted(desconocidos)}")
    if faltantes := {"train_npz", "train_preprocesamiento"} - alias:
        raise ValueError(f"Faltan entradas de entrenamiento: {sorted(faltantes)}")
    if ("validacion_npz" in alias) != ("validacion_preprocesamiento" in alias):
        raise ValueError("La validación requiere validacion_npz y validacion_preprocesamiento juntos")


class ParametrosPrediccionCaracteristicas(ParametrosExperimentoBase):
    type: Literal["prediccion_caracteristicas"] = "prediccion_caracteristicas"
    caracteristica: CaracteristicaPredicha
    categorias_incluidas: list[StrictStr | StrictInt | StrictFloat | StrictBool] | None = Field(
        default=None, min_length=2,
    )
    backbone: BackboneVisual
    epocas: int = Field(default=30, gt=0, strict=True)
    batch_size: int = Field(default=64, gt=0, strict=True)
    learning_rate: float = Field(default=0.001, gt=0, allow_inf_nan=False, strict=True)
    weight_decay: float = Field(default=0.0001, ge=0, allow_inf_nan=False, strict=True)
    early_stopping: bool = Field(default=True, strict=True)
    paciencia: int = Field(default=5, gt=0, strict=True)
    ponderar_por_paciente: bool = Field(default=True, strict=True)
    dispositivo_calculo: Literal["auto", "cpu", "cuda"] = "auto"
    num_workers: int = Field(default=0, ge=0, strict=True)

    @field_validator("categorias_incluidas")
    @classmethod
    def validarCategoriasIncluidas(
        cls, categorias: list[str | int | float | bool] | None, info: ValidationInfo,
    ) -> list[str | int | float | bool] | None:
        from src.utils.utils_dataset import normalizarCategoriaCaracteristica

        campo = info.data.get("caracteristica")
        if categorias is None or campo is None:
            return categorias
        if campo == "edad":
            raise ValueError("categorias_incluidas no se aplica a la regresión de edad")
        normalizadas = []
        for valor in categorias:
            categoria = normalizarCategoriaCaracteristica(campo, valor)
            if categoria is None:
                raise ValueError(f"Categoría inválida para {campo}: {valor!r}")
            if categoria in normalizadas:
                raise ValueError(f"Categoría duplicada para {campo} tras normalizar: {categoria!r}")
            normalizadas.append(categoria)
        return normalizadas

    @model_validator(mode="after")
    def validarDependenciasPrediccion(self):
        validarEntradasPrediccionCaracteristicas({
            referencia.clave if referencia.entrada is None else referencia.entrada
            for dependencia in self.dependencias
            for referencia in dependencia.artefactos
        })
        return self


METRICAS_REGRESION = ("mae", "mse", "rmse", "medae", "r2", "sesgo", "pearson", "spearman")
ANALISIS_REGRESION = {
    "analisis_predicciones": "analizar_predicciones", "analisis_residuos": "analizar_residuos",
}
ENTRADAS_EVALUAR_CARACTERISTICAS = {
    "modelo": "pt", "evaluacion_npz": "npz", "evaluacion_preprocesamiento": "json", "resumen_entrenamiento": "json",
}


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


class ParametrosEvaluarPrediccionCaracteristicas(
    ParametrosExperimentoBase, SeleccionMetricasClasificacion, OpcionesEvaluacionPacientes,
):
    type: Literal["evaluar_prediccion_caracteristicas"] = "evaluar_prediccion_caracteristicas"
    tipo_tarea: Literal["clasificacion", "regresion"]
    calcular_baseline: bool = Field(default=False, strict=True)
    batch_size: int = Field(default=64, gt=0, strict=True)
    dispositivo_calculo: Literal["auto", "cpu", "cuda"] = "auto"
    num_workers: int = Field(default=0, ge=0, strict=True)
    calcular_mae: bool = Field(default=True, strict=True)
    calcular_mse: bool = Field(default=True, strict=True)
    calcular_rmse: bool = Field(default=True, strict=True)
    calcular_medae: bool = Field(default=True, strict=True)
    calcular_r2: bool = Field(default=True, strict=True)
    calcular_sesgo: bool = Field(default=True, strict=True)
    calcular_pearson: bool = Field(default=True, strict=True)
    calcular_spearman: bool = Field(default=True, strict=True)
    analizar_predicciones: bool = Field(default=True, strict=True)
    analizar_residuos: bool = Field(default=True, strict=True)

    @model_validator(mode="after")
    def validarConfiguracionEvaluacion(self):
        if solicitadas := self._opcionesIncompatibles() & self.model_fields_set:
            raise ValueError(f"Opciones incompatibles con {self.tipo_tarea}: {sorted(solicitadas)}")
        self.validarEntradas({
            referencia.entrada if referencia.entrada is not None else referencia.clave
            for dependencia in self.dependencias for referencia in dependencia.artefactos
        })
        return self

    def _opcionesIncompatibles(self) -> set[str]:
        if self.tipo_tarea == "regresion":
            return {f"calcular_{metrica}" for metrica in METRICAS_CLASIFICACION}
        return {f"calcular_{metrica}" for metrica in METRICAS_REGRESION} | set(ANALISIS_REGRESION.values())

    def validarEntradas(self, alias: set[str]) -> None:
        requeridas = {"modelo", "evaluacion_npz", "evaluacion_preprocesamiento"}
        if self.calcular_baseline:
            requeridas.add("resumen_entrenamiento")
        if faltantes := requeridas - alias:
            raise ValueError(f"Faltan entradas obligatorias: {sorted(faltantes)}")
        if desconocidas := alias - ENTRADAS_EVALUAR_CARACTERISTICAS.keys():
            raise ValueError(f"Entradas desconocidas: {sorted(desconocidas)}")

    def metricasHabilitadas(self) -> tuple[str, ...]:
        metricas = METRICAS_CLASIFICACION if self.tipo_tarea == "clasificacion" else METRICAS_REGRESION
        return tuple(metrica for metrica in metricas if getattr(self, f"calcular_{metrica}"))

    def analisisHabilitados(self) -> tuple[str, ...]:
        if self.tipo_tarea != "regresion":
            return ()
        return tuple(clave for clave, parametro in ANALISIS_REGRESION.items() if getattr(self, parametro))

    @model_serializer(mode="wrap")
    def serializarOpcionesAplicables(self, serializar):
        # El pipeline persiste el JSON validado para que pueda cargarse de nuevo.
        datos = serializar(self)
        for campo in self._opcionesIncompatibles():
            datos.pop(campo, None)
        return datos


# ===============================
# ENTRENAMIENTO DE CLASIFICADORES
# ===============================

ENTRADA_PREPROCESAR_IMAGENES = "dataset_npz"


def validarEntradasPreprocesarImagenes(alias: set[str]) -> None:
    if alias != {ENTRADA_PREPROCESAR_IMAGENES}:
        raise ValueError(f"preprocesar_imagenes requiere únicamente el alias dataset_npz, recibidos: {sorted(alias)}")


class ParametrosPreprocesarImagenes(ParametrosExperimentoBase):
    type: Literal["preprocesar_imagenes"] = "preprocesar_imagenes"
    backbone: BackboneVisual
    pesos: str | None = None
    estrategia_geometrica: preprocesamiento.EstrategiaGeometrica = "resize_directo"
    recortar_marco: bool = Field(default=False, strict=True)
    perfil_recorte_marco: str | None = None
    resolucion: int | None = Field(default=None, gt=0, strict=True)
    num_workers: int = Field(default=0, ge=0, strict=True)
    generar_muestras_visuales: bool = Field(default=False, strict=True)
    numero_muestras_visuales: int = Field(default=8, gt=0, strict=True)

    @model_validator(mode="after")
    def validarDependenciasPreprocesamiento(self):
        validarEntradasPreprocesarImagenes({
            referencia.clave if referencia.entrada is None else referencia.entrada
            for dependencia in self.dependencias for referencia in dependencia.artefactos
        })
        if self.perfil_recorte_marco is not None:
            if self.perfil_recorte_marco not in preprocesamiento.PERFILES_RECORTE_MARCO:
                raise ValueError(f"Perfil de recorte desconocido: {self.perfil_recorte_marco!r}")
            if not self.recortar_marco:
                raise ValueError("perfil_recorte_marco requiere recortar_marco=true")
        preprocesamiento.obtenerGeometria(
            self.backbone, preprocesamiento.obtenerPerfilBackbone(self.backbone, self.pesos),
            self.estrategia_geometrica, self.resolucion,
        )
        return self


DiagnosticoBaseline = Literal["diagnostico1", "diagnostico2"]


class ParametrosBaselines(ParametrosExperimentoBase):
    type: Literal["baselines"] = "baselines"
    diagnosticos: list[DiagnosticoBaseline] = Field(
        min_length=1, default_factory=lambda: list(get_args(DiagnosticoBaseline)),
    )
    generar_mayoritaria: bool = Field(default=True, strict=True)
    backbones: list[BackboneVisual] = Field(default_factory=list)
    ponderar_por_paciente: bool = Field(default=True, strict=True)
    epocas: int = Field(default=30, gt=0, strict=True)
    batch_size: int = Field(default=64, gt=0, strict=True)
    learning_rate: float = Field(default=0.001, gt=0, allow_inf_nan=False, strict=True)
    weight_decay: float = Field(default=0.0001, ge=0, allow_inf_nan=False, strict=True)
    dispositivo_calculo: Literal["auto", "cpu", "cuda"] = "auto"
    num_workers: int = Field(default=0, ge=0, strict=True)

    @field_validator("diagnosticos", "backbones")
    @classmethod
    def validarSeleccionSinDuplicados(cls, valores: list[str]) -> list[str]:
        if len(set(valores)) != len(valores):
            raise ValueError("No se permiten identificadores duplicados")
        return valores

    @model_validator(mode="after")
    def validarConfiguracionBaselines(self):
        if not self.generar_mayoritaria and not self.backbones:
            raise ValueError("Activa generar_mayoritaria o selecciona al menos un backbone")
        self.validarEntradas({
            referencia.clave if referencia.entrada is None else referencia.entrada
            for dependencia in self.dependencias for referencia in dependencia.artefactos
        })
        return self

    def validarEntradas(self, alias: set[str]) -> dict[str, str]:
        """Aplica el mismo contrato de alias en la configuración y en el contexto."""
        tipos = {"train_npz": "npz"}
        for backbone in self.backbones:
            tipos[f"train_{backbone}_npz"] = "npz"
            tipos[f"preprocesamiento_{backbone}"] = "json"
        faltantes, adicionales = tipos.keys() - alias, alias - tipos.keys()
        if faltantes or adicionales:
            raise ValueError(
                f"Entradas de baselines incorrectas. Faltantes: {sorted(faltantes)}. "
                f"No previstas: {sorted(adicionales)}"
            )
        return tipos

class EntradaBackboneCongelado(OpcionesComparacion):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$", max_length=48)
    backbone: BackboneVisual
    batch_size_embeddings: EnteroPositivo | None = None
    folds: list[FoldCongelado] = Field(min_length=2)

    @model_validator(mode="after")
    def validarFolds(self):
        if len({fold.npz for fold in self.folds}) != len(self.folds):
            raise ValueError(f"{self.id}: los alias de NPZ deben ser distintos dentro de una entrada")
        return self


class ParametrosCompararModelosCongelados(ParametrosExperimentoBase):
    type: Literal["comparar_modelos_congelados"] = "comparar_modelos_congelados"
    diagnostico: CampoDiagnostico
    backbones: list[EntradaBackboneCongelado] = Field(min_length=1)
    clasificadores: list[GridClasificador] = Field(min_length=1, default_factory=lambda: [ClasificadorLinear()])
    grid_entrenamiento: GridEntrenamiento = Field(default_factory=GridEntrenamiento)
    optimizador: OptimizadorCongelado = Field(default_factory=OpcionesAdam)
    evaluacion: EvaluacionCongelados = Field(default_factory=EvaluacionCongelados)
    guardado_modelos: GuardadoModelos = Field(default_factory=GuardadoModelos)
    dispositivo_calculo: Literal["auto", "cpu", "cuda"] = "auto"
    num_workers: int = Field(default=0, ge=0, strict=True)
    batch_size_embeddings: EnteroPositivo = 16
    guardar_embeddings: bool = Field(default=False, strict=True)
    graficos: GraficosCongelados = Field(default_factory=GraficosCongelados)

    def tiposEntradas(self) -> dict[str, str]:
        tipos = {}
        for entrada in self.backbones:
            for fold in entrada.folds:
                for alias, tipo in ((fold.npz, "npz"), (fold.preprocesamiento, "json")):
                    if tipos.setdefault(alias, tipo) != tipo:
                        raise ValueError(f"El alias {alias!r} no puede ser NPZ y JSON a la vez")
        return tipos

    @model_validator(mode="after")
    def validarComparacion(self):
        if len({entrada.id for entrada in self.backbones}) != len(self.backbones):
            raise ValueError("Los identificadores de entrada de backbone deben ser únicos")
        if len({len(entrada.folds) for entrada in self.backbones}) != 1:
            raise ValueError("Todas las entradas deben declarar el mismo número de folds")
        alias = {
            r.clave if r.entrada is None else r.entrada
            for dependencia in self.dependencias for r in dependencia.artefactos
        }
        previstos = self.tiposEntradas().keys()
        if alias != previstos:
            raise ValueError(
                f"Alias de folds incorrectos. Faltantes: {sorted(previstos - alias)}. "
                f"No previstos: {sorted(alias - previstos)}"
            )
        return self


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
        ParametrosCorrelaciones,
        ParametrosPrediccionCaracteristicas,
        ParametrosEvaluarPrediccionCaracteristicas,

        # ===============================
        # ENTRENAMIENTO DE CLASIFICADORES
        # ===============================
        ParametrosPreprocesarImagenes,
        ParametrosBaselines,
        ParametrosCompararModelosCongelados,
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

# ============================
# ANÁLISIS DE LA BASE DE DATOS
# ============================

class AnalisisBD(BaseModel):
    dataset_completo: DetallesBD
    train: DetallesBD
    test: DetallesBD


class DetallesBD(BaseModel):
    total_pacientes: int
    total_imagenes: int
    num_imagenes_diagnostico_1: dict[Diagnostico1, int]
    num_imagenes_diagnostico_2: dict[Diagnostico2, int]
    num_pacientes_diagnostico_1: dict[Diagnostico1, int]
    num_pacientes_diagnostico_2: dict[Diagnostico2, int]

# ===============================
# ENTRENAMIENTO DE CLASIFICADORES
# ===============================

class ResultadosEntrenamiento(BaseModel):
    pass
