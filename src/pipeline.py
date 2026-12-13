"""
Created on 10/11/2026
@author: Eric Medina
"""
from __future__ import annotations

import os
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import cast

from pydantic import RootModel, TypeAdapter, ValidationError
from pydantic_core import PydanticSerializationError

from models.mod_artefactos import Artefacto, ErrorArtefacto, EspecificacionArtefacto
from models.mod_experimentos import DependenciaParametrosExperimento
from models.mod_pipeline import (
    EstadoDelExperimento,
    ParametrosPipeline,
    ResultadosPipeline,
)
from models.mod_reproducibilidad import InformacionRun
from models.mod_resultados import (
    ErrorEjecucion,
    EstadoExperimento,
    RegistroEjecucionExperimento,
    ResultadosExperimento,
    ResultadosExperimentoBase,
)
from src.experimentos.contexto_experimento import ContextoExperimento
from src.experimentos.experimento_base import ExperimentoBase
from src.experimentos.registro_experimentos import resolverExperimento
from src.grafo_experimentos import Grafo, Nodo
from src.utils.archivos import crearDirectorio, guardarJSON, guardarTexto
from src.utils.assertArtefactos import validarRutasArtefactos
from src.utils.informe_ejecucion import generarInformeEjecucion
from src.utils.reproducibilidad import (
    fijarSemilla,
    generarManifestDataset,
    guardarDependencias,
    obtenerCommitGit,
    obtenerConfiguracionDeterminismo,
    obtenerEjecutablePython,
    obtenerEquipo,
    obtenerFechaInicioUTC,
    obtenerGitDirty,
    obtenerVersionesPaquetes,
    obtenerVersionPython,
    sha256Archivo,
    sha256Dataset,
)

ADAPTADOR_RESULTADOS = TypeAdapter(ResultadosExperimento)

class Pipeline():
    """Prepara y ejecuta experimentos según sus dependencias y registra sus resultados."""

    _ANCHO_CONSOLA = 78

    # ==================
    # CONSOLA E INFORMES
    # ==================

    @staticmethod
    def _formatearDuracion(segundos: float) -> str:
        """Representación compacta de una duración medida con perf_counter."""
        if segundos < 60:
            return f"{segundos:.2f} s"
        minutos, segundos_restantes = divmod(segundos, 60)
        if minutos < 60:
            return f"{int(minutos)} min {segundos_restantes:.1f} s"
        horas, minutos_restantes = divmod(int(minutos), 60)
        return f"{horas} h {minutos_restantes} min {segundos_restantes:.1f} s"

    @classmethod
    def _imprimirTitulo(cls, titulo: str) -> None:
        print("\n" + "=" * cls._ANCHO_CONSOLA, flush=True)
        print(f"  {titulo}", flush=True)
        print("=" * cls._ANCHO_CONSOLA, flush=True)

    @classmethod
    def _imprimirSubtitulo(cls, titulo: str) -> None:
        print("\n" + "-" * cls._ANCHO_CONSOLA, flush=True)
        print(f"  {titulo}", flush=True)
        print("-" * cls._ANCHO_CONSOLA, flush=True)

    @staticmethod
    def _mensaje(nivel: str, mensaje: str) -> None:
        """Muestra cada mensaje de inmediato durante ejecuciones largas."""
        print(f"    [{nivel:<10}] {mensaje}", flush=True)

    @staticmethod
    def _idsResumidos(ids: list[int], maximo: int = 15) -> str:
        if not ids:
            return "ninguno"
        visibles = ", ".join(map(str, ids[:maximo]))
        return (
            f"{visibles}, ... (+{len(ids) - maximo})"
            if len(ids) > maximo else visibles
        )

    def _mostrarResumenConfiguracion(self) -> None:
        parametros = self.parametros
        total_dependencias = sum(
            len(exp.dependencias) for exp in parametros.experimentos.values()
        )
        self._imprimirSubtitulo("CONFIGURACIÓN")
        self._mensaje("INFO", f"Pipeline ID: {parametros.id}")
        self._mensaje("INFO", f"Política de errores: {parametros.politica_resultados}")
        self._mensaje("INFO", f"Experimentos: {len(parametros.experimentos)}")
        self._mensaje("INFO", f"Dependencias declaradas: {total_dependencias}")
        self._mensaje("INFO", f"Semilla global: {parametros.global_seed}")
        self._mensaje("INFO", f"Mostrar imágenes: {parametros.mostrar_imagenes}")
        self._mensaje("INFO", f"Dataset: {parametros.ruta_dataset}")
        self._mensaje("INFO", f"Resultados: {self.base_dir}")
        decisiones = getattr(parametros, "decisiones_vinculadas", [])
        if decisiones:
            self._mensaje("INFO", f"Decisiones vinculadas: {', '.join(decisiones)}")

    def _mostrarProgreso(
        self,
        procesados: int,
        total: int,
        resultados: list[RegistroEjecucionExperimento],
        inicio_tiempo: float,
    ) -> None:
        cuentas = Counter(registro.estado for registro in resultados)
        porcentaje = 100 * procesados / total if total else 100.0
        resumen = (
            f"OK {cuentas['exitoso']} | "
            f"parciales {cuentas['con_fallos']} | "
            f"fallidos {cuentas['fallido']} | "
            f"bloqueados {cuentas['bloqueado']} | "
            f"cancelados {cuentas['cancelado']}"
        )
        self._mensaje(
            "PROGRESO",
            f"{procesados}/{total} ({porcentaje:.0f} %) | {resumen}"
        )
        self._mensaje(
            "TIEMPO",
            f"Transcurrido desde el inicio: "
            f"{self._formatearDuracion(time.perf_counter() - inicio_tiempo)}"
        )

    def _mostrarResumenFinal(
        self,
        resultados: list[RegistroEjecucionExperimento],
        duraciones: dict[int, float],
        duracion_total: float,
    ) -> None:
        self._imprimirTitulo(f"RESUMEN FINAL | PIPELINE {self.parametros.id}")
        cuentas = Counter(registro.estado for registro in resultados)
        self._mensaje("INFO", f"Experimentos procesados: {len(resultados)}")
        for estado, etiqueta in (
            ("exitoso", "Exitosos"),
            ("con_fallos", "Con fallos parciales"),
            ("fallido", "Fallidos"),
            ("bloqueado", "Bloqueados"),
            ("cancelado", "Cancelados"),
        ):
            self._mensaje("RESUMEN", f"{etiqueta}: {cuentas[estado]}")
        print("\n    DETALLE DE EXPERIMENTOS", flush=True)
        print("    " + "-" * 70, flush=True)
        for registro in resultados:
            tipo = self.parametros.experimentos[registro.id_experimento].type
            duracion = self._formatearDuracion(
                duraciones.get(registro.id_experimento, 0.0)
            )
            print(
                f"    ID {registro.id_experimento:<4} "
                f"{tipo:<32} "
                f"{registro.estado:<12} {duracion}", flush=True
            )
        print("    " + "-" * 70, flush=True)
        self._mensaje("TIEMPO", f"Duración total: {self._formatearDuracion(duracion_total)}")
        self._mensaje("INFO", f"Directorio de resultados: {self.base_dir}")
        if cuentas['fallido'] or cuentas['con_fallos']:
            self._mensaje("AVISO", "Hay experimentos con errores; consulta sus resultados.json.")
        elif cuentas['cancelado'] or cuentas['bloqueado']:
            self._mensaje("AVISO", "Hay experimentos que no llegaron a ejecutarse.")
        else:
            self._mensaje("OK", "Todos los experimentos terminaron correctamente.")

    def _guardarInformeFinal(
        self,
        *,
        registros: list[RegistroEjecucionExperimento],
        duraciones: dict[int, float],
        inicio_utc: datetime,
        fin_utc: datetime,
        duracion_total: float,
        interrupcion: Exception | None = None,
        etapa_interrupcion: str | None = None,
    ) -> Path:
        """Persiste el informe legible sin alterar los resultados del pipeline."""
        ruta = self.base_dir / "informe_ejecucion.md"
        contenido = generarInformeEjecucion(
            parametros=self.parametros,
            orden=self._orden_experimentos,
            registros=registros,
            duraciones=duraciones,
            inicio_utc=inicio_utc,
            fin_utc=fin_utc,
            duracion_total=duracion_total,
            reproducibilidad=getattr(self, "archivo_reproducibilidad", None),
            interrupcion=interrupcion,
            etapa_interrupcion=etapa_interrupcion,
        )
        guardarTexto(contenido, ruta)
        return ruta

    # ==============
    # INICIALIZACIÓN
    # ==============

    def __init__(
        self,
        parametros: ParametrosPipeline,
        *,
        solo_validacion: bool = False,
        orden_inicial: list[int] | None = None,
    ) -> None:
        self._ejecutado = False  # Una ejecución por instancia
        self.parametros = parametros
        self._solo_validacion = solo_validacion
        inicio_preparacion = time.perf_counter()
        titulo = (
            f"COMPROBACIÓN DE CONFIGURACIÓN | PIPELINE {parametros.id}"
            if solo_validacion else f"INICIALIZACIÓN | PIPELINE {parametros.id}"
        )
        self._imprimirTitulo(titulo)

        try:
            self._mensaje("PREPARANDO", "Construyendo el grafo de experimentos...")
            self.crearGrafo()
            self._mensaje("OK", f"Grafo construido: {len(self.grafo.nodos)} nodos.")

            self._mensaje("VALIDANDO", "Comprobando ciclos con Tarjan...")
            nodos, ciclos = self.grafo.tieneCiclos()
            if ciclos:
                ids = [nodo.experiment_id for nodo in nodos]
                raise ValueError(f"Se han detectado ciclos: {ids}")
            self._mensaje("OK", "Grafo acíclico.")

            self._orden_experimentos: list[int] = list(
                self.grafo.ordenTopologico()
            )
            self._mensaje("OK", "Orden topológico calculado mediante Kahn.")
            if orden_inicial is not None:
                # Validar ANTES de crear el directorio de salida: un orden
                # incorrecto no debe dejar una carpeta de ejecución reservada.
                self.modificarOrdenTopologico(orden_inicial)

            self._mensaje("PREPARANDO", "Creando instancias y declarando salidas...")
            self.crearInstanciasExperimentos()
            self._mensaje(
                "OK", f"Instancias preparadas: {len(self.instancias_experimentos)}."
            )

            self._mensaje("VALIDANDO", "Comprobando referencias de artefactos...")
            self.validarReferencias()
            self._mensaje("OK", "Referencias de dependencias válidas.")

            if self.parametros.ruta is None:
                raise ValueError(
                    "Falta la ruta de ejecución. Usa prepararParametrosPipeline() "
                    "antes de construir Pipeline, o proporciona 'ruta'."
                )

            self._mensaje(
                "VALIDANDO" if solo_validacion else "PREPARANDO",
                "Comprobando directorio de ejecución..."
            )
            self.base_dir = self.validarDirectorioEjecucion(
                self.parametros.ruta, crear=not solo_validacion
            )
            self.resultados_dir = self.base_dir / "Resultados"
            if not solo_validacion:
                crearDirectorio(self.resultados_dir)
                guardarJSON(parametros, self.base_dir / "parametros_pipeline.json")
                self._mensaje("OK", f"Directorio preparado: {self.base_dir}")
            else:
                self._mensaje(
                    "OK", f"Directorio disponible: {self.base_dir} (no reservado)"
                )

            self.diccionario_artefactos: dict[int, dict[str, Artefacto]] = {}
            self._mostrarResumenConfiguracion()
            self.mostrarOrdenTopologico()
            self._mensaje(
                "LISTO",
                ("Comprobación finalizada" if solo_validacion else "Inicialización completada")
                + " en "
                + self._formatearDuracion(time.perf_counter() - inicio_preparacion)
                + "."
            )
            self._mensaje("INFO", "Puedes modificar el orden antes de ejecutar.")

        except Exception as exc:
            self._mensaje(
                "ERROR",
                f"Inicialización fallida: {type(exc).__name__}: {exc}"
            )
            raise

    # ================
    # ORDEN TOPOLÓGICO
    # ================

    def mostrarOrdenTopologico(self) -> None:
        """Muestra el orden efectivo, las salidas y las dependencias declaradas."""
        self._imprimirSubtitulo("Orden topológico actual")
        total = len(self._orden_experimentos)
        if not total:
            self._mensaje("AVISO", "No hay experimentos configurados.")
            return
        for posicion, id_experimento in enumerate(self._orden_experimentos, start=1):
            parametros = self.parametros.experimentos[id_experimento]
            productores = [
                dependencia.id_experimento for dependencia in parametros.dependencias
            ]
            dependencias = ", ".join(map(str, productores)) if productores else "ninguna"
            print(
                f"    {posicion:>2}/{total:<2} | ID {id_experimento:<4} | "
                f"{parametros.type:<32} | depende de: {dependencias}",
                flush=True,
            )
            salidas = self.salidas_previstas.get(id_experimento, {})
            self._mensaje(
                "SALIDAS", ", ".join(salidas) if salidas else "ninguna declarada"
            )
            for dependencia in parametros.dependencias:
                if not dependencia.artefactos:
                    self._mensaje(
                        "REQUIERE",
                        f"Experimento {dependencia.id_experimento}: ejecución exitosa"
                    )
                else:
                    referencias = ", ".join(
                        f"{ref.clave} -> {ref.entrada or ref.clave}"
                        for ref in dependencia.artefactos
                    )
                    self._mensaje(
                        "REQUIERE",
                        f"Experimento {dependencia.id_experimento}: {referencias}"
                    )
        self._mensaje("INFO", "Los experimentos independientes pueden reordenarse.")

    def modificarOrdenTopologico(self, nuevo_orden: list[int]) -> None:
        """
        Reordena los experimentos sin modificar el grafo ni sus dependencias.

        El orden nuevo debe contener exactamente todos los IDs, una sola vez,
        y situar cada productor antes que cualquier consumidor suyo.
        Si no es válido, conserva el orden anterior.
        """
        if self._ejecutado:
            raise RuntimeError(
                "No se puede modificar el orden una vez iniciada la ejecución."
            )

        if not isinstance(nuevo_orden, list) or any(
            type(id_experimento) is not int for id_experimento in nuevo_orden
        ):
            raise TypeError("nuevo_orden debe ser una lista de IDs enteros.")

        ids_esperados = set(self.grafo.nodos_por_id)
        ids_recibidos = set(nuevo_orden)

        if len(nuevo_orden) != len(ids_esperados) or ids_recibidos != ids_esperados:
            vistos: set[int] = set()
            duplicados: set[int] = set()
            for id_experimento in nuevo_orden:
                if id_experimento in vistos:
                    duplicados.add(id_experimento)
                vistos.add(id_experimento)
            faltantes = sorted(ids_esperados - ids_recibidos)
            desconocidos = sorted(ids_recibidos - ids_esperados)
            raise ValueError(
                "El orden debe incluir cada experimento exactamente una vez. "
                f"Duplicados: {sorted(duplicados)}. "
                f"Faltantes: {faltantes}. "
                f"Desconocidos: {desconocidos}."
            )

        posicion = {
            id_experimento: indice
            for indice, id_experimento in enumerate(nuevo_orden)
        }

        # Comprobar cada arista directa es suficiente: las restricciones
        # transitivas quedan satisfechas si todas las directas lo están.
        for nodo in self.grafo.nodos:
            for arista in nodo.aristas_hijos:
                productor = arista.origen.experiment_id
                consumidor = arista.destino.experiment_id
                if posicion[productor] >= posicion[consumidor]:
                    raise ValueError(
                        f"Orden inválido: el experimento {consumidor} "
                        f"depende de {productor} y no puede ejecutarse antes."
                    )

        orden_anterior = self._orden_experimentos.copy()
        self._orden_experimentos = nuevo_orden.copy()
        self._mensaje("OK", "Orden topológico actualizado correctamente.")
        self._mensaje("ORDEN", f"Anterior: {orden_anterior}")
        self._mensaje("ORDEN", f"Nuevo:    {self._orden_experimentos}")


    # =============================================
    # DIRECTORIO Y COMPROBACIÓN DE LA CONFIGURACIÓN
    # =============================================

    @staticmethod
    def validarDirectorioEjecucion(
        ruta: Path | str, *, crear: bool = True
    ) -> Path:

        directorio = Path(ruta).expanduser().resolve()
        base_acceso = directorio

        if directorio.exists():

            if not directorio.is_dir():
                raise NotADirectoryError(
                    f"La ruta '{directorio}' existe, "
                    "pero no es un directorio."
                )

            if any(directorio.iterdir()):
                raise FileExistsError(
                    f"El directorio '{directorio}' "
                    "no está vacío. Cada ejecución "
                    "debe utilizar un directorio vacío."
                )

        elif crear:
            directorio.mkdir(
                parents=True,
                exist_ok=False
            )
        else:
            for antecesor in directorio.parents:
                if antecesor.exists():
                    if not antecesor.is_dir():
                        raise NotADirectoryError(
                            f"El antecesor '{antecesor}' no es un directorio."
                        )
                    base_acceso = antecesor
                    break
            else:
                raise FileNotFoundError(f"No existe ningún directorio padre para '{directorio}'.")

        if not crear and not os.access(base_acceso, os.W_OK | os.X_OK):
            raise PermissionError(f"No hay acceso de escritura a '{base_acceso}'.")

        return directorio



    def comprobarConfiguracion(self) -> None:
        """Confirma el plan validado sin iniciar experimentos ni escribir archivos."""
        if self._ejecutado:
            raise RuntimeError("No se puede comprobar una ejecución ya iniciada.")
        self._imprimirSubtitulo("RESULTADO DE LA COMPROBACIÓN")
        self._mensaje("OK", "Grafo, ciclos, experimentos y referencias validados.")
        self._mensaje("OK", f"{len(self._orden_experimentos)} experimentos planificados.")
        self._mensaje("OK", f"Ruta de salida admisible: {self.base_dir}")
        if not self._solo_validacion:
            self._mensaje("AVISO", "El directorio de ejecución ya fue preparado.")
        else:
            self._mensaje("INFO", "No se han creado archivos de ejecución.")
        self.mostrarOrdenTopologico()


    # ===============================
    # GRAFO, INSTANCIAS Y REFERENCIAS
    # ===============================

    def crearGrafo(self) -> None:
        self.grafo = Grafo()

        for experimento in self.parametros.experimentos.values():
            self.grafo.addNodo(experimento.id)

        for experimento in self.parametros.experimentos.values():
            for dependencia in experimento.dependencias:

                creado = self.grafo.addArista(
                    dependencia.artefactos,
                    dependencia.id_experimento,
                    experimento.id
                )

                if not creado:
                    raise ValueError(
                        f"Dependencia inválida: "
                        f"{dependencia.id_experimento} → "
                        f"{experimento.id}"
                    )

    def crearInstanciasExperimentos(self) -> None:
        self.instancias_experimentos: dict[int, ExperimentoBase] = {}
        self.estado_experimentos: dict[int, EstadoDelExperimento] = {}

        self.salidas_previstas: dict[int, dict[str, EspecificacionArtefacto]] = {}

        for parametros in self.parametros.experimentos.values():

            clase = resolverExperimento(parametros.type)
            instancia = clase(parametros)

            self.instancias_experimentos[parametros.id] = instancia
            self.estado_experimentos[parametros.id] = "pendiente"

            self.salidas_previstas[parametros.id] = (
                instancia.obtenerSalidasPrevistas()
            )
    
    def validarReferencias(self) -> None:
        for experimento in self.parametros.experimentos.values():
            tipos = {}
            for dependencia in experimento.dependencias:

                salidas = self.salidas_previstas[
                    dependencia.id_experimento
                ]

                for referencia in dependencia.artefactos:

                    if referencia.clave not in salidas:
                        raise ValueError(
                            f"El experimento {experimento.id} "
                            f"necesita el artefacto "
                            f"'{referencia.clave}' del experimento "
                            f"{dependencia.id_experimento}, "
                            "pero este no lo tiene previsto "
                            "entre sus salidas"
                        )
                    alias = referencia.clave if referencia.entrada is None else referencia.entrada
                    tipos[alias] = salidas[referencia.clave].tipo
            self.instancias_experimentos[experimento.id].validarTiposEntradas(tipos)

    
    # ====================================
    # POLÍTICAS Y VALIDACIÓN DE RESULTADOS
    # ====================================

    def gestionarResultadoExperimento(
        self,
        resultado_ejecucion: EstadoExperimento,
        artefactos_fallidos: dict[str, ErrorArtefacto] | None,
        id_experimento: int
    ) -> None:
        politica = self.parametros.politica_resultados
        estados_antes = self.estado_experimentos.copy()

        if politica == "estricto_total":
            if resultado_ejecucion in ("fallido", "con_fallos"):
                for experimento in self._orden_experimentos:
                    if self.estado_experimentos[experimento] != "ejecutado":
                        self.estado_experimentos[experimento] = "cancelado"

        elif politica == "estricto_parcial":
            if resultado_ejecucion in ("fallido", "con_fallos"):
                descendientes = self.grafo.getDescendientes(id_experimento)
                for id_descendiente in descendientes:
                    self.estado_experimentos[id_descendiente] = "bloqueado"

        elif politica == "blando":
            if resultado_ejecucion == "fallido":
                descendientes = self.grafo.getDescendientes(id_experimento)
                for id_descendiente in descendientes:
                    self.estado_experimentos[id_descendiente] = "bloqueado"

            if resultado_ejecucion == "con_fallos":
                descendientes_bloqueados = []
                raiz, encontrado = self.grafo.getNodo(id_experimento)
                if not encontrado:
                    raise ValueError(
                        f"El experimento {id_experimento} no se ha encontrado en el grafo"
                    )

                for arista in cast(Nodo, raiz).aristas_hijos:
                    destino = arista.getDestino()
                    if len(arista.artefactos) == 0:
                        descendientes_bloqueados.append(destino)
                        self.estado_experimentos[destino.experiment_id] = "bloqueado"

                    for artefacto in arista.artefactos:
                        if (
                            artefactos_fallidos is not None
                            and artefacto.clave in artefactos_fallidos
                        ):
                            descendientes_bloqueados.append(destino)
                            self.estado_experimentos[destino.experiment_id] = "bloqueado"

                for descendiente_bloqueado in descendientes_bloqueados:
                    descendientes = self.grafo.getDescendientes(
                        descendiente_bloqueado.experiment_id
                    )
                    for id_descendiente in descendientes:
                        self.estado_experimentos[id_descendiente] = "bloqueado"

        # Informar solo de los cambios reales que ha provocado la política.
        cambios = [
            id_exp for id_exp in self._orden_experimentos
            if estados_antes[id_exp] != self.estado_experimentos[id_exp]
        ]
        if cambios:
            destinos = {self.estado_experimentos[id_exp] for id_exp in cambios}
            estado = next(iter(destinos)) if len(destinos) == 1 else "actualizados"
            self._mensaje(
                "POLÍTICA",
                f"{politica}: {len(cambios)} experimento(s) {estado}: "
                f"{self._idsResumidos(cambios)}"
            )
        elif resultado_ejecucion == "con_fallos":
            self._mensaje(
                "POLÍTICA",
                f"{politica}: no es necesario bloquear nuevos experimentos."
            )


    def evaluarResultadoExperimento(
        self,
        id_experimento: int,
        resultado: ResultadosExperimento
    ) -> tuple[EstadoExperimento, ErrorEjecucion | None, bool]:
        """Devuelve el estado, el error y si el resultado puede guardarse para diagnóstico."""

        prefijo = f"[Experimento {id_experimento}]"

        self._mensaje("VALIDANDO", f"{prefijo} Comprobando el contrato de resultados...")

        # Un resultado serializable puede conservarse para diagnóstico aunque
        # incumpla el contrato de publicación de artefactos.
        try:
            resultado_validado = ADAPTADOR_RESULTADOS.validate_python(
                resultado
            )

            # Un resultado puede haberse mutado después de su validación inicial.
            datos = resultado_validado.model_dump(round_trip=True, warnings="error")
            revalidado = type(resultado_validado).model_validate(datos, strict=True)
            for modelo in (
                revalidado, *revalidado.artefactos.values(), *revalidado.artefactos_fallidos.values()
            ):
                faltantes = type(modelo).model_fields.keys() - modelo.model_fields_set
                if faltantes:
                    raise ValueError(f"Faltan campos en {type(modelo).__name__}: {sorted(faltantes)}")

            resultado_validado.model_dump_json(warnings="error")

            puede_guardar = True

        except (
            ValidationError,
            PydanticSerializationError,
            OSError,
            TypeError,
            ValueError
        ) as e:

            self._mensaje(
                "ERROR",
                f"{prefijo} Resultado incompatible con ResultadosExperimento o JSON."
            )
            self._mensaje("DETALLE", f"{type(e).__name__}: {e}")

            return (
                "fallido",
                ErrorEjecucion(
                    tipo="ResultadoInvalido",
                    mensaje=f"Resultado no válido o no serializable: {e}"
                ),
                False
            )

        def fallido(
            mensaje: str
        ) -> tuple[EstadoExperimento, ErrorEjecucion, bool]:

            self._mensaje("ERROR", f"{prefijo} {mensaje}")
            self._mensaje(
                "DIAGNÓSTICO",
                f"{prefijo} Se guardará el resultado, pero no se publicarán sus artefactos."
            )

            return (
                "fallido",
                ErrorEjecucion(
                    tipo="ResultadoInvalido",
                    mensaje=mensaje
                ),
                puede_guardar
            )

        if not isinstance(resultado, ResultadosExperimentoBase):
            return fallido(
                "El experimento no ha devuelto una instancia "
                "de ResultadosExperimentoBase."
            )

        tipo_esperado = self.parametros.experimentos[
            id_experimento
        ].type

        tipo_obtenido = getattr(resultado, "type", None)

        if tipo_obtenido != tipo_esperado:
            return fallido(
                f"Tipo de resultado incorrecto. "
                f"Esperado: '{tipo_esperado}'. "
                f"Obtenido: '{tipo_obtenido}'."
            )

        previstas = self.salidas_previstas[id_experimento]
        correctos = resultado.artefactos
        fallidos = resultado.artefactos_fallidos

        claves_previstas = set(previstas)
        claves_correctas = set(correctos)
        claves_fallidas = set(fallidos)

        self._mensaje(
            "ARTEFACTOS",
            f"{prefijo} Previstas: {len(claves_previstas)} | "
            f"correctas: {len(claves_correctas)} | fallidas: {len(claves_fallidas)}"
        )

        # Comprobar que ninguna salida aparece
        # simultáneamente como correcta y fallida
        duplicados = claves_correctas & claves_fallidas

        if duplicados:
            return fallido(
                f"Artefactos correctos y fallidos simultáneamente: "
                f"{sorted(duplicados)}"
            )

        # Todas las salidas previstas deben estar
        # clasificadas, sin salidas adicionales.
        faltantes = claves_previstas - (
            claves_correctas | claves_fallidas
        )

        inesperadas = (
            claves_correctas | claves_fallidas
        ) - claves_previstas

        if faltantes or inesperadas:
            return fallido(
                f"Salidas inconsistentes. "
                f"Faltantes: {sorted(faltantes)}. "
                f"Inesperadas: {sorted(inesperadas)}."
            )

        for clave, artefacto in correctos.items():
            tipo_previsto = previstas[clave].tipo

            if artefacto.tipo != tipo_previsto:
                return fallido(
                    f"El artefacto '{clave}' tiene tipo "
                    f"'{artefacto.tipo}', pero se esperaba "
                    f"'{tipo_previsto}'."
                )

        for clave, error in fallidos.items():
            tipo_previsto = previstas[clave].tipo

            if error.tipo != tipo_previsto:
                return fallido(
                    f"El artefacto fallido '{clave}' tiene tipo "
                    f"'{error.tipo}', pero se esperaba "
                    f"'{tipo_previsto}'."
                )

        # Validar que los archivos correctos existen
        try:
            validarRutasArtefactos(correctos)

        except (OSError, ValueError, TypeError) as e:
            return fallido(
                f"Error de validación de rutas: {e}"
            )

        if resultado.tieneFallos():
            self._mensaje(
                "AVISO",
                f"{prefijo} Resultado parcial válido: {len(correctos)} "
                f"artefacto(s) disponible(s) y {len(fallidos)} fallido(s)."
            )

            return "con_fallos", None, True

        self._mensaje(
            "OK",
            f"{prefijo} Resultado exitoso: {len(correctos)} artefactos validados."
        )

        return "exitoso", None, True



    # ================
    # REPRODUCIBILIDAD
    # ================

    def reproducibilidad(self, fecha_inicio_utc: datetime) -> None:
        """Aplica la semilla global y guarda la procedencia del entorno y del dataset."""
        self._mensaje("SEMILLA", f"Configurando semilla global: {self.parametros.global_seed}")
        fijarSemilla(self.parametros.global_seed)

        self._mensaje("ENTORNO", "Recopilando dependencias instaladas con pip freeze...")
        guardarDependencias(self.base_dir / "requirements-freeze.txt")
        self._mensaje("OK", "Dependencias guardadas en requirements-freeze.txt.")

        self._mensaje("DATASET", "Generando el manifiesto y calculando SHA-256 de los archivos...")
        inicio_manifest = time.perf_counter()
        ruta_manifest = self.parametros.ruta_manifest
        manifest = generarManifestDataset(
            self.parametros.ruta_dataset,
            permitir_vacio=ruta_manifest is not None, omitir_enlaces=ruta_manifest is not None,
        )
        self._mensaje(
            "OK",
            f"Manifiesto generado: {len(manifest.get('files', []))} archivo(s) "
            f"en {self._formatearDuracion(time.perf_counter() - inicio_manifest)}."
        )

        self._mensaje("ENTORNO", "Recopilando versiones, hardware, Git y determinismo...")
        ruta_proyecto = Path(__file__).resolve().parents[1]
        self.archivo_reproducibilidad = InformacionRun(
            fecha_inicio_utc=fecha_inicio_utc,

            version_python=obtenerVersionPython(),
            ejecutable_python=obtenerEjecutablePython(),
            versiones_librerias=obtenerVersionesPaquetes(),

            equipo=obtenerEquipo(),

            version_git=obtenerCommitGit(ruta_proyecto),
            git_dirty=obtenerGitDirty(ruta_proyecto),

            hash_dataset=sha256Dataset(
                self.parametros.ruta_dataset,
                manifest
            ),
            manifest_dataset=manifest,
            hash_manifest=sha256Archivo(ruta_manifest) if ruta_manifest is not None else None,

            configuracion_determinismo=(
                obtenerConfiguracionDeterminismo()
            )
        )

        guardarJSON(self.archivo_reproducibilidad, self.base_dir / "reproducibilidad.json")
        self._mensaje("OK", "Información de reproducibilidad registrada.")

    
    # =======================
    # CONTEXTO DE EXPERIMENTO
    # =======================

    def crearContexto(
        self,
        dependencias: list[DependenciaParametrosExperimento],
        directorio: Path,
        semilla_efectiva: int | None = None,
    ) -> ContextoExperimento:
        """Resuelve las entradas a partir de los artefactos publicados por sus productores."""

        entradas: dict[str, Artefacto] = {}

        for dependencia in dependencias:
            id_productor = dependencia.id_experimento

            # Incluso una dependencia sin artefactos exige que el productor figure en el registro.
            if id_productor not in self.diccionario_artefactos:
                raise ValueError(
                    f"El experimento {id_productor} "
                    "todavía no se ha ejecutado correctamente"
                )

            artefactos_resultado = self.diccionario_artefactos[id_productor]

            for referencia in dependencia.artefactos:

                nombre = (
                    referencia.entrada
                    if referencia.entrada is not None
                    else referencia.clave
                )

                if referencia.clave not in artefactos_resultado:
                    raise ValueError(
                        f"El experimento {id_productor} "
                        f"no ha generado el artefacto "
                        f"'{referencia.clave}'"
                    )

                if nombre in entradas:
                    raise ValueError(
                        f"El nombre de entrada '{nombre}' "
                        "está duplicado"
                    )

                # Aísla el descriptor y sus metadatos de mutaciones del consumidor.
                entradas[nombre] = artefactos_resultado[referencia.clave].model_copy(deep=True)

        ruta_manifest = self.parametros.ruta_manifest
        reproducibilidad = getattr(self, "archivo_reproducibilidad", None)
        return ContextoExperimento(
            entradas=entradas,
            directorio=directorio,
            ruta_dataset=Path(self.parametros.ruta_dataset).expanduser().resolve(),
            mostrar_imagenes=self.parametros.mostrar_imagenes,
            ruta_manifest=Path(ruta_manifest).expanduser().resolve() if ruta_manifest is not None else None,
            hash_manifest=reproducibilidad.hash_manifest if reproducibilidad is not None else None,
            hash_dataset=reproducibilidad.hash_dataset if reproducibilidad is not None else None,
            semilla_efectiva=self.parametros.global_seed if semilla_efectiva is None else semilla_efectiva,
        )



    # ========================
    # EJECUCIÓN Y PERSISTENCIA
    # ========================

    def ejecutarPipeline(self) -> ResultadosPipeline:
        """Ejecuta el orden activo una vez y guarda los registros de cada paso."""
        if self._solo_validacion:
            raise RuntimeError(
                "Este Pipeline se creó con solo_validacion=True. "
                "Crea una instancia normal para ejecutar."
            )
        if self._ejecutado:
            raise RuntimeError(
                f"El pipeline {self.parametros.id} ya ha sido ejecutado. "
                "Cada instancia de Pipeline solo permite una ejecución."
            )
        self._ejecutado = True

        fecha_inicio_utc = obtenerFechaInicioUTC()
        inicio_tiempo = time.perf_counter()
        self._imprimirTitulo(f"INICIO DE EJECUCIÓN | PIPELINE {self.parametros.id}")
        self._mensaje("INICIO", f"Fecha UTC: {fecha_inicio_utc.isoformat()}")
        self._mensaje("INFO", f"Política activa: {self.parametros.politica_resultados}")
        self._mensaje("INFO", f"Experimentos planificados: {len(self._orden_experimentos)}")
        self.mostrarOrdenTopologico()  # Puede haberse cambiado desde __init__.

        resultados: list[RegistroEjecucionExperimento] = []
        duraciones: dict[int, float] = {}
        total = len(self._orden_experimentos)
        etapa_actual = "Preparación inicial"

        try:
            etapa_actual = "Preparación de la ejecución"
            self._imprimirSubtitulo("PREPARACIÓN DE LA EJECUCIÓN")
            guardarJSON(
                RootModel[list[int]](list(self._orden_experimentos)),
                self.base_dir / "orden_ejecucion.json"
            )
            self._mensaje("OK", "Orden definitivo registrado.")

            inicio_reproducibilidad = time.perf_counter()
            self._mensaje(
                "PREPARANDO",
                "Configurando semilla, entorno, dependencias y manifiesto del dataset..."
            )
            etapa_actual = "Recopilación de reproducibilidad"
            self.reproducibilidad(fecha_inicio_utc)
            self._mensaje(
                "OK",
                "Reproducibilidad preparada en "
                f"{self._formatearDuracion(time.perf_counter() - inicio_reproducibilidad)}."
            )
            informacion_run = getattr(self, "archivo_reproducibilidad", None)
            if informacion_run is not None:
                self._mensaje("DATASET", f"SHA-256: {informacion_run.hash_dataset}")
                self._mensaje("GIT", f"Commit: {informacion_run.version_git or 'no disponible'} | "
                              f"cambios locales: {informacion_run.git_dirty}")

            for posicion, experimento_id in enumerate(
                self._orden_experimentos, start=1
            ):
                inicio_paso = time.perf_counter()
                experimento = self.parametros.experimentos[experimento_id]
                etapa_actual = f"Experimento {experimento_id} ({experimento.type})"
                self._imprimirSubtitulo(
                    f"EXPERIMENTO {posicion}/{total} | "
                    f"ID {experimento_id} | {experimento.type}"
                )
                self._mensaje(
                    "ESTADO", f"Estado planificado: {self.estado_experimentos[experimento_id]}"
                )

                directorio = (
                    self.resultados_dir / f"{experimento.type}_{experimento.id}"
                )
                crearDirectorio(directorio)
                self._mensaje("DIRECTORIO", str(directorio))

                estado = self.estado_experimentos[experimento_id]
                if estado in ("bloqueado", "cancelado"):
                    motivo = (
                        "Dependencias o política de errores anteriores"
                        if estado == "bloqueado"
                        else "Cancelado por la política de errores"
                    )
                    self._mensaje(estado.upper(), f"No se ejecuta. {motivo}.")
                    registro = RegistroEjecucionExperimento(
                        id_experimento=experimento_id,
                        resultados=None,
                        estado=cast(EstadoExperimento, estado),
                        error=None,
                    )
                    guardarJSON(registro, directorio / "resultados.json")
                    resultados.append(registro)
                    duraciones[experimento_id] = time.perf_counter() - inicio_paso
                    self._mostrarProgreso(posicion, total, resultados, inicio_tiempo)
                    continue

                self._mensaje(
                    "ENTRADAS",
                    f"Resolviendo {len(experimento.dependencias)} dependencias..."
                )
                semilla = (
                    experimento.seed_especifica
                    if experimento.seed_especifica is not None
                    else self.parametros.global_seed
                )
                contexto = self.crearContexto(experimento.dependencias, directorio, semilla)
                if contexto.entradas:
                    for nombre, artefacto in contexto.entradas.items():
                        self._mensaje(
                            "ENTRADA", f"{nombre} [{artefacto.tipo}] -> {artefacto.ruta}"
                        )
                else:
                    self._mensaje("ENTRADAS", "Sin artefactos de entrada.")

                self._mensaje("SEMILLA", f"Semilla efectiva: {semilla}")
                if experimento.seed_especifica is not None:
                    fijarSemilla(experimento.seed_especifica)

                self._mensaje("EJECUTANDO", "Comienza ejecutar()...")
                inicio_ejecucion = time.perf_counter()
                resultado = None
                error = None
                try:
                    resultado = self.ejecutarExperimento(experimento.id, contexto)
                except Exception as exc:
                    error = ErrorEjecucion(
                        tipo=type(exc).__name__, mensaje=str(exc)
                    )
                    self._mensaje(
                        "ERROR", f"Excepción en ejecutar(): {error.tipo}: {error.mensaje}"
                    )
                finally:
                    fijarSemilla(self.parametros.global_seed)
                duracion_ejecucion = time.perf_counter() - inicio_ejecucion
                self._mensaje(
                    "TIEMPO", f"ejecutar() finalizado en "
                    f"{self._formatearDuracion(duracion_ejecucion)}."
                )
                self.estado_experimentos[experimento_id] = "ejecutado"

                if resultado is not None:
                    resultado_ejecucion, error, puede_guardar = (
                        self.evaluarResultadoExperimento(experimento_id, resultado)
                    )
                    registro = RegistroEjecucionExperimento(
                        id_experimento=experimento_id,
                        resultados=resultado if puede_guardar else None,
                        estado=resultado_ejecucion,
                        error=error,
                    )
                else:
                    resultado_ejecucion: EstadoExperimento = "fallido"
                    if error is None:
                        error = ErrorEjecucion(
                            tipo="ResultadoNoGenerado",
                            mensaje=(
                                f"El experimento {experimento_id} "
                                "no ha devuelto ningún resultado"
                            ),
                        )
                    registro = RegistroEjecucionExperimento(
                        id_experimento=experimento_id,
                        resultados=None,
                        estado=resultado_ejecucion,
                        error=error,
                    )
                    self._mensaje("ERROR", f"{error.tipo}: {error.mensaje}")

                self._mensaje("RESULTADO", f"Estado final: {resultado_ejecucion}")
                if registro.resultados is not None:
                    self._mensaje("DIAGNÓSTICO", "Resultado conservado en el registro JSON.")
                elif resultado_ejecucion == "fallido":
                    self._mensaje("DIAGNÓSTICO", "No hay un resultado serializable para guardar.")

                # El registro del paso debe quedar guardado antes de publicar sus salidas.
                guardarJSON(registro, directorio / "resultados.json")
                resultados.append(registro)

                if resultado_ejecucion != "fallido":
                    if experimento.id in self.diccionario_artefactos:
                        raise KeyError(
                            f"La clave '{experimento.id}' ya existe en el diccionario de artefactos"
                        )
                    artefactos = cast(ResultadosExperimento, resultado).artefactos
                    self.diccionario_artefactos[experimento.id] = artefactos
                    self._mensaje(
                        "PUBLICADOS", f"{len(artefactos)} artefacto(s) disponible(s)."
                    )
                    for clave, artefacto in artefactos.items():
                        self._mensaje(
                            "ARTEFACTO", f"{clave} [{artefacto.tipo}] -> {artefacto.ruta}"
                        )
                    if resultado_ejecucion == "con_fallos":
                        for clave, fallo in cast(
                            ResultadosExperimento, resultado
                        ).artefactos_fallidos.items():
                            self._mensaje(
                                "FALLO PARC.",
                                f"{clave} [{fallo.tipo}]: {fallo.error or 'sin detalle'}"
                            )
                else:
                    self._mensaje(
                        "NO PUBLICAR",
                        "El resultado es fallido; ningún artefacto estará disponible."
                    )

                self.gestionarResultadoExperimento(
                    resultado_ejecucion,
                    (
                        resultado.artefactos_fallidos
                        if resultado_ejecucion == "con_fallos" and resultado is not None
                        else None
                    ),
                    experimento_id,
                )
                duraciones[experimento_id] = time.perf_counter() - inicio_paso
                self._mensaje(
                    "TIEMPO",
                    f"Paso completo: {self._formatearDuracion(duraciones[experimento_id])}"
                )
                self._mostrarProgreso(posicion, total, resultados, inicio_tiempo)

            duracion_total = time.perf_counter() - inicio_tiempo
            etapa_actual = "Construcción del resultado global"
            resultado_pipeline = ResultadosPipeline(
                resultados_experimentos=resultados,
                duracion_total=duracion_total,
            )
            etapa_actual = "Persistencia de resultados globales"
            guardarJSON(
                resultado_pipeline,
                self.base_dir / "resultados_pipeline.json",
            )
            self._mensaje("OK", "Resultados globales guardados en resultados_pipeline.json.")
            etapa_actual = "Generación del informe final"
            ruta_informe = self._guardarInformeFinal(
                registros=resultados,
                duraciones=duraciones,
                inicio_utc=fecha_inicio_utc,
                fin_utc=obtenerFechaInicioUTC(),
                duracion_total=time.perf_counter() - inicio_tiempo,
            )
            self._mostrarResumenFinal(resultados, duraciones, duracion_total)
            self._mensaje("INFORME", f"Informe final disponible en: {ruta_informe}")
            return resultado_pipeline

        except Exception as exc:
            # Fallos fuera de ejecutar() son errores de preparación / infraestructura.
            # No se convierten en el estado 'fallido' de un experimento.
            self._imprimirTitulo(f"EJECUCIÓN INTERRUMPIDA | PIPELINE {self.parametros.id}")
            self._mensaje(
                "ERROR", f"{type(exc).__name__}: {exc}"
            )
            self._mensaje(
                "TIEMPO",
                "Transcurrido hasta la interrupción: "
                f"{self._formatearDuracion(time.perf_counter() - inicio_tiempo)}"
            )
            self._mensaje("INFO", f"Registros de pasos completados: {len(resultados)}/{total}")
            self._mensaje("INFO", f"Revisa los archivos existentes en {self.base_dir}")
            try:
                ruta_informe = self._guardarInformeFinal(
                    registros=resultados,
                    duraciones=duraciones,
                    inicio_utc=fecha_inicio_utc,
                    fin_utc=obtenerFechaInicioUTC(),
                    duracion_total=time.perf_counter() - inicio_tiempo,
                    interrupcion=exc,
                    etapa_interrupcion=etapa_actual,
                )
                self._mensaje(
                    "INFORME", f"Informe parcial disponible en: {ruta_informe}"
                )
            except Exception as exc_informe:
                # No ocultar la excepción original por un problema al guardar el informe.
                self._mensaje(
                    "AVISO",
                    "No se pudo guardar el informe parcial: "
                    f"{type(exc_informe).__name__}: {exc_informe}",
                )
            raise


    def ejecutarExperimento(
        self,
        id_experimento: int,
        contexto: ContextoExperimento
    ) -> ResultadosExperimento:
        instancia_experimento = self.instancias_experimentos[id_experimento]

        resultados = instancia_experimento.ejecutar(contexto)

        return resultados
