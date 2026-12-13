"""
Created on 20/11/2026
@author: Eric Medina

Experimento del framework para reutilizar artefactos de ejecuciones anteriores.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from models.mod_artefactos import Artefacto, ErrorArtefacto, EspecificacionArtefacto
from models.mod_experimentos import ParametrosImportarArtefactos
from models.mod_resultados import (
    RegistroEjecucionExperimento,
    ResultadosImportarArtefactos,
)
from src.experimentos.contexto_experimento import ContextoExperimento
from src.experimentos.experimento_base import ExperimentoBase
from src.utils.importacion_artefactos import copiarRecursoVerificado


class ExperimentoImportarArtefactos(ExperimentoBase):
    """Publica copias verificadas de salidas de una ejecución previa.

    Para utilizar artefactos de distintos productores/runs, declarar un
    experimento importador por productor. No modifica los archivos originales.
    """

    def __init__(self, parametros: ParametrosImportarArtefactos) -> None:
        if not isinstance(parametros, ParametrosImportarArtefactos):
            raise TypeError("Se requieren ParametrosImportarArtefactos")
        super().__init__(parametros)
        self.parametros: ParametrosImportarArtefactos = parametros

    def obtenerSalidasPrevistas(self) -> dict[str, EspecificacionArtefacto]:
        # El pipeline consulta estas salidas al validar las dependencias, antes de ejecutar.
        return {
            solicitud.clave_salida: EspecificacionArtefacto(tipo=solicitud.tipo)
            for solicitud in self.parametros.artefactos_a_importar
        }

    def _cargarRegistroOrigen(self) -> tuple[RegistroEjecucionExperimento, Path]:
        """Lee el registro del productor y confirma que puede aportar artefactos."""
        ruta_ejecucion = self.parametros.ruta_run_origen
        if not ruta_ejecucion.is_dir():
            raise FileNotFoundError(f"No existe la ejecución de origen: {ruta_ejecucion}")

        ruta_parametros = ruta_ejecucion / "parametros_pipeline.json"
        if not ruta_parametros.is_file():
            raise FileNotFoundError(f"Falta configuración de origen: {ruta_parametros}")

        with ruta_parametros.open(encoding="utf-8") as fichero:
            configuracion = json.load(fichero)

        id_origen = self.parametros.id_experimento_origen
        try:
            tipo_origen = configuracion["experimentos"][str(id_origen)]["type"]
        except (KeyError, TypeError) as exc:
            raise ValueError(
                f"El experimento {id_origen} no aparece en la configuración "
                f"de la ejecución {ruta_ejecucion}"
            ) from exc
        if not isinstance(tipo_origen, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", tipo_origen):
            raise ValueError("Tipo de experimento de origen inválido")

        ruta_registro = ruta_ejecucion / "Resultados" / f"{tipo_origen}_{id_origen}" / "resultados.json"
        if not ruta_registro.is_file():
            raise FileNotFoundError(f"No existe el registro de origen: {ruta_registro}")

        registro = RegistroEjecucionExperimento.model_validate_json(
            ruta_registro.read_text(encoding="utf-8")
        )
        if registro.id_experimento != id_origen:
            raise ValueError("El registro no corresponde al productor solicitado")
        if registro.estado not in ("exitoso", "con_fallos"):
            raise ValueError(
                f"No se pueden importar artefactos de un experimento "
                f"con estado '{registro.estado}'"
            )
        if registro.resultados is None or registro.resultados.type != tipo_origen:
            raise ValueError("El resultado de origen no coincide con el experimento")

        return registro, ruta_ejecucion.resolve()

    def _resolverRutaOrigen(self, ruta_guardada: Path, ruta_ejecucion: Path) -> Path:
        """Solo permite importar recursos de la carpeta de la ejecución previa."""
        if not ruta_guardada.is_absolute():
            raise ValueError(f"Ruta de artefacto no absoluta: {ruta_guardada}")

        # Una ejecución puede haberse movido de carpeta, siempre que sus rutas
        # originales estuvieran dentro de la raíz de la ejecución original.
        ruta_config = ruta_ejecucion / "parametros_pipeline.json"
        with ruta_config.open(encoding="utf-8") as fichero:
            ruta_anterior = json.load(fichero).get("ruta")
        if not isinstance(ruta_anterior, str):
            raise ValueError("No se encuentra la ruta original en la configuración")

        origen_original = Path(ruta_anterior).expanduser()
        if not origen_original.is_absolute():
            # No se puede localizar con garantías un run movido si su ruta
            # original estaba declarada de forma relativa.
            ruta_resuelta = ruta_guardada.resolve(strict=True)
        else:
            try:
                ruta_relativa = ruta_guardada.relative_to(origen_original)
            except ValueError as exc:
                raise ValueError(
                    f"La ruta del artefacto {ruta_guardada} está fuera "
                    "del directorio original de la ejecución"
                ) from exc
            ruta_resuelta = (ruta_ejecucion / ruta_relativa).resolve(strict=True)

        if not ruta_resuelta.is_relative_to(ruta_ejecucion):
            raise ValueError(
                f"Artefacto fuera del directorio de la ejecución de origen: {ruta_resuelta}"
            )
        return ruta_resuelta

    def ejecutar(self, contexto: ContextoExperimento) -> ResultadosImportarArtefactos:
        inicio = time.perf_counter()
        registro, ruta_ejecucion = self._cargarRegistroOrigen()
        assert registro.resultados is not None

        salida_dir = Path(contexto.directorio).resolve() / "artefactos_importados"
        salida_dir.mkdir(parents=True, exist_ok=False)

        artefactos: dict[str, Artefacto] = {}
        fallidos: dict[str, ErrorArtefacto] = {}

        for solicitud in self.parametros.artefactos_a_importar:
            clave_salida = solicitud.clave_salida
            try:
                origen_artefacto = registro.resultados.artefactos.get(solicitud.clave_origen)
                if origen_artefacto is None:
                    raise ValueError(
                        f"La salida '{solicitud.clave_origen}' no está disponible "
                        f"entre los artefactos correctos del experimento {registro.id_experimento}"
                    )
                if origen_artefacto.tipo != solicitud.tipo:
                    raise ValueError(
                        f"Tipo del artefacto '{solicitud.clave_origen}': "
                        f"'{origen_artefacto.tipo}', esperado '{solicitud.tipo}'"
                    )

                origen = self._resolverRutaOrigen(Path(origen_artefacto.ruta), ruta_ejecucion)
                destino = salida_dir / (
                    clave_salida + origen.suffix if origen.is_file() else clave_salida
                )

                # Si el productor guardó el SHA-256 al generar el artefacto,
                # verificar también que la fuente no haya cambiado.
                # No se solicita ningún hash en la configuración del importador.
                metadata = dict(origen_artefacto.metadata)
                hash_registrado = metadata.get("sha256")
                procedencia_anterior = metadata.pop("framework_importacion", None)
                algoritmo_hash = (
                    procedencia_anterior.get("algoritmo_hash")
                    if isinstance(procedencia_anterior, dict)
                    and procedencia_anterior.get("sha256") == hash_registrado
                    else None
                )
                sha256 = copiarRecursoVerificado(
                    origen,
                    destino,
                    hash_esperado=(
                        hash_registrado if isinstance(hash_registrado, str) else None
                    ),
                    algoritmo_hash=algoritmo_hash if isinstance(algoritmo_hash, str) else None,
                )

                # Conservar la cadena de procedencia si ya era una importación.
                if procedencia_anterior is not None:
                    metadata["framework_importacion_anterior"] = procedencia_anterior
                metadata["framework_importacion"] = {
                    "ruta_run_origen": str(ruta_ejecucion),
                    "id_experimento_origen": registro.id_experimento,
                    "clave_origen": solicitud.clave_origen,
                    "sha256": sha256,
                    "algoritmo_hash": "sha256_recurso_v2",
                    "modo": "copia",
                }
                metadata["sha256"] = sha256
                artefactos[clave_salida] = Artefacto(
                    tipo=solicitud.tipo,
                    ruta=destino,
                    metadata=metadata,
                )
                print(f"[Importación] '{solicitud.clave_origen}' -> '{clave_salida}' OK")

            except (OSError, ValueError, TypeError) as exc:
                fallidos[clave_salida] = ErrorArtefacto(
                    tipo=solicitud.tipo,
                    error=f"{type(exc).__name__}: {exc}",
                )
                print(f"[Importación] '{clave_salida}' fallido: {exc}")

        return ResultadosImportarArtefactos(
            duracion=time.perf_counter() - inicio,
            artefactos=artefactos,
            artefactos_fallidos=fallidos,
        )
