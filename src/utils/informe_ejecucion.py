"""
Created on 24/11/2026
@author: Eric Medina

Generación de un informe legible del pipeline a partir de sus registros.

Este módulo no modifica los estados ni publica artefactos. Solo presenta
información ya obtenida por el motor. El informe puede ser parcial si hubo
un error de infraestructura.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path

from models.mod_pipeline import ParametrosPipeline
from models.mod_reproducibilidad import InformacionRun
from models.mod_resultados import RegistroEjecucionExperimento


def _texto(valor: object) -> str:
    """Evita que contenido dinámico rompa una tabla Markdown."""
    return str(valor).replace("|", "\\|").replace("\r", " ").replace("\n", " ").replace("`", "'")


def _codigo(valor: object) -> str:
    return f"`{_texto(valor)}`"


def _duracion(segundos: float) -> str:
    if segundos < 60:
        return f"{segundos:.2f} s"
    if segundos < 3600:
        minutos, resto = divmod(segundos, 60)
        return f"{int(minutos)} min {resto:.1f} s"
    horas, resto = divmod(segundos, 3600)
    minutos, seg = divmod(resto, 60)
    return f"{int(horas)} h {int(minutos)} min {seg:.1f} s"


def _rutaLegible(ruta: Path, raiz: Path) -> str:
    """Muestra una ruta relativa a la ejecución cuando el artefacto está bajo su raíz."""
    try:
        return str(ruta.relative_to(raiz))
    except ValueError:
        return str(ruta)


def generarInformeEjecucion(
    *,
    parametros: ParametrosPipeline,
    orden: list[int],
    registros: list[RegistroEjecucionExperimento],
    duraciones: dict[int, float],
    inicio_utc: datetime,
    fin_utc: datetime,
    duracion_total: float,
    reproducibilidad: InformacionRun | None = None,
    interrupcion: Exception | None = None,
    etapa_interrupcion: str | None = None,
) -> str:
    """Genera el Markdown final o parcial sin escribir archivos.

    Las duraciones por paso incluyen preparación, validación y guardado,
    mientras que la duración declarada en cada resultado es independiente.
    El informe puede describir artefactos de resultados fallidos conservados para diagnóstico.
    """
    cuentas = Counter(registro.estado for registro in registros)
    todos = len(orden)
    completados = len(registros)
    registrados_por_id = {registro.id_experimento: registro for registro in registros}
    pendientes = [exp_id for exp_id in orden if exp_id not in registrados_por_id]
    incidencias = sum(
        cuentas[estado] for estado in ("con_fallos", "fallido", "bloqueado", "cancelado")
    )
    estado_pipeline = (
        "INTERRUMPIDO" if interrupcion is not None
        else "FINALIZADO CON INCIDENCIAS" if incidencias else "FINALIZADO CORRECTAMENTE"
    )
    raiz = Path(parametros.ruta).expanduser().resolve()
    lineas: list[str] = [
        f"# Informe final de ejecución — Pipeline {parametros.id}",
        "",
        f"**Estado general:** {estado_pipeline}",
        "",
        "## 1. Resumen de la ejecución",
        "",
        f"- **ID del pipeline:** {parametros.id}",
        f"- **Política de resultados:** {_codigo(parametros.politica_resultados)}",
        f"- **Inicio (UTC):** {_codigo(inicio_utc.isoformat())}",
        f"- **Final (UTC):** {_codigo(fin_utc.isoformat())}",
        f"- **Duración total medida:** {_duracion(duracion_total)}",
        f"- **Experimentos planificados:** {todos}",
        f"- **Experimentos con registro final:** {completados}",
        f"- **Semilla global:** {parametros.global_seed}",
        f"- **Directorio de ejecución:** {_codigo(raiz)}",
        "",
        "| Estado | Cantidad |",
        "| --- | ---: |",
        f"| Exitoso | {cuentas['exitoso']} |",
        f"| Con fallos parciales | {cuentas['con_fallos']} |",
        f"| Fallido | {cuentas['fallido']} |",
        f"| Bloqueado | {cuentas['bloqueado']} |",
        f"| Cancelado | {cuentas['cancelado']} |",
    ]

    decisiones = getattr(parametros, "decisiones_vinculadas", [])
    if decisiones:
        lineas += ["", f"**Decisiones vinculadas:** {', '.join(map(_codigo, decisiones))}"]

    if interrupcion is not None:
        lineas += [
            "",
            "### Interrupción de infraestructura",
            "",
            "> El pipeline no finalizó normalmente. La excepción original se propagó; "
            "este informe contiene únicamente los registros que se habían generado.",
            "",
            f"- **Etapa:** {_texto(etapa_interrupcion or 'No identificada')}",
            f"- **Tipo de excepción:** {_codigo(type(interrupcion).__name__)}",
            f"- **Motivo:** {_texto(interrupcion)}",
        ]
        if pendientes:
            lineas += [
                "- **Sin registro final:** " + ", ".join(map(_codigo, pendientes)),
                "",
                "La ausencia de registro no permite determinar si estos experimentos "
                "llegaron a iniciarse. No se contabilizan como bloqueados ni cancelados.",
            ]

    lineas += [
        "",
        "## 2. Entorno y trazabilidad",
        "",
        f"- **Dataset configurado:** {_codigo(parametros.ruta_dataset)}",
    ]
    if reproducibilidad is not None:
        lineas += [
            f"- **SHA-256 del dataset:** {_codigo(reproducibilidad.hash_dataset)}",
            f"- **Archivos en el manifiesto:** "
            f"{len(reproducibilidad.manifest_dataset.get('files', []))}",
            f"- **Versión de Python:** {_codigo(reproducibilidad.version_python)}",
            f"- **Ejecutable Python:** {_codigo(reproducibilidad.ejecutable_python)}",
            f"- **Commit Git:** {_codigo(reproducibilidad.version_git or 'no disponible')}",
            f"- **Cambios locales en Git:** {_codigo(reproducibilidad.git_dirty)}",
            f"- **GPU:** {_texto(reproducibilidad.equipo.gpu or 'no disponible')}",
            f"- **CUDA:** {_texto(reproducibilidad.equipo.cuda or 'no disponible')}",
        ]
    else:
        lineas += ["- **Información de reproducibilidad:** no disponible en esta ejecución."]
    lineas += [
        "",
        "**Archivos de referencia (si llegaron a generarse):**",
        "",
        "- `parametros_pipeline.json`: configuración completa.",
        "- `orden_ejecucion.json`: orden utilizado.",
        "- `reproducibilidad.json`: entorno y manifiesto del dataset.",
        "- `requirements-freeze.txt`: paquetes instalados.",
        "- `Resultados/<tipo>_<id>/resultados.json`: registro de cada experimento.",
        "",
        "## 3. Orden y estados de los experimentos",
        "",
        "| Posición | ID | Tipo | Estado | Duración del paso |",
        "| ---: | ---: | --- | --- | ---: |",
    ]
    for posicion, exp_id in enumerate(orden, 1):
        config = parametros.experimentos[exp_id]
        registro = registrados_por_id.get(exp_id)
        estado = registro.estado if registro is not None else "sin registro"
        tiempo = _duracion(duraciones[exp_id]) if exp_id in duraciones else "—"
        lineas.append(
            f"| {posicion} | {exp_id} | {_texto(config.type)} | "
            f"{_texto(estado)} | {tiempo} |"
        )

    lineas += ["", "## 4. Detalle de los experimentos", ""]
    for posicion, exp_id in enumerate(orden, 1):
        config = parametros.experimentos[exp_id]
        registro = registrados_por_id.get(exp_id)
        lineas.extend([
            f"### {posicion}. Experimento {exp_id} — {_texto(config.type)}",
            "",
        ])
        if registro is None:
            lineas += [
                "**Estado:** sin registro final (la ejecución se interrumpió antes de "
                "completar o guardar este paso).",
                "",
            ]
            continue
        lineas.append(f"- **Estado:** {_codigo(registro.estado)}")
        if exp_id in duraciones:
            lineas.append(f"- **Duración del paso:** {_duracion(duraciones[exp_id])}")
        if registro.resultados is not None:
            lineas.append(
                f"- **Duración declarada por el experimento:** "
                f"{_duracion(registro.resultados.duracion)}"
            )
        lineas.append(
            f"- **Registro:** {_codigo(f'Resultados/{config.type}_{exp_id}/resultados.json')}"
        )
        if config.dependencias:
            dependencias: list[str] = []
            for dependencia in config.dependencias:
                if not dependencia.artefactos:
                    dependencias.append(
                        f"{dependencia.id_experimento} (ejecución exitosa requerida)"
                    )
                else:
                    claves = ", ".join(
                        f"{ref.clave} → {ref.entrada or ref.clave}"
                        for ref in dependencia.artefactos
                    )
                    dependencias.append(f"{dependencia.id_experimento} ({claves})")
            lineas.append(f"- **Dependencias:** {_texto('; '.join(dependencias))}")
        else:
            lineas.append("- **Dependencias:** ninguna")

        if registro.error is not None:
            lineas.append(
                f"- **Error de ejecución:** {_codigo(registro.error.tipo)} — "
                f"{_texto(registro.error.mensaje)}"
            )
        if registro.estado == "bloqueado":
            lineas.append("- **Observación:** no ejecutado debido a dependencias o bloqueos previos.")
        elif registro.estado == "cancelado":
            lineas.append("- **Observación:** no ejecutado por la política de resultados.")

        resultados = registro.resultados
        if resultados is not None:
            artefactos = resultados.artefactos
            errores = resultados.artefactos_fallidos
            if registro.estado == "fallido":
                lineas.append(
                    "- **Artefactos declarados en el resultado inválido:** "
                    "no publicados ni disponibles para consumidores."
                )
            else:
                lineas.append(f"- **Artefactos publicados:** {len(artefactos)}")
            for clave, artefacto in artefactos.items():
                ruta = _rutaLegible(Path(artefacto.ruta), raiz)
                lineas.append(
                    f"  - {_codigo(clave)} [{_texto(artefacto.tipo)}] → {_codigo(ruta)}"
                )
            if errores:
                lineas.append(f"- **Artefactos fallidos declarados:** {len(errores)}")
                for clave, error in errores.items():
                    lineas.append(
                        f"  - {_codigo(clave)} [{_texto(error.tipo)}]: "
                        f"{_texto(error.error or 'sin detalle')}"
                    )
        lineas.append("")

    lineas += ["## 5. Incidencias y conclusión", ""]
    if interrupcion is not None:
        lineas.append(
            "**La ejecución quedó interrumpida por un error de infraestructura.** "
            "Consulta el apartado 1 y los registros disponibles."
        )
    elif incidencias:
        lineas.append(
            "**El pipeline llegó al final del orden, pero hubo incidencias.** "
            "Las salidas de experimentos fallidos no se publicaron; "
            "las de resultados parciales siguieron la política configurada."
        )
    else:
        lineas.append("**Todos los experimentos terminaron correctamente.**")
    lineas += [
        "",
        "Este informe es un resumen para consulta. Los registros individuales, "
        "la configuración y el manifiesto son las fuentes detalladas de la ejecución.",
        "",
    ]
    return "\n".join(lineas)
