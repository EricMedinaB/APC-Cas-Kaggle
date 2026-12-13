"""
Created on 24/11/2026
@author: Eric Medina

Punto de entrada: configuración JSON + opciones de ejecución por consola.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.pipeline import Pipeline
from src.utils.preparacion_pipeline import (
    cargarParametrosPipeline,
    prepararParametrosPipeline,
    validarPreparacionPipeline,
)


def _interpretarOrden(valores: list[str]) -> list[int]:
    """Acepta --orden 2,1,3 y --orden 2 1 3."""
    partes = [pieza.strip() for valor in valores for pieza in valor.split(",")]
    if not partes or any(not pieza or not pieza.isdecimal() for pieza in partes):
        raise ValueError("--orden requiere IDs enteros separados por comas o espacios")
    return [int(pieza) for pieza in partes]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validar o ejecutar una configuración de experimentos."
    )
    parser.add_argument("--config", type=Path, required=True, help="JSON de ParametrosPipeline")
    parser.add_argument("--salida", type=Path, help="Carpeta de la ejecución (prioridad sobre el JSON)")
    parser.add_argument("--check", action="store_true", help="Validar sin ejecutar ni crear archivos")
    parser.add_argument(
        "--orden", nargs="+", metavar="ID",
        help="Orden alternativo: --orden 2,1,3 o --orden 2 1 3",
    )
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        if exc.code == 2:
            return 1
        raise

    try:
        print("\n" + "=" * 78)
        print("  PREPARACIÓN DEL PIPELINE")
        print("=" * 78, flush=True)
        print(f"    [CONFIG    ] {args.config.expanduser().resolve()}", flush=True)
        parametros = cargarParametrosPipeline(args.config)
        print("    [OK        ] JSON y modelos Pydantic válidos.", flush=True)

        parametros = prepararParametrosPipeline(parametros, args.config, args.salida)
        print(f"    [SALIDA    ] {parametros.ruta}", flush=True)
        validarPreparacionPipeline(parametros)

        orden = _interpretarOrden(args.orden) if args.orden is not None else None
        pipeline = Pipeline(
            parametros, solo_validacion=args.check, orden_inicial=orden
        )

        if args.check:
            pipeline.comprobarConfiguracion()
            print("\n[OK] Configuración válida. No se ha ejecutado el pipeline.", flush=True)
            return 0

        resultados = pipeline.ejecutarPipeline()
        return 2 if any(registro.estado != "exitoso" for registro in resultados.resultados_experimentos) else 0

    except Exception as exc:
        print(f"\n[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
