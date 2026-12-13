"""
Created on 11/12/2026
@author: Eric Medina

Poblaciones, soporte y remuestreo por paciente sobre predicciones ya calculadas.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json

import numpy as np

from models.mod_experimentos import BootstrapEvaluacion
from src.utils.utils_evaluacion import MIN_PACIENTES_ORIENTATIVO, calcularMetricas, calcularMetricasRegresion

AGREGADA = "paciente_agregado"
PONDERADA = "imagen_ponderada_paciente"
PREDICCIONES_PACIENTE = "predicciones_paciente"
MIN_REPLICAS_VALIDAS = 20
FRACCION_VALIDAS = 0.90


@dataclass(frozen=True)
class PoblacionEvaluacion:
    pacientes: np.ndarray
    reales: np.ndarray
    predicciones: dict[str, np.ndarray]
    imagenes: np.ndarray
    probabilidades: dict[str, np.ndarray] | None = None
    pesos: np.ndarray | None = None

    def calcular(self, vocabulario: tuple[str, ...], metricas: tuple[str, ...],
                 indices: np.ndarray | None = None) -> dict:
        filas = slice(None) if indices is None else indices
        reales = self.reales[filas]
        pesos = None if self.pesos is None else self.pesos[filas]
        if self.probabilidades is None:
            return {nombre: calcularMetricasRegresion(reales, valores[filas], metricas, pesos=pesos)
                    for nombre, valores in self.predicciones.items()}
        return {
            nombre: calcularMetricas(reales, valores[filas], self.probabilidades[nombre][filas],
                                     vocabulario, metricas, pesos=pesos, guardar_curvas=indices is None)
            for nombre, valores in self.predicciones.items()
        }


def prepararPoblaciones(
    modalidades: tuple[str, ...], pacientes: np.ndarray, reales: np.ndarray,
    predicciones: dict[str, np.ndarray], probabilidades: dict[str, np.ndarray] | None = None,
    decidir: dict[str, Callable[[np.ndarray], np.ndarray]] | None = None,
) -> tuple[dict[str, PoblacionEvaluacion], dict]:
    """Agrupa solo filas elegibles y exige una etiqueta idéntica en cada grupo."""
    unicos, primeras, inverso, cantidades = np.unique(
        pacientes, return_index=True, return_inverse=True, return_counts=True,
    )
    poblaciones, coberturas = {}, {}
    imagen = np.ones(len(reales), dtype=np.int64)
    for modalidad in modalidades:
        exclusiones = []
        if modalidad == AGREGADA:
            coherentes = np.ones(len(unicos), dtype=bool)
            coherentes[inverso[reales != reales[primeras][inverso]]] = False
            motivo = ("edad_sin_objetivo_unico" if probabilidades is None else "etiquetas_no_univocas")
            exclusiones = [{"id_paciente": str(p), "imagenes": int(n), "motivo": motivo}
                           for p, n in zip(unicos[~coherentes], cantidades[~coherentes], strict=True)]

            def agregar(valores):
                # Cada columna se agrega en el orden de las columnas del modelo.
                suma = np.zeros((len(unicos), *valores.shape[1:]), dtype=float)
                np.add.at(suma, inverso, valores)
                divisores = cantidades if valores.ndim == 1 else cantidades[:, None]
                return (suma / divisores)[coherentes]

            probs = None if probabilidades is None else {m: agregar(p) for m, p in probabilidades.items()}
            if probs is None:
                pred = {m: agregar(p) for m, p in predicciones.items()}
            else:
                pred = {m: decidir[m](p) if decidir else p.argmax(axis=1) for m, p in probs.items()}
            poblacion = PoblacionEvaluacion(
                unicos[coherentes], reales[primeras[coherentes]], pred, cantidades[coherentes], probs,
            )
        else:
            pesos = 1.0 / cantidades[inverso] if modalidad == PONDERADA else None
            poblacion = PoblacionEvaluacion(pacientes, reales, predicciones, imagen, probabilidades, pesos)
        poblaciones[modalidad] = poblacion
        coberturas[modalidad] = {
            "estado": "estimable" if len(poblacion.reales) else "no_aplicable",
            "unidad": "paciente" if modalidad == AGREGADA else "imagen",
            "ponderacion": "inversa_de_imagenes_elegibles_del_paciente" if modalidad == PONDERADA else "uniforme",
            "imagenes_elegibles_antes_agregacion": len(reales), "pacientes_elegibles_antes_agregacion": len(unicos),
            "imagenes_utilizadas": int(poblacion.imagenes.sum()),
            "pacientes_evaluados": int(np.unique(poblacion.pacientes).size),
            "unidades_evaluadas": len(poblacion.reales),
            "peso_total": float(poblacion.pesos.sum()) if poblacion.pesos is not None else len(poblacion.reales),
            "exclusiones_adicionales": exclusiones,
        }
        if modalidad == AGREGADA:
            coberturas[modalidad]["agregacion"] = "media_probabilidades_finales" if probabilidades is not None else "media_predicciones"
        if not len(poblacion.reales):
            coberturas[modalidad]["motivo"] = "Ningún paciente conserva una etiqueta objetivo única."
    return poblaciones, coberturas


def arraysPacientes(
    poblacion: PoblacionEvaluacion, vocabulario: list | tuple, reglas: dict, cobertura: dict,
) -> dict[str, np.ndarray]:
    arrays = {
        "version_formato": np.asarray(1), "modalidad": np.asarray(AGREGADA),
        "id_paciente": poblacion.pacientes.astype(str), "numero_imagenes": poblacion.imagenes,
        "nombres_modelos": np.asarray(list(poblacion.predicciones)),
        "predicciones": np.stack(list(poblacion.predicciones.values())),
        "reglas_decision_json": np.asarray(json.dumps(reglas, ensure_ascii=False, allow_nan=False)),
        "agregacion": np.asarray(cobertura["agregacion"]), "estado": np.asarray(cobertura["estado"]),
    }
    if poblacion.probabilidades is not None:
        clases = np.asarray(vocabulario)
        arrays.update(
            vocabulario=clases, indices_etiquetas_reales=poblacion.reales, etiquetas_reales=clases[poblacion.reales],
            probabilidades_finales=np.stack(list(poblacion.probabilidades.values())),
        )
    else:
        arrays["valores_reales"] = poblacion.reales
    return arrays


def _recuento(poblacion: PoblacionEvaluacion, mascara: np.ndarray) -> dict:
    pesos = poblacion.pesos
    return {
        "unidades": int(mascara.sum()), "imagenes": int(poblacion.imagenes[mascara].sum()),
        "pacientes": int(np.unique(poblacion.pacientes[mascara]).size),
        "peso": float(pesos[mascara].sum()) if pesos is not None else int(mascara.sum()),
    }


def soporteClasificacion(poblacion: PoblacionEvaluacion, vocabulario: tuple[str, ...]) -> dict:
    soporte = {}
    for i, clase in enumerate(vocabulario):
        positivos = poblacion.reales == i
        reales, negativos = _recuento(poblacion, positivos), _recuento(poblacion, ~positivos)
        modelos = {}
        for nombre, pred in poblacion.predicciones.items():
            es_predicha = pred == i
            scores = poblacion.probabilidades[nombre][:, i]
            modelos[nombre] = {
                "positivos_predichos": _recuento(poblacion, es_predicha),
                "negativos_predichos": _recuento(poblacion, ~es_predicha),
                "puntuaciones_constantes": bool(len(scores) and np.all(scores == scores[0])),
            }
        total = len(positivos)
        peso = reales["peso"] + negativos["peso"]
        soporte[clase] = {
            "positivos_reales": reales, "negativos_reales": negativos,
            "prevalencia_observada": reales["unidades"] / total if total else None,
            "prevalencia_ponderada": reales["peso"] / peso if poblacion.pesos is not None and peso else None,
            "predictores": modelos,
        }
    return soporte


def anotarMetricas(por_modelo: dict, soporte: dict) -> None:
    for nombre, metricas in por_modelo.items():
        for metrica, dato in metricas.items():
            clases = dato.get("por_clase")
            if metrica == "balanced_accuracy":
                clases = dict.fromkeys(soporte, dato["valor"])
            if clases is None:
                continue
            triviales, reducidas = {}, {}
            for clase in clases:
                info = soporte[clase]
                positivos, negativos = (info[k]["pacientes"] for k in ("positivos_reales", "negativos_reales"))
                modelo = info["predictores"][nombre]
                predichos = modelo["positivos_predichos"]["pacientes"]
                avisos = []
                if positivos < MIN_PACIENTES_ORIENTATIVO:
                    avisos.append(f"{positivos} pacientes positivos reales")
                if negativos < MIN_PACIENTES_ORIENTATIVO:
                    avisos.append(f"{negativos} pacientes negativos reales")
                if not predichos:
                    avisos.append("sin predicciones positivas")
                if avisos:
                    reducidas[clase] = avisos
                if clases[clase] is None:
                    continue
                if metrica == "especificidad" and not predichos:
                    triviales[clase] = "Especificidad de 1 sin predicciones positivas. Consultar recall y soporte."
                elif metrica == "vpn" and not positivos:
                    triviales[clase] = "VPN de 1 sin positivos reales. El resultado tiene evidencia limitada."
                elif metrica in ("auroc", "auprc", "average_precision") and modelo["puntuaciones_constantes"]:
                    triviales[clase] = "Puntuaciones constantes. Consultar la prevalencia y Average Precision."
            if reducidas:
                dato["advertencias_soporte"] = reducidas
            if triviales:
                dato["advertencias_resultado_trivial"] = triviales
            if "macro" in dato or metrica == "balanced_accuracy":
                indefinidas = list(dato.get("motivos_indefinicion", {}))
                dato["composicion_macro"] = {
                    "total_clases": len(clases),
                    "clases_que_contribuyen": list(clases) if not indefinidas else [],
                    "clases_estimables": [c for c in clases if c not in indefinidas],
                    "clases_indefinidas": indefinidas,
                    "clases_triviales": list(triviales), "clases_soporte_reducido": list(reducidas),
                }


def _escalares(resultado: dict) -> dict:
    if "convencion" in resultado:
        # El MCC convencional se conserva como estimación puntual, pero su cociente no está definido.
        return {"valor": None}
    return {
        **{clave: resultado[clave] for clave in ("valor", "macro") if clave in resultado},
        **{("por_clase", c): valor for c, valor in resultado.get("por_clase", {}).items()},
    }


def _motivoIntervalo(pacientes: int, soporte: dict, metrica: str, componente: str | tuple) -> str | None:
    if pacientes < 2:
        return "Se requieren al menos dos pacientes."
    clases = [componente[1]] if isinstance(componente, tuple) else (
        list(soporte) if componente == "macro" or metrica in ("balanced_accuracy", "mcc") else []
    )
    if any(soporte[c][grupo]["pacientes"] < 2 for c in clases for grupo in ("positivos_reales", "negativos_reales")):
        return "Se requieren al menos dos pacientes positivos y dos negativos por cada clase del componente."
    return None


def _agregarIntervalo(contenedor: dict, nombre: str, componente: str | tuple, intervalo: dict) -> None:
    destino = contenedor.setdefault(nombre, {})
    if isinstance(componente, tuple):
        destino.setdefault("por_clase", {})[componente[1]] = intervalo
    else:
        destino[componente] = intervalo


def indicesBootstrap(pacientes: np.ndarray, numero: int, semilla: int):
    """Cada aparición de un paciente concatena todas sus filas, incluidos los repetidos."""
    _, grupos, cuentas = np.unique(pacientes, return_inverse=True, return_counts=True)
    filas = np.split(np.argsort(grupos, kind="stable"), np.cumsum(cuentas)[:-1])
    rng = np.random.default_rng(semilla)
    for _ in range(numero):
        elegidos = rng.integers(len(filas), size=len(filas))
        yield np.concatenate([filas[i] for i in elegidos])


def bootstrapEvaluacion(
    poblacion: PoblacionEvaluacion, vocabulario: tuple[str, ...], por_modelo: dict, soporte: dict,
    opciones: BootstrapEvaluacion, semilla: int, incompatibles: dict[str, str],
) -> dict:
    pacientes = len(np.unique(poblacion.pacientes))
    n = opciones.numero_remuestreos
    metricas = tuple(m for m in por_modelo["modelo"] if m != "matriz_confusion")
    series, puntuales = {}, {}
    for nombre, resultados in por_modelo.items():
        for metrica in metricas:
            for componente, valor in _escalares(resultados[metrica]).items():
                llave = (nombre, metrica, componente)
                series[llave] = np.full(n, np.nan)
                puntuales[llave] = valor
    realizados = n if pacientes >= 2 and series else 0
    for i, filas in enumerate(indicesBootstrap(poblacion.pacientes, realizados, semilla)):
        resultados = poblacion.calcular(vocabulario, metricas, filas)
        for nombre, valores in resultados.items():
            for metrica, resultado in valores.items():
                for componente, valor in _escalares(resultado).items():
                    if valor is not None:
                        series[nombre, metrica, componente][i] = valor

    alpha = (1 - opciones.nivel_confianza) / 2

    def intervalo(valores, puntual, motivo):
        validas = valores[:realizados][np.isfinite(valores[:realizados])]
        cantidad = len(validas)
        motivo = motivo or ("Resultado puntual indefinido." if puntual is None else None)
        if motivo is None and (cantidad < MIN_REPLICAS_VALIDAS or cantidad / n < FRACCION_VALIDAS):
            motivo = "Número o proporción insuficiente de remuestreos definidos."
        return {
            "estimacion": puntual,
            "limites": None if motivo else np.quantile(validas, [alpha, 1 - alpha]).tolist(),
            "validos": cantidad, "indefinidos": realizados - cantidad,
            "proporcion_valida": cantidad / realizados if realizados else None,
            "motivo_no_disponible": motivo,
        }

    salida = {
        "configuracion": {
            "semilla": semilla, "unidad_remuestreo": "paciente", "metodo": "percentiles",
            "nivel_confianza": opciones.nivel_confianza, "solicitados": n, "realizados": realizados,
            "minimo_validos": MIN_REPLICAS_VALIDAS, "proporcion_minima_valida": FRACCION_VALIDAS,
        },
        "intervalos": {}, "comparaciones_apareadas": {},
        "comparaciones_incompatibles": incompatibles if opciones.comparar_baselines else {},
    }
    for (nombre, metrica, componente), replica in series.items():
        llave = nombre, metrica, componente
        puntual = puntuales[llave]
        motivo = _motivoIntervalo(pacientes, soporte, metrica, componente)
        _agregarIntervalo(salida["intervalos"].setdefault(metrica, {}), nombre, componente,
                          intervalo(replica, puntual, motivo))
        if opciones.comparar_baselines and nombre != "modelo" and nombre not in incompatibles:
            principal = ("modelo", metrica, componente)
            diferencia = None if puntual is None or puntuales[principal] is None else puntuales[principal] - puntual
            _agregarIntervalo(salida["comparaciones_apareadas"].setdefault(metrica, {}), nombre, componente,
                              intervalo(series[principal] - replica, diferencia, motivo))
    return salida


def evaluarModalidades(
    poblaciones: dict[str, PoblacionEvaluacion], coberturas: dict, vocabulario: tuple[str, ...],
    metricas: tuple[str, ...], bootstrap: BootstrapEvaluacion | None, semilla: int,
    incompatibles: dict[str, str] | None = None,
) -> tuple[dict, dict]:
    resultados, informes = {}, {}
    for modalidad, poblacion in poblaciones.items():
        soporte = soporteClasificacion(poblacion, vocabulario) if vocabulario else {}
        informes[modalidad] = {"cobertura": coberturas[modalidad], "soporte_por_clase": soporte}
        if not len(poblacion.reales):
            continue
        por_modelo = poblacion.calcular(vocabulario, metricas)
        if "matriz_confusion" in metricas:
            unidad = {AGREGADA: "pacientes", PONDERADA: "peso_equivalente_a_pacientes"}.get(modalidad, "imagenes")
            for datos in por_modelo.values():
                datos["matriz_confusion"]["unidad_absoluta"] = unidad
        anotarMetricas(por_modelo, soporte)
        resultados[modalidad] = {
            metrica: {nombre: r[metrica] for nombre, r in por_modelo.items()} for metrica in metricas
        }
        if bootstrap is not None and bootstrap.activar:
            informes[modalidad]["bootstrap"] = bootstrapEvaluacion(
                poblacion, vocabulario, por_modelo, soporte, bootstrap, semilla, incompatibles or {},
            )
    return resultados, informes


def documentoModalidades(metrica: str, resultados: dict, informes: dict) -> dict:
    modalidades = {}
    for modalidad, informe in informes.items():
        entrada = {"estado": informe["cobertura"]["estado"], "referencia_soporte": "resumen_evaluacion.json"}
        if modalidad in resultados:
            entrada["resultados"] = resultados[modalidad][metrica]
        else:
            entrada["motivo"] = informe["cobertura"]["motivo"]
        if datos := informe.get("bootstrap"):
            for clave in ("intervalos", "comparaciones_apareadas"):
                if metrica in datos[clave]:
                    entrada[clave] = datos[clave][metrica]
        modalidades[modalidad] = entrada
    return modalidades

