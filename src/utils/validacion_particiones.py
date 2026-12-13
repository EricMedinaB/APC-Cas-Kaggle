"""
Created on 23/11/2026
@author: Eric Medina

Validaciones reutilizables de particiones y folds.

Formato de las tablas:
    particiones: id_imagen (o ruta_imagen), id_paciente, particion
    folds:       tarea, id_paciente, fold_validacion

Las comprobaciones no modifican los DataFrames ni dependen del Pipeline.
Las violaciones críticas lanzan ErrorIntegridadParticiones (ValueError).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

from models.modelos import DIAGNOSTICOS_AUSENTES, MARCADORES_AUSENCIA


class ErrorIntegridadParticiones(ValueError):
    """El conjunto de particiones incumple una condición de integridad."""


def _comprobarColumnas(df: pd.DataFrame, columnas: Iterable[str], tabla: str) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"'{tabla}' debe ser un DataFrame de pandas")
    if df.columns.duplicated().any():
        raise ErrorIntegridadParticiones(f"'{tabla}' contiene nombres de columna duplicados")
    faltantes = set(columnas) - set(df.columns)
    if faltantes:
        raise ErrorIntegridadParticiones(
            f"'{tabla}' carece de las columnas obligatorias: {sorted(faltantes)}"
        )
    if df.empty:
        raise ErrorIntegridadParticiones(f"'{tabla}' está vacío")


def _identificadores(df: pd.DataFrame, columna: str, tabla: str) -> pd.Series:
    valores = df[columna].astype("string").str.strip()
    invalidos = valores.isna() | valores.eq("")
    if invalidos.any():
        filas = df.index[invalidos.fillna(True)].tolist()[:8]
        raise ErrorIntegridadParticiones(
            f"'{tabla}.{columna}' contiene identificadores nulos o vacíos en filas {filas}"
        )
    return valores


def validarIdentificadores(particiones: pd.DataFrame) -> None:
    """Exige una imagen por fila, un paciente por imagen y nombres válidos de partición."""
    _comprobarColumnas(
        particiones, ("id_paciente", "particion"), "particiones"
    )
    columna_imagen = "id_imagen" if "id_imagen" in particiones else "ruta_imagen"
    _comprobarColumnas(particiones, (columna_imagen,), "particiones")
    imagenes = _identificadores(particiones, columna_imagen, "particiones")
    _identificadores(particiones, "id_paciente", "particiones")
    conjuntos = _identificadores(particiones, "particion", "particiones")

    duplicadas = imagenes[imagenes.duplicated(keep=False)].unique().tolist()
    if duplicadas:
        raise ErrorIntegridadParticiones(
            f"Identificadores de imagen duplicados: {duplicadas[:8]}"
        )

    invalidas = conjuntos.loc[~conjuntos.str.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")].unique()
    if len(invalidas):
        raise ErrorIntegridadParticiones(
            f"Nombres de partición inválidos: {sorted(invalidas)}"
        )


def validarSeparacionPacientes(particiones: pd.DataFrame) -> None:
    """Impide que un paciente aparezca en más de una partición principal."""
    validarIdentificadores(particiones)
    tabla = pd.DataFrame({
        "paciente": _identificadores(particiones, "id_paciente", "particiones"),
        "particion": _identificadores(particiones, "particion", "particiones"),
    })
    cantidades = tabla.groupby("paciente")["particion"].nunique()
    compartidos = cantidades[cantidades > 1].index.tolist()
    if compartidos:
        raise ErrorIntegridadParticiones(
            "Pacientes presentes en varias particiones incompatibles: "
            f"{compartidos[:8]}"
        )


def validarConsistenciaEtiquetas(
    particiones: pd.DataFrame,
    columnas_etiqueta: Iterable[str],
) -> None:
    """Comprueba que cada paciente tenga una sola etiqueta conocida por columna.

    Los nulos y marcadores de ausencia se ignoran: la elegibilidad de una tarea se
    evalúa por separado. Un cambio de diagnóstico entre visitas requeriría
    adaptar esta regla clínica.
    """
    columnas = tuple(columnas_etiqueta)
    _comprobarColumnas(
        particiones, ("id_paciente", *columnas), "particiones"
    )
    pacientes = _identificadores(particiones, "id_paciente", "particiones")
    for columna in columnas:
        etiquetas = particiones[columna].astype("string").str.strip()
        etiquetas = etiquetas.mask(etiquetas.str.casefold().isin(MARCADORES_AUSENCIA | DIAGNOSTICOS_AUSENTES))
        tabla = pd.DataFrame({"paciente": pacientes, "etiqueta": etiquetas})
        valores = tabla.dropna(subset=["etiqueta"])
        cantidades = valores.groupby("paciente")["etiqueta"].nunique()
        inconsistentes = cantidades[cantidades > 1].index.tolist()
        if inconsistentes:
            raise ErrorIntegridadParticiones(
                f"Etiquetas contradictorias en '{columna}' para pacientes: "
                f"{inconsistentes[:8]}"
            )


def validarFolds(
    particiones: pd.DataFrame,
    folds: pd.DataFrame,
    *,
    particion_desarrollo: str = "trainval",
    columnas_etiqueta: Mapping[str, str] | None = None,
    pacientes_elegibles_por_tarea: Mapping[str, Iterable[str]] | None = None,
    valores_no_aplicables: Iterable[str] = ("no_aplicable", "desconocido"),
) -> None:
    """Valida la cobertura, grupos y numeración de los folds por tarea.

    Cada paciente elegible debe estar exactamente una vez como validación
    para cada tarea. En un fold, entrenar equivale a usar los demás folds.
    Si Diagnostico2 tiene pacientes no elegibles, indicar columnas_etiqueta
    o pacientes_elegibles_por_tarea para no exigirles un fold.
    """
    validarSeparacionPacientes(particiones)
    _comprobarColumnas(
        folds, ("tarea", "id_paciente", "fold_validacion"), "folds"
    )
    if columnas_etiqueta is not None and pacientes_elegibles_por_tarea is not None:
        raise ValueError(
            "Indica 'columnas_etiqueta' O 'pacientes_elegibles_por_tarea', no ambos"
        )
    tareas = _identificadores(folds, "tarea", "folds")
    tareas_presentes = set(tareas)
    tareas_esperadas = (
        set(columnas_etiqueta) if columnas_etiqueta is not None
        else set(pacientes_elegibles_por_tarea)
        if pacientes_elegibles_por_tarea is not None else None
    )
    if tareas_esperadas is not None and tareas_presentes != tareas_esperadas:
        raise ErrorIntegridadParticiones(
            "Las tareas declaradas y las presentes en los folds no coinciden. "
            f"Faltan: {sorted(tareas_esperadas - tareas_presentes)}. "
            f"Sobran: {sorted(tareas_presentes - tareas_esperadas)}"
        )
    pacientes = _identificadores(folds, "id_paciente", "folds")
    numeros = pd.to_numeric(folds["fold_validacion"], errors="coerce")
    if numeros.isna().any() or (numeros < 0).any() or (numeros % 1 != 0).any():
        raise ErrorIntegridadParticiones(
            "'fold_validacion' debe contener enteros no negativos"
        )
    tabla = pd.DataFrame({
        "tarea": tareas,
        "paciente": pacientes,
        "fold": numeros.astype("int64"),
    })
    repetidos = tabla.duplicated(subset=["tarea", "paciente"], keep=False)
    if repetidos.any():
        muestras = tabla.loc[repetidos, ["tarea", "paciente"]].head(8).to_dict("records")
        raise ErrorIntegridadParticiones(
            f"Pacientes repetidos en los folds de una tarea: {muestras}"
        )

    conjunto = _identificadores(particiones, "particion", "particiones")
    ids = _identificadores(particiones, "id_paciente", "particiones")
    desarrollo = particiones.loc[conjunto.eq(particion_desarrollo)].copy()
    desarrollo["id_paciente"] = ids[conjunto.eq(particion_desarrollo)]
    pacientes_desarrollo = set(desarrollo["id_paciente"])
    if not pacientes_desarrollo:
        raise ErrorIntegridadParticiones(
            f"No hay pacientes en la partición de desarrollo '{particion_desarrollo}'"
        )

    ignorar = MARCADORES_AUSENCIA | {str(valor).strip().casefold() for valor in valores_no_aplicables}
    for tarea, grupo in tabla.groupby("tarea"):
        if pacientes_elegibles_por_tarea is not None:
            if tarea not in pacientes_elegibles_por_tarea:
                raise ErrorIntegridadParticiones(
                    f"No se especificaron pacientes elegibles para la tarea '{tarea}'"
                )
            esperados = {str(paciente).strip() for paciente in pacientes_elegibles_por_tarea[str(tarea)]}
            fuera = esperados - pacientes_desarrollo
            if fuera:
                raise ErrorIntegridadParticiones(
                    f"La tarea '{tarea}' declara pacientes elegibles fuera de desarrollo: {sorted(fuera)[:8]}"
                )
        elif columnas_etiqueta is not None:
            if tarea not in columnas_etiqueta:
                raise ErrorIntegridadParticiones(
                    f"No hay columna de etiqueta configurada para la tarea '{tarea}'"
                )
            columna = columnas_etiqueta[str(tarea)]
            if columna not in desarrollo.columns:
                raise ErrorIntegridadParticiones(
                    f"Falta la columna de etiqueta '{columna}' para la tarea '{tarea}'"
                )
            etiquetas = desarrollo[columna].astype("string").str.strip()
            validas = etiquetas.notna() & etiquetas.ne("") & ~etiquetas.str.casefold().isin(ignorar)
            esperados = set(desarrollo.loc[validas.fillna(False), "id_paciente"])
        else:
            esperados = pacientes_desarrollo

        pacientes_fold = set(grupo["paciente"])
        faltantes = esperados - pacientes_fold
        sobrantes = pacientes_fold - esperados
        if faltantes or sobrantes:
            raise ErrorIntegridadParticiones(
                f"La tarea '{tarea}' tiene folds incompletos o pacientes no elegibles. "
                f"Faltan: {sorted(faltantes)[:8]}. Sobran: {sorted(sobrantes)[:8]}"
            )
        valores = set(grupo["fold"])
        if len(valores) < 2 or valores != set(range(len(valores))):
            raise ErrorIntegridadParticiones(
                f"La tarea '{tarea}' debe tener al menos 2 folds numerados "
                f"consecutivamente desde 0. Obtenidos: {sorted(valores)}"
            )


def validarDuplicadosExactos(
    particiones: pd.DataFrame,
    *,
    columna_hash: str = "sha256_imagen",
) -> None:
    """Detecta imágenes idénticas en particiones o pacientes distintos.

    Requiere hashes SHA-256 del CONTENIDO de las imágenes, calculados
    previamente; los hashes no se generan dentro de esta función.
    """
    validarSeparacionPacientes(particiones)
    _comprobarColumnas(particiones, (columna_hash,), "particiones")
    hashes = _identificadores(particiones, columna_hash, "particiones").str.lower()
    if not hashes.str.fullmatch(r"[0-9a-f]{64}").all():
        raise ErrorIntegridadParticiones(
            f"'{columna_hash}' debe contener hashes SHA-256 hexadecimales de 64 caracteres"
        )
    tabla = pd.DataFrame({
        "hash": hashes,
        "paciente": _identificadores(particiones, "id_paciente", "particiones"),
        "particion": _identificadores(particiones, "particion", "particiones"),
    })
    agrupados = tabla.groupby("hash").agg(
        pacientes=("paciente", "nunique"),
        particiones=("particion", "nunique"),
    )
    incompatibles = agrupados.loc[
        (agrupados["pacientes"] > 1) | (agrupados["particiones"] > 1)
    ].index.tolist()
    if incompatibles:
        raise ErrorIntegridadParticiones(
            "Imágenes con contenido idéntico en pacientes o particiones diferentes. "
            f"Hashes: {incompatibles[:5]}"
        )


def validarRutasImagenes(
    particiones: pd.DataFrame,
    ruta_dataset: Path | str,
    *,
    columna_ruta: str = "ruta_imagen",
) -> None:
    """Comprueba rutas relativas existentes sin permitir salir de la raíz del dataset."""
    _comprobarColumnas(particiones, (columna_ruta,), "particiones")
    base = Path(ruta_dataset).expanduser().resolve()
    if not base.is_dir():
        raise ErrorIntegridadParticiones(f"No existe el directorio del dataset: {base}")
    rutas = _identificadores(particiones, columna_ruta, "particiones")
    errores: list[str] = []
    for texto in rutas:
        relativa = Path(texto)
        if relativa.is_absolute():
            errores.append(f"Ruta absoluta no permitida: {texto}")
            continue
        absoluta = (base / relativa).resolve()
        if not absoluta.is_relative_to(base):
            errores.append(f"Ruta fuera del dataset: {texto}")
        elif not absoluta.is_file():
            errores.append(f"Imagen inexistente: {texto}")
        if len(errores) >= 8:
            break
    if errores:
        raise ErrorIntegridadParticiones("Rutas de imágenes inválidas: " + "; ".join(errores))


def resumirParticiones(particiones: pd.DataFrame) -> pd.DataFrame:
    """Devuelve una tabla con número de imágenes y pacientes por partición."""
    validarIdentificadores(particiones)
    tabla = particiones.assign(
        id_paciente=_identificadores(particiones, "id_paciente", "particiones"),
        particion=_identificadores(particiones, "particion", "particiones"),
    )
    return (
        tabla.groupby("particion", as_index=False)
        .agg(n_imagenes=("id_paciente", "size"), n_pacientes=("id_paciente", "nunique"))
        .sort_values("particion")
        .reset_index(drop=True)
    )


def validarIntegridadParticiones(
    particiones: pd.DataFrame,
    folds: pd.DataFrame | None = None,
    *,
    particion_desarrollo: str = "trainval",
    columnas_etiqueta: Mapping[str, str] | None = None,
    pacientes_elegibles_por_tarea: Mapping[str, Iterable[str]] | None = None,
    valores_no_aplicables: Iterable[str] = ("no_aplicable", "desconocido"),
    columna_hash: str | None = None,
    ruta_dataset: Path | str | None = None,
    columna_ruta: str = "ruta_imagen",
) -> dict[str, object]:
    """Ejecuta las comprobaciones elegidas y devuelve un resumen si todo es válido.

    Si alguna comprobación falla, lanza ErrorIntegridadParticiones.
    No modifica entradas ni guarda archivos. Los hashes/rutas solo se comprueban
    cuando se proporcionan explícitamente sus parámetros.
    """
    validarSeparacionPacientes(particiones)
    if columnas_etiqueta is not None:
        validarConsistenciaEtiquetas(particiones, columnas_etiqueta.values())
    if folds is not None:
        validarFolds(
            particiones,
            folds,
            particion_desarrollo=particion_desarrollo,
            columnas_etiqueta=columnas_etiqueta,
            pacientes_elegibles_por_tarea=pacientes_elegibles_por_tarea,
            valores_no_aplicables=valores_no_aplicables,
        )
    if columna_hash is not None:
        validarDuplicadosExactos(particiones, columna_hash=columna_hash)
    if ruta_dataset is not None:
        validarRutasImagenes(
            particiones, ruta_dataset, columna_ruta=columna_ruta
        )

    resumen = resumirParticiones(particiones)
    return {
        "valido": True,
        "n_imagenes": int(len(particiones)),
        "n_pacientes": int(particiones["id_paciente"].astype("string").str.strip().nunique()),
        "particiones": resumen.to_dict(orient="records"),
        "n_folds_por_tarea": (
            {str(tarea): int(grupo["fold_validacion"].nunique())
             for tarea, grupo in folds.groupby("tarea")}
            if folds is not None else {}
        ),
        "comprobacion_hashes": columna_hash is not None,
        "comprobacion_rutas": ruta_dataset is not None,
    }


def validarFoldsBRISC(
    train: list[dict], asignaciones: Mapping[str, int], hashes: Mapping[str, str], n_folds: int,
) -> dict[str, bool]:
    """Valida la CV por imagen y la separación de contenido exacto dentro de BRISC."""
    from collections import Counter, defaultdict

    from src.utils.utils_brisc import ESTRATOS, PATRON_HASH, estrato

    rutas = {fila["relative_path"] for fila in train}
    if (len(rutas) != len(train) or rutas != set(asignaciones)
            or any(f["split"] != "train" or not f["relative_path"].startswith("train/") for f in train)):
        raise ErrorIntegridadParticiones("Los folds deben cubrir exactamente las rutas únicas de train.")
    folds = set(range(n_folds))
    if set(asignaciones.values()) != folds or any(type(v) is not int for v in asignaciones.values()):
        raise ErrorIntegridadParticiones(f"Se requieren folds enteros numerados de 0 a {n_folds - 1}.")
    if set(r for r in hashes if r.startswith("train/")) != rutas:
        raise ErrorIntegridadParticiones("El inventario físico y las rutas de train difieren.")
    test = {r for r in hashes if r.startswith("test/")}
    if not test:
        raise ErrorIntegridadParticiones("No se pudo verificar ninguna imagen del test oficial.")
    for ruta in rutas | test:
        huella = hashes.get(ruta)
        if not isinstance(huella, str) or not PATRON_HASH.fullmatch(huella):
            raise ErrorIntegridadParticiones(f"No hay un SHA-256 físico válido para {ruta}.")
    huellas_test = {hashes[r] for r in test}
    por_hash = {}
    por_estrato = defaultdict(Counter)
    por_fold = Counter(asignaciones.values())
    for fila in train:
        ruta = fila["relative_path"]
        fold = asignaciones[ruta]
        huella = hashes[ruta]
        if huella in huellas_test:
            raise ErrorIntegridadParticiones(f"Existe contenido idéntico en train y test: {ruta}.")
        anterior = por_hash.setdefault(huella, ruta)
        if asignaciones[anterior] != fold:
            raise ErrorIntegridadParticiones(
                f"Archivos exactos en distintos folds: {anterior} y {ruta}. Revisa la auditoría."
            )
        por_estrato[estrato(fila)][fold] += 1
    if set(por_estrato) != set(ESTRATOS):
        raise ErrorIntegridadParticiones("El train debe contener los doce estratos de diagnóstico y plano.")
    for nombre, conteos in por_estrato.items():
        if set(conteos) != folds or max(conteos.values()) - min(conteos.values()) > 1:
            raise ErrorIntegridadParticiones(f"Distribución de folds incoherente para el estrato {nombre}.")
    if max(por_fold.values()) - min(por_fold.values()) > 1:
        raise ErrorIntegridadParticiones("Los tamaños de validación difieren en más de una imagen.")
    return dict.fromkeys((
        "cobertura_train", "asignacion_unica", "sin_test_en_folds", "identificadores_fold_validos",
        "sin_solapamiento_entrenamiento_validacion", "hashes_disjuntos_entre_folds", "hashes_train_test_disjuntos",
        "doce_estratos_en_cada_fold", "distribuciones_coherentes",
    ), True)
