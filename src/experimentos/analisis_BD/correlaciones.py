"""Asociaciones descriptivas de metadatos y características visuales en train."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models.mod_experimentos import ENTRADA_CARACTERISTICAS
from models.mod_resultados import ResultadosCorrelaciones
from src.experimentos.analisis_BD.resultados_eda import (
    manifestContexto, procedencia, publicarArtefactos, resumenNumerico, salidasPrevistas,
)
from src.experimentos.experimento_base import ExperimentoBase
from src.utils.caracteristicas_brisc import CARACTERISTICAS, FAMILIAS, VERSION_CARACTERISTICAS
from src.utils.graficos_brisc import COLORES_DIAGNOSTICO, COLORES_PLANO, guardarFigura, mapaCalor
from src.utils.utils_brisc import DIAGNOSTICOS, NUMERICAS_TECNICAS, PLANOS, geometria

NUMERICAS = NUMERICAS_TECNICAS + CARACTERISTICAS
CATEGORICAS = ("tumor_label", "plane_code", "resolucion", "proporcion", "orientacion")
PAREJAS = (
    ("tumor_label", "plane_code"),
    *((c, t) for c in ("tumor_label", "plane_code") for t in CATEGORICAS[2:]),
)
ETIQUETAS = {
    "tumor_label": "Diagnóstico", "plane_code": "Plano", "resolucion": "Resolución",
    "proporcion": "Proporción", "orientacion": "Orientación", "width": "Anchura",
    "height": "Altura", "pixeles": "Píxeles", "aspect_ratio": "Proporción numérica",
    "file_size_bytes": "Bytes", "bytes_por_pixel": "Bytes/píxel",
}
REPRESENTATIVAS = ("intensidad_media", "entropia", "fraccion_oscura", "glcm_contraste", "gradiente_medio")
JSON = (
    "correlaciones_numericas", "asociaciones_categoricas", "asociaciones_numericas_categoricas",
    "correlaciones_por_plano", "correlaciones_resolucion_comun", "resumen_correlaciones",
)


def unirCaracteristicas(train: list[dict], artefacto, origen: dict) -> pd.DataFrame:
    """Verifica identidad, cobertura y bytes del CSV antes de una unión uno a uno."""
    if artefacto.tipo != "csv":
        raise ValueError(f"{ENTRADA_CARACTERISTICAS} debe ser de tipo csv.")
    if not origen.get("sha256_manifest") or not origen.get("sha256_dataset"):
        raise ValueError("Se necesita la procedencia del manifest y del dataset de la ejecución.")
    esperado = {**origen, "split": "train", "version_caracteristicas": VERSION_CARACTERISTICAS}
    discrepancias = [clave for clave, valor in esperado.items() if artefacto.metadata.get(clave) != valor]
    if discrepancias:
        raise ValueError("Procedencia incompatible de características: " + ", ".join(discrepancias))
    contenido = artefacto.ruta.read_bytes()
    if sha256(contenido).hexdigest() != artefacto.metadata.get("sha256"):
        raise ValueError("El SHA-256 del CSV de características no coincide con lo publicado.")
    visual = pd.read_csv(BytesIO(contenido), dtype={"relative_path": str}, keep_default_na=False, na_values=[""])
    if tuple(visual.columns) != ("relative_path", *CARACTERISTICAS):
        raise ValueError("Las columnas no coinciden con la versión declarada de características.")
    if visual["relative_path"].isna().any() or visual["relative_path"].duplicated().any():
        raise ValueError("El CSV visual contiene rutas ausentes o repetidas.")
    if any(fila["split"] != "train" or not fila["relative_path"].startswith("train/") for fila in train):
        raise ValueError("Las asociaciones solo se calculan sobre train.")
    rutas = {fila["relative_path"] for fila in train}
    recibidas = set(visual["relative_path"])
    if rutas != recibidas:
        raise ValueError(f"Cobertura visual incompatible. Faltan {len(rutas - recibidas)} rutas; "
                         f"sobran {len(recibidas - rutas)}. Ejemplos: {sorted(rutas ^ recibidas)[:3]}")
    for campo in CARACTERISTICAS:
        valores = pd.to_numeric(visual[campo], errors="raise")
        if np.isinf(valores).any():
            raise ValueError(f"El atributo {campo} contiene valores infinitos.")
        visual[campo] = valores
    tecnica = pd.DataFrame([{**fila, **geometria(fila)} for fila in train])
    return tecnica.merge(visual, on="relative_path", how="left", validate="one_to_one")


def _matrizLista(tabla: pd.DataFrame) -> list:
    return tabla.astype(object).where(tabla.notna(), None).to_numpy().tolist()


def correlacionesNumericas(datos: pd.DataFrame) -> dict:
    mascara = datos.notna().astype("int64")
    return {
        "variables": list(datos.columns), "n_imagenes": len(datos),
        "n_validos": (mascara.T @ mascara).to_numpy().tolist(),
        "pearson": _matrizLista(datos.corr(method="pearson", min_periods=2)),
        "spearman": _matrizLista(datos.corr(method="spearman", min_periods=2)),
        "constantes_o_sin_cobertura": [c for c in datos if datos[c].nunique() < 2],
    }


def asociacionCategorica(datos: pd.DataFrame, a: str, b: str) -> dict:
    """V de Cramér corregida por sesgo y tabla con ambas direcciones condicionales."""
    pares = datos[[a, b]].dropna()
    tabla = pd.crosstab(pares[a], pares[b])
    recuentos = tabla.to_numpy()
    n = len(pares)
    filas, columnas = recuentos.shape
    marginal_a, marginal_b = recuentos.sum(axis=1), recuentos.sum(axis=0)
    esperados = np.outer(marginal_a, marginal_b) / n if n else np.empty((0, 0))
    fraccion_baja = float(np.mean(esperados < 5)) if n else None
    v = None
    if n > 1 and filas > 1 and columnas > 1:
        phi2 = np.sum((recuentos - esperados) ** 2 / esperados) / n
        corregida = max(0.0, phi2 - (filas - 1) * (columnas - 1) / (n - 1))
        escala = min(filas - 1 - (filas - 1) ** 2 / (n - 1), columnas - 1 - (columnas - 1) ** 2 / (n - 1))
        if escala > 0:
            v = float(np.clip(np.sqrt(corregida / escala), 0, 1))
    perfiles = []
    if n and a == "tumor_label" and b in ("resolucion", "proporcion"):
        referencia = marginal_a / n
        for categoria, soporte, cuentas in zip(tabla.columns, marginal_b, recuentos.T, strict=True):
            tv = float(np.abs(cuentas / soporte - referencia).sum() / 2)
            perfiles.append({"categoria": categoria, "n": int(soporte), "tv_diagnostico_vs_poblacion": tv})
        perfiles.sort(key=lambda perfil: (-perfil["tv_diagnostico_vs_poblacion"], -perfil["n"], perfil["categoria"]))
    return {
        "variables": [a, b], "n_validos": n, "n_sin_pareja": len(datos) - n,
        "categorias_filas": tabla.index.tolist(), "categorias_columnas": tabla.columns.tolist(),
        "soporte_filas": marginal_a.tolist(), "soporte_columnas": marginal_b.tolist(),
        "recuentos": recuentos.tolist(),
        "p_columna_dada_fila": (recuentos / marginal_a[:, None]).tolist() if n else [],
        "p_fila_dada_columna": (recuentos / marginal_b[None, :]).tolist() if n else [],
        "perfiles_diagnosticos_por_formato": perfiles,
        "v_cramer_corregida": v, "fraccion_celdas_esperadas_menor_5": fraccion_baja,
        "advertencia": "Tabla dispersa. Interpretar V y distribuciones junto al soporte."
                       if fraccion_baja is not None and fraccion_baja > 0.2
                       else "Medida indefinida por cobertura o variación insuficiente." if v is None else None,
    }


def asociarNumericas(datos: pd.DataFrame, categoria: str, niveles, campos=NUMERICAS) -> dict:
    """Calcula eta cuadrado entre cada atributo numérico y una variable nominal."""
    resultado = {}
    particiones = {valor: datos.loc[datos[categoria] == valor] for valor in niveles}
    for campo in campos:
        grupos = {valor: particion[campo].dropna() for valor, particion in particiones.items()}
        validos = datos.loc[datos[categoria].isin(niveles), campo].dropna()
        total = len(validos)
        eta = None
        if total and sum(not grupo.empty for grupo in grupos.values()) > 1:
            media = validos.mean()
            denominador = np.square(validos - media).sum()
            if denominador > 0:
                entre = sum(len(grupo) * (grupo.mean() - media) ** 2 for grupo in grupos.values() if len(grupo))
                eta = float(np.clip(entre / denominador, 0, 1))
        resultado[campo] = {
            "eta_cuadrado": eta, "n_validos": total, "n_sin_pareja": len(datos) - total,
            "grupos": {valor: {"n_imagenes": len(particiones[valor]), **resumenNumerico(particiones[valor][campo])}
                       for valor in niveles},
        }
    return resultado


def _soporte(datos: pd.DataFrame, total: pd.DataFrame) -> dict:
    globales = total["tumor_label"].value_counts()
    locales = datos["tumor_label"].value_counts()
    return {d: {"n": int(locales.get(d, 0)), "fraccion_de_train": float(locales.get(d, 0) / globales[d])
                if d in globales else None} for d in DIAGNOSTICOS}


def analizarCorrelaciones(datos: pd.DataFrame) -> dict:
    globales = {
        "diagnostico": asociarNumericas(datos, "tumor_label", DIAGNOSTICOS),
        "plano": asociarNumericas(datos, "plane_code", PLANOS),
    }
    numericas = correlacionesNumericas(datos[list(NUMERICAS)])
    por_plano = {"todo_train": {
        "n_imagenes": len(datos), "cobertura_diagnostico": _soporte(datos, datos),
        "numericas": numericas, "asociaciones_diagnostico": globales["diagnostico"],
    }}
    condicionadas = {f"{a}__{b}": asociacionCategorica(datos, a, b) for a, b in PAREJAS}
    for codigo in PLANOS:
        grupo = datos.loc[datos["plane_code"] == codigo]
        por_plano[codigo] = {
            "n_imagenes": len(grupo), "cobertura_diagnostico": _soporte(grupo, datos),
            "numericas": correlacionesNumericas(grupo[list(NUMERICAS)]),
            "asociaciones_diagnostico": asociarNumericas(grupo, "tumor_label", DIAGNOSTICOS),
            "formato_y_diagnostico": {c: asociacionCategorica(grupo, "tumor_label", c) for c in CATEGORICAS[2:]},
        }
    resoluciones = {}
    for clave, grupo in (
        ("todo_train", datos), ("512x512", datos.loc[datos["resolucion"] == "512×512"]),
        ("cuadradas", datos.loc[datos["orientacion"] == "cuadrada"]),
    ):
        resoluciones[clave] = {
            "n_imagenes": len(grupo), "cobertura_diagnostico": _soporte(grupo, datos),
            "asociaciones_diagnostico": {c: globales["diagnostico"][c] for c in CARACTERISTICAS}
            if clave == "todo_train" else asociarNumericas(grupo, "tumor_label", DIAGNOSTICOS, CARACTERISTICAS),
        }
    especiales = ("pixeles", "aspect_ratio", "entropia", "fraccion_oscura")
    ejemplos = []
    for campo in especiales:
        ordenadas = datos.dropna(subset=[campo]).sort_values([campo, "relative_path"])
        if not ordenadas.empty:
            for posicion, motivo in ((0, "mínimo"), (-1, "máximo")):
                fila = ordenadas.iloc[posicion]
                ejemplos.append({"relative_path": fila["relative_path"], "atributo": campo, "motivo": motivo,
                                 "valor": float(fila[campo]), "tumor_label": fila["tumor_label"],
                                 "plane_code": fila["plane_code"]})
    resumen = {
        "split": "train", "n_imagenes": len(datos), "cobertura_diagnostico": _soporte(datos, datos),
        "v_cramer_formato_diagnostico": {c: condicionadas[f"tumor_label__{c}"]["v_cramer_corregida"]
                                        for c in CATEGORICAS[2:]},
        "ejemplos_train": ejemplos,
        "interpretacion": [
            "Píxeles, proporción y bytes por píxel derivan de las dimensiones o del tamaño del archivo.",
            "Las fracciones oscura y no oscura son complementarias. Los rangos de intensidad derivan de percentiles.",
            "Los análisis por tamaño son comparaciones descriptivas y pueden cambiar la composición de clase.",
            "Sin identificadores de paciente, la independencia de las observaciones es desconocida.",
            "Las asociaciones pueden indicar atajos técnicos. No implican causalidad ni seleccionan atributos.",
        ],
    }
    return dict(zip(JSON, (numericas, condicionadas, globales, por_plano, resoluciones, resumen)))


def _etiquetas(campos):
    return [ETIQUETAS.get(c, c.replace("_", " ")) for c in campos]


def _graficarMatrices(documentos, contexto, formato):
    globales = documentos[JSON[0]]
    variables = globales["variables"]
    indices = {c: i for i, c in enumerate(variables)}
    bloques = (("tecnicas", NUMERICAS_TECNICAS, NUMERICAS_TECNICAS),
               ("tecnicas_y_visuales", CARACTERISTICAS, NUMERICAS_TECNICAS),
               ("intensidad_y_fondo", FAMILIAS["intensidades"] + FAMILIAS["contraste_y_entropia"] + FAMILIAS["fondo_y_region_no_oscura"],
                FAMILIAS["intensidades"] + FAMILIAS["contraste_y_entropia"] + FAMILIAS["fondo_y_region_no_oscura"]),
               ("textura_y_gradientes", FAMILIAS["textura"] + FAMILIAS["gradientes"],
                FAMILIAS["textura"] + FAMILIAS["gradientes"] + REPRESENTATIVAS[:3]))
    for nombre, filas, columnas in bloques:
        alto = max(4.5, 0.32 * len(filas) + 2.3)
        figura, ejes = plt.subplots(1, 2, figsize=(max(11, 0.63 * len(columnas) + 5), alto), layout="constrained")
        for ax, metodo in zip(ejes, ("pearson", "spearman"), strict=True):
            valores = np.asarray(globales[metodo], dtype=float)
            datos = valores[np.ix_([indices[c] for c in filas], [indices[c] for c in columnas])]
            mapaCalor(figura, ax, datos, _etiquetas(filas), _etiquetas(columnas), f"{metodo.capitalize()} · train",
                      vmin=-1, vmax=1, cmap="RdBu_r", unidad="Coeficiente")
        guardarFigura(figura, contexto, f"matrices_{nombre}", formato)

    campos = NUMERICAS_TECNICAS[:3] + REPRESENTATIVAS
    idx = [indices[c] for c in campos]
    figura, ejes = plt.subplots(2, 2, figsize=(12, 9.5), layout="constrained")
    for ax, (codigo, grupo) in zip(ejes.flat, documentos[JSON[3]].items(), strict=True):
        matriz = np.asarray(grupo["numericas"]["spearman"], dtype=float)[np.ix_(idx, idx)]
        mapaCalor(figura, ax, matriz, _etiquetas(campos), _etiquetas(campos),
                  f"Spearman · {PLANOS.get(codigo, 'todo train')} (n={grupo['n_imagenes']})",
                  vmin=-1, vmax=1, cmap="RdBu_r", unidad="Coeficiente")
    guardarFigura(figura, contexto, "matrices_por_plano", formato)


def _graficarCategoricas(datos, documentos, contexto, formato):
    asociaciones = documentos[JSON[1]]
    figura, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    matriz = np.full((len(CATEGORICAS), len(CATEGORICAS)), np.nan)
    for a, b in PAREJAS:
        i, j = CATEGORICAS.index(a), CATEGORICAS.index(b)
        valor = asociaciones[f"{a}__{b}"]["v_cramer_corregida"]
        if valor is not None:
            matriz[i, j] = matriz[j, i] = valor
    mapaCalor(figura, ax, matriz, _etiquetas(CATEGORICAS), _etiquetas(CATEGORICAS),
              "Asociaciones categóricas · train", unidad="V de Cramér corregida")
    for (i, j), valor in np.ndenumerate(matriz):
        if np.isfinite(valor):
            ax.text(j, i, f"{valor:.2f}", ha="center", va="center", color="white" if valor > 0.6 else "#111b23")
    guardarFigura(figura, contexto, "cramer_categoricas", formato)

    for campo in ("resolucion", "proporcion", "plane_code"):
        top = datos[campo].value_counts().head(8).index.tolist() if campo != "plane_code" else list(PLANOS)
        nombres = [PLANOS.get(str(c), str(c)) for c in top]
        if not top:
            continue
        muestra = datos.loc[datos[campo].notna()].copy()
        muestra[campo] = muestra[campo].where(muestra[campo].isin(top), "Otras")
        categorias = top + (["Otras"] if (muestra[campo] == "Otras").any() else [])
        tabla = pd.crosstab(muestra[campo], muestra["tumor_label"]).reindex(
            index=categorias, columns=DIAGNOSTICOS, fill_value=0,
        )
        soporte = tabla.sum(axis=1)
        figura, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        izquierda = np.zeros(len(tabla))
        for d in DIAGNOSTICOS:
            porcentaje = tabla[d].div(soporte.replace(0, np.nan)).fillna(0).to_numpy() * 100
            ax.barh(range(len(tabla)), porcentaje, left=izquierda, label=d, color=COLORES_DIAGNOSTICO[d])
            izquierda += porcentaje
        ax.set_yticks(range(len(tabla)), [f"{c} (n={n})" for c, n in zip(
            nombres + (["Otras"] if len(categorias) > len(top) else []), soporte, strict=True)])
        ax.invert_yaxis()
        ax.set(title=f"Diagnóstico dentro de cada {ETIQUETAS[campo].lower()} · train",
               xlabel="% de imágenes de la categoría", xlim=(0, 100))
        ax.legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.15))
        guardarFigura(figura, contexto, f"diagnostico_por_{campo}", formato)


def _graficarEfectos(datos, documentos, contexto, formato):
    grupos = documentos[JSON[2]]
    figura, ax = plt.subplots(figsize=(7, 10.5), layout="constrained")
    mapaCalor(figura, ax, [[grupos[g][c]["eta_cuadrado"] for g in ("diagnostico", "plano")] for c in NUMERICAS],
              _etiquetas(NUMERICAS), ("Diagnóstico", "Plano"), "Asociaciones numéricas · train", unidad="η²")
    guardarFigura(figura, contexto, "efecto_diagnostico_y_plano", formato)

    figura, ejes = plt.subplots(1, 2, figsize=(12, 9), layout="constrained")
    por_plano, por_resolucion = documentos[JSON[3]], documentos[JSON[4]]
    for ax, analisis, etiquetas, titulo in (
        (ejes[0], por_plano, ("Train", *PLANOS.values()), "Asociación con diagnóstico por plano"),
        (ejes[1], por_resolucion, ("Train", "512 × 512", "Cuadradas"), "Asociación con diagnóstico por tamaño"),
    ):
        mapaCalor(figura, ax, [[g["asociaciones_diagnostico"][c]["eta_cuadrado"] for g in analisis.values()]
                               for c in CARACTERISTICAS], _etiquetas(CARACTERISTICAS),
                  [f"{nombre} (n={g['n_imagenes']})" for nombre, g in zip(etiquetas, analisis.values(), strict=True)],
                  titulo, unidad="η²")
    guardarFigura(figura, contexto, "comparar_efectos_por_plano_y_tamano", formato)

    campos = ("pixeles", "aspect_ratio", *REPRESENTATIVAS)
    for categoria, colores, niveles in (("tumor_label", COLORES_DIAGNOSTICO, DIAGNOSTICOS), ("plane_code", COLORES_PLANO, PLANOS)):
        figura, ejes = plt.subplots(3, 3, figsize=(13, 9), layout="constrained")
        figura.suptitle(f"Características por {ETIQUETAS[categoria].lower()} · train")
        for ax, campo in zip(ejes.flat, campos):
            valores = [datos.loc[datos[categoria] == nivel, campo].dropna() for nivel in niveles]
            cajas = ax.boxplot(valores, patch_artist=True, showfliers=False, orientation="horizontal",
                               tick_labels=[PLANOS.get(n, n) for n in niveles])
            for caja, nivel in zip(cajas["boxes"], niveles, strict=True):
                caja.set_facecolor(colores[nivel])
                caja.set_alpha(0.6)
            ax.set_xlabel(_etiquetas([campo])[0])
        for ax in ejes.flat[len(campos):]:
            ax.set_visible(False)
        guardarFigura(figura, contexto, f"boxplots_{categoria}", formato)


class ExperimentoCorrelaciones(ExperimentoBase):
    def validarTiposEntradas(self, tipos):
        if tipos != {ENTRADA_CARACTERISTICAS: "csv"}:
            raise ValueError(f"correlaciones requiere {ENTRADA_CARACTERISTICAS} de tipo csv.")

    def obtenerSalidasPrevistas(self):
        return salidasPrevistas(json=JSON)

    def ejecutar(self, contexto) -> ResultadosCorrelaciones:
        inicio = perf_counter()
        manifest = manifestContexto(contexto)
        origen = procedencia(contexto, manifest)
        self.validarTiposEntradas({k: a.tipo for k, a in contexto.entradas.items()})
        datos = unirCaracteristicas(manifest.train(), contexto.entradas[ENTRADA_CARACTERISTICAS], origen)
        documentos = analizarCorrelaciones(datos)
        documentos[JSON[-1]]["procedencia"] = {**origen, "sha256_caracteristicas":
                                              contexto.entradas[ENTRADA_CARACTERISTICAS].metadata["sha256"]}
        formato = self.parametros.formato_graficos
        _graficarMatrices(documentos, contexto, formato)
        _graficarCategoricas(datos, documentos, contexto, formato)
        _graficarEfectos(datos, documentos, contexto, formato)
        artefactos = publicarArtefactos(Path(contexto.directorio), origen, tablas={}, documentos=documentos)
        return ResultadosCorrelaciones(duracion=perf_counter() - inicio, artefactos=artefactos)
