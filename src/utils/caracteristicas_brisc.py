"""Columnas, orden y versión del artefacto de características visuales BRISC."""

VERSION_CARACTERISTICAS = "brisc-visuales-v1"
FAMILIAS = {
    "intensidades": ("intensidad_media", "intensidad_desviacion", "intensidad_mediana",
                     "intensidad_p05", "intensidad_p25", "intensidad_p75", "intensidad_p95"),
    "contraste_y_entropia": ("intensidad_ric", "contraste_p05_p95", "entropia"),
    "fondo_y_region_no_oscura": ("fraccion_negra", "fraccion_oscura", "fraccion_blanca", "fraccion_no_oscura",
                                "region_media", "region_desviacion", "region_entropia"),
    "textura": ("glcm_contraste", "glcm_homogeneidad", "glcm_energia", "glcm_correlacion"),
    "gradientes": ("gradiente_medio", "gradiente_desviacion", "densidad_contornos"),
}
CARACTERISTICAS = tuple(c for familia in FAMILIAS.values() for c in familia)
