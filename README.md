# Cas Kaggle · BRISC 2025

Clasificación multiclase de cortes de resonancia magnética cerebral ponderados en T1. La unidad de análisis es la imagen y la variable objetivo nominal es `tumor_label`, con las clases `glioma`, `meningioma`, `no_tumor` y `pituitary`. La distribución oficial tiene 5.000 imágenes de entrenamiento y 1.000 de test. Las imágenes proceden de varias colecciones públicas reunidas por los autores de BRISC. [Dataset en Kaggle](https://www.kaggle.com/datasets/briscdataset/brisc2025) · [Artículo de los autores](https://pubmed.ncbi.nlm.nih.gov/41644571/).

## Instalación y datos

Desde la raíz del repositorio, con Python 3.12 o 3.13.

```bash
python -m venv .venv
# PowerShell
.venv/Scripts/Activate.ps1
# Bash
# source .venv/bin/activate
python -m pip install -r requirements.txt
```

Copia las imágenes de clasificación de Kaggle con su división original y sus nombres. Cada split contiene las cuatro carpetas de diagnóstico.

```text
brisc2025/{train,test}/{glioma,meningioma,no_tumor,pituitary}/brisc2025_<split>_<index>_<tumor>_<view>_t1.jpg
brisc_manifest/{manifest.csv,manifest.json,manifest.csv.sha256,manifest.json.sha256,README.md}
```

`brisc_manifest` contiene el manifiesto canónico del repositorio. `brisc_manifest_original/` conserva la exportación de referencia de los autores. En los archivos de clasificación locales el código de la clase `no_tumor` es `no`.

## Ejecución mediante main.py

Generación del manifiesto canónico y auditoría inicial de los datos originales.

```bash
python scripts/generar_manifest.py brisc2025 brisc_manifest
python main.py --config configuraciones/auditoria_brisc_original.json --check
python main.py --config configuraciones/auditoria_brisc_original.json
```

El generador reconstruye dimensiones, tamaños y SHA-256 de cada archivo físico. Guarda CSV y JSON equivalentes y una firma SHA-256 de los bytes completos de cada archivo. El generador escribe ambos formatos en UTF-8 con saltos LF y Git conserva sus bytes al hacer checkout. Si cambia un manifiesto existente, archiva la versión anterior en `copias_manifest/`. La salida de consola y el código de retorno distinguen generación sin avisos (0), fallo del comando (1) y generación con problemas de entrada (2). Las imágenes JPG defectuosas siguen siendo rastreables en el manifiesto y en la auditoría.

La fase de depuración se decidirá a partir de la auditoría. Cuando exista una versión revisada, conserva su test oficial y configura conjuntamente `ruta_dataset` y `ruta_manifest`. Estos comandos usan las rutas de ejemplo de `eda_brisc.json`.

```bash
python scripts/generar_manifest.py datos/brisc2025_depurado datos/brisc_manifest_depurado
python main.py --config configuraciones/eda_brisc.json --check
python main.py --config configuraciones/eda_brisc.json
```

`--check` comprueba la configuración, las rutas y los contratos del grafo. En una ejecución normal, `--salida` acepta un directorio nuevo o vacío. Sin esa opción, el pipeline crea una ejecución en `Resultados_Experimentos/`. Los notebooks pueden llamar a `main.main([...])` o a la CLI, y leer las rutas publicadas en `resultados_pipeline.json` para mostrar las figuras y consumir los artefactos.

## Configuración del pipeline

`ruta_dataset`, `ruta_manifest` y `ruta` en el JSON se resuelven desde su directorio. `global_seed` vale 42 por defecto y `seed_especifica` permite sustituirla para un experimento. Cada paso acepta `formato_graficos` (PNG por defecto o SVG). `mostrar_imagenes` controla la visualización interactiva. El único parámetro metodológico variable del EDA es `n_folds`, con valor inicial 5.

| Experimento | Entrada adicional | Artefactos principales |
| --- | --- | --- |
| `auditoria_calidad` | Archivos físicos y manifiestos adjuntos disponibles | Inventario, incidencias, duplicados exactos y resumen |
| `estadisticas_bd` | CSV canónico | Distribuciones, estratificación oficial, geometría, tamaños y completitud |
| `extraer_caracteristicas` | JPEG de train | CSV visual, descriptivos y resumen |
| `correlaciones` | CSV visual de `extraer_caracteristicas` o de un importador | Pearson, Spearman, V de Cramér, η², análisis por plano y por tamaño |
| `generar_particiones` | Archivos físicos para verificar el protocolo | Asignaciones CSV y resumen de folds |

Cada paso publica sus figuras. El grafo solo conecta `correlaciones` con el productor o importador del CSV visual. La procedencia se registra con huellas del CSV canónico y del dataset físico. Los detalles del contrato y de uso están en la [guía de experimentos](src/experimentos/README.md) y la [decisión DEC-001](decisiones/DEC-001_protocolo_brisc.md).

## Protocolo experimental

Test se reserva para la evaluación final. En el EDA se usa para comprobar la estructura, la integridad y los duplicados, y describir la división oficial. Las características visuales, las asociaciones y los folds se calculan únicamente en train. Las asignaciones indican el fold de validación de cada imagen y pueden ordenarse según el manifiesto para construir un `PredefinedSplit`. Cada fold contiene los doce estratos de diagnóstico y plano anatómico. La generación falla si detecta contenido idéntico entre train y test o entre folds, o si falta soporte para la estratificación.

BRISC carece de identificadores de paciente. Pueden existir cortes del mismo paciente en diferentes subconjuntos, y SHA-256 solo detecta archivos con bytes idénticos. Cualquier escalado, imputación, PCA, selección de variables o remuestreo aprendido deberá ajustarse dentro del conjunto de entrenamiento de cada fold.

## Entrenamiento y selección

Los flujos de EDA y entrenamiento están verificados con datos sintéticos. Queda pendiente su ejecución científica con la versión depurada. El flujo usa las asignaciones del EDA definitivo. Las baselines y los cuatro perfiles de preprocesamiento son ramas independientes del grafo, con las asignaciones como entrada común. La comparación usa la media de **Balanced Misclassification Cost (BMC)** con penalización 5 para tumores predichos como `no_tumor`. Véase [DEC-002](decisiones/DEC-002_seleccion_bmc_brisc.md).

1. Ejecuta primero el pipeline de EDA definitivo. En `configuraciones/entrenamiento_brisc.json` sustituye `__RUN_EDA_CON_FOLDS__` por la ruta de esa ejecución. El productor de asignaciones es el paso 5 de la configuración EDA suministrada.
2. Revisa que `comparacion_completa` sea `true` en `resumen_comparacion.json` y contrasta sus resultados de validación cruzada con las dos baselines antes de acceder al test. Una ejecución parcial puede producir una ganadora provisional para diagnóstico. Para el ajuste final, completa ambos marcadores de ruta de `configuraciones/entrenamiento_final_brisc.json`. En el segundo importador indica el ID del preprocesador que corresponde a `entrada_backbone` del JSON ganador. Los IDs 3, 4, 5 y 6 corresponden a ResNet-50, ViT-B/16, ConvNeXt-Base y DINOv2 ViT-B/14, respectivamente. El ID 3 del importador es un valor de plantilla.
3. Ejecuta los comandos de cada fase tras completar sus rutas, desde `repo/`.

```bash
python main.py --config configuraciones/entrenamiento_brisc.json --check
python main.py --config configuraciones/entrenamiento_brisc.json
python main.py --config configuraciones/entrenamiento_final_brisc.json --check
python main.py --config configuraciones/entrenamiento_final_brisc.json
```

La configuración inicial publica ocho pares original–preparada por perfil y guarda un NPZ de embeddings por perfil. Los cuatro conjuntos requieren alrededor de 92 MB en matrices float32 con 5.000 imágenes, antes de compresión, rutas y metadatos.

La comparación necesita pesos preentrenados y el código de la revisión de DINOv2 que fija el repositorio. El ajuste final requiere sus archivos de caché con las mismas huellas. Las referencias KNN se guardan con Joblib y deben proceder de una fuente de confianza. Los contratos de entrada, salida, carga y gráficos se describen en la [guía de experimentos](src/experimentos/README.md#entrenamiento-brisc).

Quedan pendientes la ejecución del EDA definitivo y del entrenamiento, la interpretación de CV, la selección efectiva, el ajuste final, la adaptación del evaluador con el test oficial, el análisis de errores y el notebook académico. El enunciado requiere justificar la métrica y comparar mediante validación cruzada al menos cuatro modelos con búsqueda de hiperparámetros. La configuración cubre esa comparación, y los resultados y su interpretación necesitan ejecuciones reales.

## Pruebas

Las pruebas aíslan el cálculo de métricas, la geometría, los contratos y los gráficos. La suite incluye la integración del EDA, el bloqueo de particiones con duplicados, la reimportación de artefactos, la comparación y el ajuste final con cabezas de juguete y backbones de prueba. Cada ejecución de integración usa un conjunto temporal de 72 imágenes de train y 12 de test sintéticas o una variante sintética con duplicados.

```bash
python -m pytest -q --basetemp .pytest_cache/brisc-tests
```

La comprobación separada de pesos oficiales carga los cuatro backbones, extrae embeddings de dos imágenes sintéticas, contrasta tamaños de batch y recupera un checkpoint con una cabeza de prueba. Usa la caché local de Torch y obtiene los pesos oficiales si faltan. Se verificó en CPU y CUDA con PyTorch 2.10.0 y TorchVision 0.25.0. En CUDA la comprobación desactiva TF32 para contrastar lotes en FP32. Usa el argumento `--dispositivo cpu` si careces de CUDA.

```bash
python scripts/verificar_backbones.py --dispositivo cuda
```

## Uso de IA

Se utilizó ChatGPT Codex para adaptar el código de EDA y sus contratos, preparar pruebas reproducibles y redactar documentación técnica.
