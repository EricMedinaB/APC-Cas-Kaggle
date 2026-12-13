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

## Entrenamiento, selección y fase final

La comparación científica se completó en `Resultados_Experimentos/eda_entrenamiento_brisc_definitivo/`, con 4.944 cortes de train, cinco folds, cuatro backbones, 48 configuraciones y 240 ajustes. La ganadora es ConvNeXt-Base con cabeza MLP, `c034`, con BMC media 0,047005. [DEC-004](decisiones/DEC-004_seleccion_modelo_final_brisc.md) documenta la elección antes de observar test. Las dos referencias descriptivas, mayoritaria y KNN, ya están ajustadas sobre el mismo train.

### A. Ajustar la cabeza definitiva

El pipeline importa `configuracion_ganadora` del experimento 11 y el perfil preparado de ConvNeXt del experimento 9. Ajusta una cabeza nueva sobre todas las imágenes de train con la configuración de `c034`. La recuperación del checkpoint requiere los pesos ConvNeXt oficiales con la huella registrada en la caché local de Torch.

```powershell
python main.py --config configuraciones/entrenamiento_final_brisc.json --check --salida Resultados_Experimentos/entrenamiento_final_brisc_definitivo
python main.py --config configuraciones/entrenamiento_final_brisc.json --salida Resultados_Experimentos/entrenamiento_final_brisc_definitivo
```

Antes de continuar, comprueba el estado exitoso del paso 3, `c034` y 4.944 filas en `resumen_entrenamiento.json`, y 20 épocas en `historial_entrenamiento.csv`. El resumen de pérdida está en `graficos/perdida_entrenamiento_final.png`. Comprueba en CPU que se puede recuperar el checkpoint local, sin acceder a imágenes de test.

```powershell
python -c "from src.utils.utils_entrenamiento import cargarCheckpoint; _,_,m=cargarCheckpoint('Resultados_Experimentos/entrenamiento_final_brisc_definitivo/Resultados/entrenar_modelo_final_3/modelo_final.pt'); assert m['fold_validacion'] is None and m['seleccion']['id_configuracion']=='c034' and m['dimension_embedding']==1024; print(m['seleccion']['id_configuracion'], m['dimension_embedding'])"
```

### B. Evaluar sobre el test oficial

`configuraciones/evaluacion_final_brisc.json` apunta al nombre de salida anterior, con importación desde su experimento 3. Si guardas el entrenamiento en otra carpeta, cambia `experimentos.1.ruta_run_origen` en la configuración de evaluación. El experimento 6 de la comparación suministra las dos baselines. Antes del ajuste definitivo, `--check` comprueba la estructura del grafo y los tipos declarados. La importación requiere los archivos del entrenamiento y valida sus hashes al ejecutarse.

```powershell
python main.py --config configuraciones/evaluacion_final_brisc.json --check --salida Resultados_Experimentos/evaluacion_final_brisc_definitiva
python main.py --config configuraciones/evaluacion_final_brisc.json --salida Resultados_Experimentos/evaluacion_final_brisc_definitiva
```

El evaluador produce un NPZ por técnica con las 1.000 predicciones. Los subgrupos consumen solo esos NPZ y el manifest. La comparación entre técnicas es descriptiva. El coste principal permanece en 5. Las figuras y los archivos tabulares se describen en la [guía de experimentos](src/experimentos/README.md#evaluación-final-brisc).

Los pipelines A y B están implementados y verificados con datos sintéticos. Quedan pendientes sus ejecuciones reales, la interpretación de test, el notebook académico y la documentación de resultados finales.

## Pruebas

Las pruebas aíslan el cálculo de métricas, la geometría, los contratos y los gráficos. La suite incluye la integración del EDA, el bloqueo de particiones con duplicados, la reimportación de artefactos, la comparación, el ajuste final, la inferencia sobre test sintético y la reimportación de predicciones para subgrupos con cabezas de juguete y backbones de prueba. Cada ejecución de integración usa un conjunto temporal de 72 imágenes de train y 12 de test sintéticas o una variante sintética con duplicados.

```bash
python -m pytest -q --basetemp .pytest_cache/brisc-tests
```

La comprobación separada de pesos oficiales carga los cuatro backbones, extrae embeddings de dos imágenes sintéticas, contrasta tamaños de batch y recupera un checkpoint con una cabeza de prueba. Usa la caché local de Torch y obtiene los pesos oficiales si faltan. Se verificó en CPU y CUDA con PyTorch 2.10.0 y TorchVision 0.25.0. En CUDA la comprobación desactiva TF32 para contrastar lotes en FP32. Usa el argumento `--dispositivo cpu` si careces de CUDA.

```bash
python scripts/verificar_backbones.py --dispositivo cuda
```

## Uso de IA

Se utilizó ChatGPT Codex para adaptar el código de EDA y sus contratos, preparar pruebas reproducibles y redactar documentación técnica.
