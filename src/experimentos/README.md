# Experimentos de Cas Kaggle

En la fase BRISC se usan los cinco experimentos de análisis siguientes y el importador de artefactos. Las ramas de entrenamiento y evaluación descritas al final conservan los contratos de alopecIA y requieren adaptación para el nuevo dataset.

## Contratos del EDA

Cada clave es el nombre del archivo con su extensión o el nombre del directorio. Todos los experimentos publican `graficos` de tipo `directorio`.

| Tipo | Claves CSV | Claves JSON |
| --- | --- | --- |
| `auditoria_calidad` | `inventario_auditado`, `incidencias_calidad` | `duplicados_exactos`, `resumen_auditoria` |
| `estadisticas_bd` | — | `estadisticas_generales`, `distribuciones_diagnosticos_planos`, `estratificacion`, `estadisticas_resoluciones`, `estadisticas_proporciones`, `estadisticas_tamanos_archivos`, `completitud_metadatos`, `resumen_estadisticas` |
| `extraer_caracteristicas` | `caracteristicas_imagenes` | `estadisticas_caracteristicas`, `resumen_caracteristicas` |
| `correlaciones` | — | `correlaciones_numericas`, `asociaciones_categoricas`, `asociaciones_numericas_categoricas`, `correlaciones_por_plano`, `correlaciones_resolucion_comun`, `resumen_correlaciones` |
| `generar_particiones` | `asignaciones_particiones` | `resumen_particiones` |

- El inventario de calidad cruza las rutas observadas y declaradas e incluye metadatos físicos, legibilidad y estado. Una incidencia es un hecho con su propia severidad. Una imagen puede acumular varias. Los grupos de duplicados se identifican con el hash físico de los bytes.
- Los descriptivos técnicos se agrupan por split, diagnóstico, plano y sus combinaciones. Las tablas conservan el conjunto completo de resoluciones y proporciones. Las figuras usan una selección común de categorías frecuentes.
- El CSV visual tiene una fila por imagen de train. Contiene `relative_path` y los descriptores visuales. Los huecos se representan como campos CSV vacíos. Los JSON incluyen cobertura y ejemplos deterministas del conjunto de entrenamiento.
- Las asociaciones numéricas incluyen el soporte de cada pareja. Las categóricas incluyen ambas distribuciones condicionadas. Los tamaños de efecto se acompañan de estadísticas de grupo.
- El CSV de folds contiene `relative_path` y `fold`, numerado desde cero. Para una iteración, ese número identifica las imágenes de validación y los demás números identifican su complemento de entrenamiento.

Las figuras de estadísticas distinguen el target y la geometría de train de la comparación descriptiva de los splits oficiales. Los mapas de resolución y proporción muestran los recuentos y porcentajes en celdas que representan al menos el 5 % de la fila. El denominador es el total de imágenes de ese diagnóstico y split. Las barras de orientación usan las imágenes del diagnóstico con dimensiones válidas e indican ese número junto a cada clase.

Las rutas y parámetros comunes están documentados en el [README principal](../../README.md). El [protocolo DEC-001](../../decisiones/DEC-001_protocolo_brisc.md) fija las definiciones y el tratamiento de los valores ausentes.

## ExperimentoImportarArtefactos

**Tipo** `importar_artefactos`.

### Qué hace

Copia archivos o directorios publicados por un experimento de una ejecución anterior. Úsalo para reutilizar un CSV de características de BRISC, un contrato JSON u otra salida registrada y asignarle una clave en el pipeline actual.

### Entradas

Lee la carpeta indicada en `ruta_run_origen`. Debe contener `parametros_pipeline.json` y el registro `Resultados/<tipo>_<id>/resultados.json` del productor, con estado `exitoso` o `con_fallos`. Cada recurso debe figurar entre sus artefactos correctos, tener el tipo solicitado y resolverse dentro de la carpeta de origen. La importación obtiene sus recursos de ese registro y funciona sin alias de entrada.

### Parámetros

| Parámetro | Tipo | Obligatorio | Valor por defecto | Descripción |
| --- | --- | --- | --- | --- |
| `ruta_run_origen` | Ruta | Sí | — | Directorio de la ejecución anterior. Si es relativa, se interpreta desde el JSON de configuración. Se rechazan cadenas vacías. |
| `id_experimento_origen` | Entero | Sí | — | ID no negativo del productor en la ejecución anterior. |
| `artefactos_a_importar` | Lista de objetos | Sí | — | Al menos una solicitud. Las claves de origen deben ser únicas entre sí, igual que las claves de salida. |
| `artefactos_a_importar[].clave_origen` | Cadena | Sí | — | Clave publicada en el registro anterior. Debe tener al menos un carácter. |
| `artefactos_a_importar[].clave_salida` | Cadena | Sí | — | Clave para el pipeline actual. Empieza por una letra ASCII o un dígito y admite además guiones y guiones bajos. |
| `artefactos_a_importar[].tipo` | Cadena | Sí | — | Tipo exacto del descriptor original, por ejemplo `npz` o `csv`. Debe tener al menos un carácter. |

### Salidas

| Clave del artefacto | Formato | Condición de generación | Contenido |
| --- | --- | --- | --- |
| Cada `clave_salida` | El formato original, con el `tipo` solicitado | Una salida prevista por solicitud. Se publica si la copia se verifica. | Copia en `artefactos_importados/<clave_salida><extensión>` para archivos, o en `artefactos_importados/<clave_salida>/` para directorios. Los metadatos incluyen SHA-256 y procedencia. |

### Reutilizar características BRISC

En la configuración definitiva, sustituye el paso 3 por un importador y conserva su conexión con el paso 4. La ruta es relativa al JSON que contiene este fragmento. El SHA-256 del CSV importado se comprueba junto con las huellas del dataset y del manifest de la ejecución actual.

```json
{
  "id": 3,
  "type": "importar_artefactos",
  "ruta_run_origen": "../Resultados_Experimentos/eda_previa",
  "id_experimento_origen": 3,
  "artefactos_a_importar": [
    {"clave_origen": "caracteristicas_imagenes", "clave_salida": "caracteristicas_imagenes", "tipo": "csv"}
  ]
}
```

### Consideraciones importantes

- Cada importador lee un único productor de una ejecución del framework. Para varios productores o ejecuciones, declara varios importadores. Un archivo suelto requiere haber sido previamente registrado como artefacto de esa ejecución.
- Se calcula SHA-256 de origen y copia. Si el descriptor registraba un hash, se comprueba también ese valor. Cuando el hash original falta, la comprobación confirma la integridad de la copia respecto al recurso disponible en ese momento. Los enlaces simbólicos dentro de un directorio importado se rechazan.
- Se puede trasladar una ejecución con ruta original absoluta si se conserva su estructura. La operación copia los recursos solicitados. Las rutas a imágenes externas contenidas dentro de un NPZ o un contrato conservan su valor original y deben seguir siendo válidas para el consumidor.
- Las solicitudes se procesan individualmente. Un tipo incorrecto, una clave ausente o un hash distinto se registra en `artefactos_fallidos`. Si el registro del productor es inaccesible o incompatible, falla el paso entero.

## Migración posterior del entrenamiento

| Consumidor | Contrato heredado que debe adaptarse |
| --- | --- |
| `preprocesar_imagenes` | Recibe `dataset_npz` y sus metadatos. Deberá cargar el CSV canónico y seleccionar muestras por `relative_path` y fold. |
| `baselines` | Lee el NPZ original de train y conjuntos preprocesados; usa campos diagnósticos jerárquicos y metadatos de clases. |
| `comparar_modelos_congelados` y `datos_comparacion_congelados.py` | Validan folds y comparan datos por paciente, identificadores y metadatos heredados. Deberán trabajar por imagen, con las asignaciones nuevas y el vocabulario BRISC. |
| `comparar_ensembles` | Alinea predicciones de validación fuera de fold con la identidad y los metadatos de la etapa anterior. |
| `evaluar_clasificadores` | Lee conjuntos NPZ y checkpoints con diagnósticos jerárquicos y modos de evaluación por paciente. Tendrá que consumir contratos por imagen y reservar test para el modelo seleccionado. |

Los módulos `utils_dataset.py`, `utils_entrenamiento.py` y las validaciones heredadas de `validacion_particiones.py` todavía sirven a estos consumidores. Las secciones siguientes documentan su contrato anterior.

## ExperimentoPreprocesarImagenes

**Tipo** `preprocesar_imagenes`. [Implementación](entrenamiento_clasificadores/preprocesar_imagenes.py).

### Qué hace

Prepara físicamente una imagen por fila del NPZ canónico para un checkpoint de backbone congelado. Lee los originales, aplica la orientación EXIF, convierte a RGB, aplica el recorte de marco cuando corresponda y realiza la estrategia geométrica elegida. Los PNG se guardan en RGB de 8 bits con las intensidades sin normalizar. Entrenadores y evaluadores convierten a tensor, dividen por 255 y aplican la normalización del checkpoint.

### Entradas y parámetros

El alias obligatorio `dataset_npz` recibe un artefacto `npz` de once campos canónicos que apunta a las **imágenes originales**. La raíz se toma de `metadata.raiz_imagenes` o de `ruta_dataset`.

| Parámetro | Predeterminado | Efecto |
| --- | --- | --- |
| `backbone` | Obligatorio | Identifica la arquitectura y sus restricciones de entrada. |
| `pesos` | `null` | Identificador oficial compatible. `null` usa el perfil predeterminado del backbone. |
| `estrategia_geometrica` | `resize_directo` | `resize_directo`, `resize_padding` o `evaluacion_nativa`. |
| `recortar_marco` | `false` | Solicita un recorte proporcional antes de aplicar la estrategia geométrica. |
| `perfil_recorte_marco` | `null` | Selección explícita de un perfil registrado. Requiere `recortar_marco: true`. Tiene prioridad sobre `dispositivo`. |
| `resolucion` | `null` | Lado de la salida cuadrada. `null` usa la resolución nativa del checkpoint. |
| `num_workers` | `0` | Procesa en serie con `0` o utiliza ese número de hilos con un entero positivo. |
| `generar_muestras_visuales` | `false` | Escribe comparaciones en `muestras_visuales/`. |
| `numero_muestras_visuales` | `8` | Máximo de muestras, elegidas por orden de fila. |

### Estrategias geométricas

| Estrategia | Operación |
| --- | --- |
| `resize_directo` | Ajusta ambos ejes al tamaño de salida. Puede deformar las proporciones. |
| `resize_padding` | Escala hasta que el contenido quepa entero y añade padding centrado. Si sobra un píxel impar, va a la derecha o abajo. El color usa el entero más cercano a la media de cada canal multiplicada por 255, actualmente `(124, 116, 104)`. |
| `evaluacion_nativa` | Ajusta el lado corto y hace CenterCrop a la resolución nativa. Con `recortar_marco: false` reproduce la geometría del checkpoint. |

| Backbone | Checkpoint | Interpolación | Resize del lado corto en `evaluacion_nativa` | Resolución nativa | Resoluciones con resize directo o padding |
| --- | --- | --- | ---: | ---: | --- |
| `resnet50` | `ResNet50_Weights.IMAGENET1K_V2` | Bilineal | 232 | 224 | Lado entero positivo en evaluación, sujeto a la memoria disponible. |
| `vit_b_16` | `ViT_B_16_Weights.IMAGENET1K_V1` | Bilineal | 256 | 224 | 224, según la implementación de TorchVision. |
| `convnext_base` | `ConvNeXt_Base_Weights.IMAGENET1K_V1` | Bilineal | 232 | 224 | Lado de al menos 32 píxeles. |
| `dinov2_vitb14` | Meta `dinov2_vitb14` | Bicúbica | 256 | 224 | Lado positivo múltiplo de 14. |

Pillow aplica antialias en el resize bilineal y bicúbico. El padding mantiene el campo visual y puede introducir bordes artificiales. El recorte central puede descartar contenido periférico. Las estrategias permiten estudiar estas diferencias experimentalmente.

### Recorte del marco

Los perfiles de [utils_preprocesamiento.py](../utils/utils_preprocesamiento.py) definen cuatro márgenes sobre el ancho y alto orientados y pueden acotar la relación ancho/alto. Los píxeles de margen se redondean al entero más cercano, con empates al par. Un `PerfilRecorteMarco` sin márgenes representa un dispositivo conocido sin marco. El catálogo queda pendiente de incorporar los márgenes validados de `Medicam1000`.

Se usa el identificador de perfil explícito o el valor de `dispositivo` tras quitar espacios exteriores. Un perfil explícito inexistente es un error de configuración. Si falta el dispositivo, el perfil o el recorte no es aplicable, se conserva la imagen completa para la estrategia posterior y se registra el motivo. El caso de un dispositivo conocido sin marco se registra sin advertencia. Un mismo original se lee una vez, con geometría independiente para las filas que seleccionan recortes diferentes.

El rectángulo interior puede descartar contenido clínico y no distingue automáticamente excepciones de zoom o recortes previos. Una restricción de aspecto puede limitar dónde se aplica un perfil. Las muestras muestran el original orientado y la salida, con un panel intermedio cuando se aplica el recorte del marco.

### Salidas

| Clave | Tipo | Contenido |
| --- | --- | --- |
| `dataset_preprocesado` | `npz` | Once campos canónicos en el mismo orden y con todas las etiquetas y metadatos intactos, incluido `pelo_afro`. Solo cambian las rutas de imágenes. El descriptor añade procedencia, hashes de PNG y raíz, y conserva `clases_experimentales` cuando existe. |
| `imagenes_preprocesadas` | `directorio` | PNG referenciados por el NPZ en `imagenes/`. Cada nombre combina el índice de fila y una huella de la ruta relativa original. |
| `configuracion_preprocesamiento` | `json` | Contrato v3 con checkpoint, resolución, estrategia, interpolación y antialias, recorte solicitado y perfiles efectivos, normalización, versiones de bibliotecas, procedencia e integridad. |
| `geometria_imagenes` | `json` | Mapa por ruta procesada con las operaciones efectivas y los motivos de recorte omitido. El descriptor identifica el SHA-256 del archivo y del NPZ asociado. |

Las dimensiones de `geometria_imagenes` usan `[ancho, alto]`. La orientación EXIF, cuando se aplica, figura como el valor de la etiqueta original. El recorte de marco usa coordenadas del original ya orientado y el recorte central usa coordenadas de la imagen redimensionada. Los rectángulos siguen `[x_min, y_min, x_max, y_max]`, con límites superior e izquierdo inclusivos e inferior y derecho exclusivos. El padding se registra como `[izquierda, arriba, derecha, abajo]`.

El `resumen` del registro del experimento incluye recuentos, distribuciones de dimensiones, perfiles y advertencias. Calcula por separado la media por imagen de superficie original descartada por el recorte del marco, superficie redimensionada descartada por CenterCrop y superficie final ocupada por padding. El resize por sí mismo no elimina campo visual. La duración figura en `duracion`.

Antes de la publicación se validan los PNG, la correspondencia, los diez arrays restantes y el estado de los originales. Las cuatro salidas se preparan en un directorio temporal. Un fallo retira las salidas promovidas por esa ejecución y conserva los resultados anteriores.

### Ejemplo y consumidores

[ejemplo_preprocesar_imagenes.json](../../configuraciones/ejemplo_preprocesar_imagenes.json) prepara el mismo train con P0 (nativa sin recorte), P1 (directo sin recorte) y P2 (padding con recorte solicitado). P2 aplica el padding a 252 para DINOv2. Su recorte efectivo depende de registrar un perfil válido para el dispositivo.

```bash
python main.py --config configuraciones/ejemplo_preprocesar_imagenes.json --check
python main.py --config configuraciones/ejemplo_preprocesar_imagenes.json
```

En `baselines`, conecta el train original a `train_npz` y cada par procesado a `train_<backbone>_npz` y `preprocesamiento_<backbone>`. Los evaluadores neuronales reciben `dataset_preprocesado` y `configuracion_preprocesamiento` como `evaluacion_npz` y `evaluacion_preprocesamiento`. Cada predictor debe recibir un tratamiento compatible con su checkpoint. El JSON `geometria_imagenes` documenta el tratamiento por fila.

La importación conserva la procedencia y la integridad del descriptor. El NPZ y el contrato v3 importados del mismo productor se pueden usar mientras la raíz publicada de los PNG siga accesible. Las copias independientes conservan la ruta original publicada, por lo que copiar también el directorio de PNG no cambia automáticamente esa raíz.

## ExperimentoBaselines

**Tipo** `baselines`. El módulo está en [entrenamiento_clasificadores/baselines.py](entrenamiento_clasificadores/baselines.py).

### Qué hace

Entrena clasificadores de referencia para `diagnostico1` (cicatricial o no cicatricial), `diagnostico2` (subtipo diagnóstico) o ambos. La **clase mayoritaria** está activada por defecto y siempre predice la categoría con mayor frecuencia según la ponderación elegida. Para cada backbone seleccionado, se extraen una sola vez los embeddings de las imágenes necesarias y se entrena una **cabeza `nn.Linear`** por diagnóstico con entropía cruzada y AdamW. El backbone preentrenado permanece congelado.

Usa exclusivamente el conjunto de entrenamiento. El paso se configura sin validación ni test, entrena durante el número de épocas indicado y guarda la última. La evaluación predictiva queda para un paso independiente.

Cuando `train_npz` lleva `metadata.clases_experimentales`, `baselines` aplica el mapping tanto a la mayoritaria como a las cabezas lineales. Comprueba que los NPZ preprocesados traigan el mismo mapping. Los modelos y el resumen lo publican junto al vocabulario efectivo para que una evaluación posterior pueda interpretar las clases.

### Entradas

| Alias | Tipo | Obligatorio | Descripción |
| --- | --- | --- | --- |
| `train_npz` | `npz` | Sí | NPZ canónico de train. Aporta las etiquetas y las rutas originales. Usa la raíz absoluta `raiz_imagenes` del descriptor si está publicada y `ruta_dataset` en caso contrario. |
| `train_<backbone>_npz` | `npz` | Por cada backbone seleccionado | NPZ canónico con las rutas a las imágenes preparadas para ese backbone. Por ejemplo, `train_resnet50_npz`. |
| `preprocesamiento_<backbone>` | `json` | Por cada backbone seleccionado | Contrato del NPZ procesado y de su procedencia. Por ejemplo, `preprocesamiento_resnet50`. |

Cada NPZ debe contener exactamente los once [campos canónicos](#npz-canónico), con rutas válidas y sin duplicados. Para generar solo la mayoritaria basta con `train_npz`. En ese caso se validan sus rutas, pero el cálculo se realiza con las etiquetas del NPZ y funciona sin abrir las imágenes ni usar GPU. Declara únicamente los alias correspondientes a la selección de `backbones`.

#### Preprocesamiento y procedencia

Los contratos usan los pesos, la geometría y la normalización RGB del [perfil compartido de preprocesamiento](#contrato-de-preprocesamiento). Con v2 y v3 se aplica la misma comprobación de SHA-256 y formato de los PNG de train antes de extraer embeddings. Los contratos históricos conservan las comprobaciones de archivo y formato que les corresponden. La extracción normaliza por canal las imágenes ya preparadas. La geometría se aplica durante la preparación previa.

| Campo | Contenido requerido en Baselines |
| --- | --- |
| `sha256_npz` | SHA-256 del NPZ procesado. |
| `procedencia.sha256_npz_origen` | SHA-256 del archivo canónico recibido en `train_npz`. La procedencia es obligatoria para cada backbone de este experimento. |
| `procedencia.rutas_origen_por_procesada` | Mapa de cada ruta del NPZ procesado a su ruta en el train original. En v1 y v2 se valida fila a fila, con el orden original y los tipos y valores exactos de metadatos. Los contratos sin versión admiten otro orden con una correspondencia uno a uno. |
| `raiz_imagenes` | Directorio de las imágenes procesadas, según las reglas del [contrato](#contrato-de-preprocesamiento). Si el descriptor del NPZ publica una raíz, debe coincidir con la del JSON. |

### Parámetros

| Parámetro | Tipo | Obligatorio | Valor por defecto | Descripción |
| --- | --- | --- | --- | --- |
| `id` | Entero | Sí | - | ID no negativo que debe coincidir con la clave del paso en `experimentos`. |
| `type` | Cadena | Sí en el pipeline | `"baselines"` en el modelo | Identificador del experimento. |
| `dependencias` | Lista de objetos | Sí para este experimento | `[]` en el modelo base | Enlaza `train_npz` y las parejas NPZ y JSON requeridas. Agrupa las referencias por productor y asigna alias únicos. |
| `seed_especifica` | Entero o `null` | No | `null` | Semilla entre 0 y 4294967295. Con `null` hereda la semilla global del pipeline. |
| `diagnosticos` | Lista de cadenas | No | `["diagnostico1", "diagnostico2"]` | Uno o ambos diagnósticos, sin duplicados. |
| `generar_mayoritaria` | Booleano | No | `true` | Activa la mayoritaria para cada diagnóstico seleccionado. |
| `backbones` | Lista de cadenas | No | `[]` | Selección sin duplicados entre `resnet50`, `vit_b_16`, `convnext_base` y `dinov2_vitb14`. Puede estar vacía si la mayoritaria está activada. |
| `ponderar_por_paciente` | Booleano | No | `true` | Iguala el peso total de cada paciente dentro de cada diagnóstico. Afecta tanto a la frecuencia mayoritaria como a la pérdida de la sonda. |
| `epocas` | Entero | No | `30` | Número fijo de épocas para cada cabeza. Mayor que cero. |
| `batch_size` | Entero | No | `64` | Tamaño de lote para la extracción de embeddings y el entrenamiento de la cabeza. Mayor que cero. |
| `learning_rate` | Número | No | `0.001` | Tasa de aprendizaje de AdamW. Finita y mayor que cero. |
| `weight_decay` | Número | No | `0.0001` | Regularización de AdamW. Finita y mayor o igual que cero. |
| `dispositivo_calculo` | Cadena | No | `"auto"` | Para las sondas. `auto` elige CUDA si está disponible y CPU en otro caso. `cpu` fuerza CPU y `cuda` exige una GPU CUDA visible para PyTorch. |
| `num_workers` | Entero | No | `0` | Número no negativo de procesos para cargar imágenes durante la extracción. Cero carga en el proceso principal. |

### Salidas

| Clave del artefacto | Formato | Condición de generación | Contenido |
| --- | --- | --- | --- |
| `mayoritaria_<diagnostico>` | JSON (`json`) | Una por diagnóstico seleccionado si `generar_mayoritaria` es `true` y queda al menos una etiqueta válida. | `mayoritaria_<diagnostico>.json` contiene la categoría predicha, el vocabulario, los recuentos, las frecuencias y las reglas de ponderación y desempate. |
| `<backbone>_nn_linear_<diagnostico>` | Checkpoint PyTorch (`pt`) | Uno por combinación seleccionada si hay al menos dos clases válidas observadas en train y se completan el entrenamiento y el guardado. | `<backbone>_nn_linear_<diagnostico>.pt` contiene los pesos de la cabeza de la última época, el vocabulario, las dimensiones, el contrato de imagen y la referencia a los pesos oficiales del backbone. |
| `resumen_baselines` | JSON (`json`) | Siempre previsto. Se intenta escribir aunque falle algún modelo. | `resumen_baselines.json` registra configuración, semilla, dispositivo, entradas y hashes, etiquetas utilizadas y excluidas, modelos, historial de pérdidas y artefactos publicados o fallidos. |

### Ejemplo de configuración

Fragmento para insertar dentro de `experimentos`. Importa el train original y, desde otra ejecución, su NPZ procesado para ResNet-50 y el contrato correspondiente. Sustituye las rutas, los IDs de origen y las claves de origen por los de tus ejecuciones. El [ejemplo completo del repositorio](../../configuraciones/ejemplo_baselines.json) incluye también DINOv2.

```json
{
  "1": {
    "id": 1,
    "type": "importar_artefactos",
    "ruta_run_origen": "../Resultados_Experimentos/run_particiones",
    "id_experimento_origen": 1,
    "artefactos_a_importar": [
      {"clave_origen": "train", "clave_salida": "train_npz", "tipo": "npz"}
    ]
  },
  "2": {
    "id": 2,
    "type": "importar_artefactos",
    "ruta_run_origen": "../Resultados_Experimentos/run_preprocesamiento_resnet50",
    "id_experimento_origen": 1,
    "artefactos_a_importar": [
      {"clave_origen": "train_procesado", "clave_salida": "train_resnet50_npz", "tipo": "npz"},
      {"clave_origen": "contrato_train", "clave_salida": "preprocesamiento_resnet50", "tipo": "json"}
    ]
  },
  "3": {
    "id": 3,
    "type": "baselines",
    "diagnosticos": ["diagnostico1", "diagnostico2"],
    "generar_mayoritaria": true,
    "backbones": ["resnet50"],
    "ponderar_por_paciente": true,
    "epocas": 10,
    "batch_size": 32,
    "dependencias": [
      {"id_experimento": 1, "artefactos": [{"clave": "train_npz"}]},
      {
        "id_experimento": 2,
        "artefactos": [{"clave": "train_resnet50_npz"}, {"clave": "preprocesamiento_resnet50"}]
      }
    ]
  }
}
```

### Ejemplo de uso o interpretación

Si ambos diagnósticos tienen al menos dos clases válidas, el ejemplo genera dos JSON de mayoritaria, dos checkpoints de ResNet-50 y el resumen. Para aplicar la mayoritaria, usa `categoria_mayoritaria` como predicción constante. En el resumen, `perdida_ultima_epoca` es la media ponderada de las pérdidas observadas en los lotes mientras se actualizaba la cabeza en esa época. Describe la optimización sobre train.

Para reutilizar una sonda, carga su archivo `.pt` con `cargarCheckpoint` de `src.utils.utils_entrenamiento`. Devuelve el backbone, la cabeza y sus metadatos. El orden de las puntuaciones corresponde al `vocabulario` guardado. Aplica a las imágenes nuevas el mismo perfil de preprocesamiento.

### Consideraciones importantes

- Se descartan por separado las etiquetas ausentes o inválidas de cada diagnóstico. Para `diagnostico1`, el vocabulario es `no_cicatricial` y `cicatricial`. Para `diagnostico2`, el vocabulario se construye exclusivamente con los subtipos válidos observados en train, en orden lexicográfico descendente. El checkpoint guarda ese orden para recuperar los índices de clase. En caso de empate, la mayoritaria elige la primera categoría del vocabulario.
- Con ponderación, cada imagen válida aporta el inverso del número de imágenes válidas de su paciente para ese diagnóstico. Si falta el ID en una fila con etiqueta válida, fallan los modelos de ese diagnóstico. Con `false`, todas las imágenes válidas pesan igual y se admiten IDs ausentes. Un ID estructuralmente inválido en el NPZ canónico impide generar modelos.
- Un diagnóstico sin etiquetas válidas impide generar sus modelos. Si tiene una sola clase válida, puede generar la mayoritaria. Un preprocesamiento incorrecto afecta a las sondas del backbone correspondiente. Consulta `artefactos_fallidos` en el resumen y la política de resultados del pipeline.
- El entrenamiento puede descargar los pesos oficiales si faltan en la caché. Para restaurar un checkpoint de formato 2, ten preparado el archivo oficial indicado en sus metadatos en `checkpoints/` bajo `torch.hub.get_dir()`. La restauración lee la caché local, verifica el SHA-256 completo y comprueba la versión de Torchvision registrada para sus modelos. Para DINOv2 también requiere el código local de la revisión fijada. En otro equipo o clúster puedes seleccionar la caché preparada con `torch.hub.set_dir()`.

## ExperimentoCompararModelosCongelados

Tipo JSON `comparar_modelos_congelados`. Compara predictores diagnósticos por imagen mediante búsqueda en rejilla y validación cruzada de K folds dentro de la partición de desarrollo T. Una **entrada de backbone** identifica la arquitectura, los pesos y el preprocesamiento de sus folds. Una **configuración** combina esa entrada con un clasificador y sus hiperparámetros. Un **modelo por fold** es la cabeza concreta que se entrena desde cero para una configuración y se evalúa en el fold reservado. El ranking compara configuraciones.

### Entradas y dependencias

El contrato heredado recibe pares NPZ de folds preparados con `preprocesar_imagenes`, procedentes de una división por paciente de alopecIA. Declara por entrada el mismo número de folds, en el mismo orden y a partir de la misma partición original. Cada elemento de `folds` contiene los alias `npz` y `preprocesamiento`, que apuntan respectivamente a `dataset_preprocesado` y `configuracion_preprocesamiento`. Los alias deben aparecer en `dependencias`. Las entradas equivalentes pueden usar los mismos alias.

El contrato JSON determina los pesos compatibles, la geometría y la normalización. Para comparar checkpoints oficiales compatibles de una arquitectura, selecciona el perfil `pesos` en el productor de cada fold. Por ejemplo, ResNet-50 admite `IMAGENET1K_V1` e `IMAGENET1K_V2`. Una entrada mantiene el mismo perfil en todos sus folds. Varias entradas pueden compartir arquitectura y usar distintos pesos o geometrías.

El experimento compara por posición el tamaño, los pacientes, las etiquetas clínicas y, cuando hay procedencia, las rutas y huellas originales. Para contratos históricos que carecen de identidad verificable, se requiere conservar el orden de las filas y el resumen registra la comprobación disponible. Dentro de cada entrada, los pacientes y las rutas procesadas deben ser disjuntos. También se comprueban las rutas originales con la procedencia disponible y los SHA-256 publicados de las imágenes originales. Una copia exacta puede detectarse aunque cambien el paciente y el nombre, sin abrir los originales. Si un contrato histórico carece de hashes, la comprobación se limita a las identidades que permite establecer su procedencia. Los folds pueden registrar distintos dispositivos. Si comparten un identificador de perfil de recorte, su definición debe ser coherente en todos los folds donde aparezca. Los NPZ deben contener etiquetas válidas para el diagnóstico elegido y cada conjunto de entrenamiento debe contener todas las clases. El mapping original a experimental se lee de `metadata.clases_experimentales` de cada artefacto.

### Parámetros

| Parámetro | Predeterminado | Uso |
| --- | --- | --- |
| `diagnostico` | Obligatorio | `diagnostico1` o `diagnostico2`. |
| `backbones` | Obligatorio | Una o más entradas con `id` único, `backbone`, `folds` y `batch_size_embeddings` opcional. El identificador admite minúsculas ASCII, dígitos, guiones y guiones bajos, con un máximo de 48 caracteres. |
| `clasificadores` | `[{"tipo":"linear"}]` | Uno o más espacios de arquitecturas Linear o MLP. |
| `grid_entrenamiento` | Tabla inferior | Listas de valores de entrenamiento, balanceo y ponderación. |
| `optimizador` | `{"tipo":"adamw"}` | Optimizador común de la ejecución. |
| `evaluacion` | AUROC y todas las métricas activas | Selecciona la métrica de ranking y habilita métricas individuales. |
| `guardado_modelos` | `{"estrategia":"mejores_por_backbone","top_k":1}` | Política de conservación de checkpoints. |
| `dispositivo_calculo` | `"auto"` | CUDA si está disponible, CPU en otro caso. Acepta `"cpu"` y `"cuda"`. |
| `batch_size_embeddings` | `16` | Tamaño positivo de lote para la extracción. Una entrada puede sobrescribirlo. |
| `num_workers` | `0` | Procesos de lectura de imágenes durante la extracción. |
| `guardar_embeddings` | `false` | Publica el NPZ de embeddings de cada entrada. |
| `graficos` | `{"habilitado":true,"max_configuraciones":20}` | Activa las figuras y acota las configuraciones que se visualizan. |
| `seed_especifica` | `null` | Hereda la semilla global del pipeline. |
| `dependencias` | Obligatorio | Pares de artefactos NPZ y JSON de los folds. |

Linear usa una capa `nn.Linear` con bias. MLP aplica Linear, LayerNorm opcional, activación y dropout en cada capa oculta, con una última capa lineal de logits. Se configura con `tipo: "mlp"` y listas de `capas_ocultas` (por defecto `[[128]]`), `activacion` (`["relu"]`), `dropout` (`[0.0]`), `normalizacion` (`["ninguna"]`) y `bias` (`[true]`). Cada lista interior de `capas_ocultas` describe una arquitectura completa. Se admiten `relu`, `gelu`, `leaky_relu`, `silu`, `tanh` y las normalizaciones `ninguna` y `layer_norm`. El dropout admite valores en `[0, 1)`. El ajuste de bias afecta a todas las capas lineales del MLP.

| Eje de `grid_entrenamiento` | Predeterminado |
| --- | --- |
| `learning_rate` | `[0.001]` |
| `weight_decay` | `[0.0001]` |
| `epocas` | `[30]` |
| `batch_size` | `[64]` |
| `ponderar_por_paciente` | `[true]` |
| `balancear_clases` | `[false]` |

La rejilla expande el producto cartesiano de las entradas, las arquitecturas aplicables a cada tipo y los ejes de entrenamiento. Usa `"epocas": [30]` para fijar la duración o `"epocas": [10, 30, 50]` para compararla. Se conserva la primera aparición de los valores o arquitecturas repetidos. Los identificadores `c001`, `c002`, etc. son locales al plan y dependen del orden de sus opciones.

El optimizador es global. `adamw` y `adam` admiten `betas` (por defecto `[0.9, 0.999]`), `eps` (`1e-8`) y `amsgrad` (`false`). `sgd` admite `momentum` (`0.0`), `dampening` (`0.0`) y `nesterov` (`false`). `rmsprop` admite `alpha` (`0.99`), `eps` (`1e-8`), `momentum` (`0.0`) y `centered` (`false`). La rejilla solo varía su tasa y decaimiento. Se aplica la semántica de PyTorch para `weight_decay`, incluido el decaimiento desacoplado de AdamW.

### Entrenamiento, evaluación y ranking

El backbone se ejecuta congelado, en modo de evaluación y sin gradientes. Solo se aplica la transformación numérica del contrato. Los embeddings se guardan en memoria de CPU y se reutilizan entre configuraciones y folds. Las entradas que comparten perfil, rutas, orden y huellas procesadas reutilizan la misma extracción, con el batch de la primera entrada del grupo. El tiempo de extracción se registra una sola vez por grupo en el resumen.

Cada fold usa K−1 folds de entrenamiento. La semilla es la base más el índice de fold de base cero, módulo 2³², común a todas las configuraciones. Cada modelo inicializa su propia cabeza y optimizador. Se entrena durante todas las épocas indicadas y se registra una pérdida de entrenamiento por época. La evaluación se realiza una vez, con los pesos finales. No hay early stopping.

La pérdida es entropía cruzada por imagen. La ponderación por paciente divide el peso de cada imagen por el número de imágenes de su paciente en el entrenamiento. El balanceo divide ese peso por la masa efectiva de su clase después de aplicar la ponderación, si está activa. Los pesos tienen media global 1. Si cada paciente pertenece a una única clase experimental, activar ambas opciones iguala la contribución de los pacientes dentro de cada clase y la de las clases entre sí. Las métricas se calculan por imagen sin esos pesos.

El vocabulario es fijo. `diagnostico1` conserva el orden canónico y aplica las agrupaciones declaradas. `diagnostico2` utiliza el orden de subtipos del framework sobre las clases experimentales observadas. Las probabilidades son softmax y argmax elige el primer índice si hay empate. Las métricas por clase tratan cada clase identificada como positiva en su cálculo One-vs-Rest. No se ajustan umbrales ni calibradores.

`evaluacion.metrica_seleccion` acepta cualquier [métrica compartida](#salidas-y-gráficos) habilitada con escalar global o reducción macro, salvo VPN y matriz de confusión, que carecen de un escalar de ranking. Los interruptores `evaluacion.calcular_<métrica>` son los mismos que usa `evaluar_clasificadores`. Los JSON guardan los resultados individuales, los valores por fold, su media, desviación estándar muestral, mínimo, máximo y número de folds definidos. Se agregan por clase en orden de vocabulario y se suman las matrices de confusión absolutas. Los valores indefinidos son `null`. La desviación entre folds describe la variabilidad y no es un intervalo de confianza.

La media de la métrica seleccionada ordena el ranking global y los grupos por entrada y por entrada y tipo de cabeza. Solo son elegibles las configuraciones con todos los folds evaluados y una métrica de selección definida en cada uno. Los empates exactos se marcan y se ordenan por identificador local.

### Checkpoints y salidas previstas

| Estrategia | Clave de ejemplo | Modelos conservados |
| --- | --- | --- |
| `ninguno` | — | Sin checkpoints. |
| `todos` | `modelo_c007_f03` | Un PT por entrenamiento completado. |
| `mejores_globales` | `modelo_global_top01_f03` | Todos los folds de las primeras `top_k` configuraciones globales válidas. |
| `mejores_por_backbone` | `modelo_resnet50_directo_top01_f03` | Todos los folds de las primeras `top_k` configuraciones válidas de cada entrada. |
| `mejores_por_backbone_clasificador` | `modelo_resnet50_directo_mlp_top01_f03` | Todos los folds de las primeras `top_k` configuraciones válidas de cada entrada y tipo. |

`top_k` es un entero positivo y solo se aplica a las estrategias de ranking. La planificación limita cada grupo a sus configuraciones posibles. La selección provisional conserva los pesos de las candidatas y elimina los desplazados. El PT final y su descriptor identifican la configuración, el fold y la posición que ocupa. El DAG puede enlazar esa clave antes de que se conozca la configuración concreta.

Los checkpoints son PT v3, con `metadata.clasificador` y `estado_cabeza`. Guardan el contrato de entrada, la referencia exacta a los pesos oficiales, el vocabulario, el mapping, la semilla y las fuentes de entrenamiento y validación. `evaluar_clasificadores` los consume con el alias `modelo`. La restauración requiere el archivo oficial en la caché de PyTorch y comprueba su SHA-256. DINOv2 también requiere su revisión de código fijada. Los checkpoints diagnósticos lineales anteriores siguen siendo compatibles.

| Carpeta | Archivos |
| --- | --- |
| `01_resultados_modelos/` | `resultados_folds.csv`, con una fila por configuración y fold, y `modelos/*.pt` según la política. |
| `02_resultados_configuraciones/` | `resultados_cNNN.json`, `predicciones_oof_cNNN.npz` y, opcionalmente, `embeddings/embeddings_<entrada>.npz`. |
| `03_comparacion_global/` | `ranking_configuraciones.csv` y `resumen_comparacion.json`, con tiempos, posiciones, mejores configuraciones, incidencias y referencias de artefactos. |
| `04_figuras/` | `ranking_configuraciones.png`, `backbones_clasificadores.png`, `rendimiento_folds.png` y `curvas_entrenamiento.png`. Son archivos auxiliares que no se registran como artefactos. En el mapa de calor, N/D indica que no hay una configuración válida para esa celda y un guion indica que el resultado queda fuera del límite visual. |

Las claves de artefacto coinciden con el nombre de archivo sin extensión. Con N configuraciones y K folds se prevén 2N+3 salidas base, los PT previstos por la política y un NPZ opcional por entrada. Un fallo de fold conserva los detalles y OOF disponibles. Los PT de posiciones vacantes y los NPZ sin ninguna predicción se declaran como artefactos fallidos. Una incoherencia de las entradas invalida la comparación antes de entrenar.

### Predicciones OOF y embeddings

Cada NPZ OOF conserva la estructura v1 de `evaluar_clasificadores` con una sola serie en el eje de modelos. Esa serie representa una configuración. Los campos `fold_validacion` e `id_modelo` identifican la cabeza que predijo cada fila, y `rutas_imagenes_originales` identifica la imagen de origen cuando la procedencia está disponible. Si los folds se completan, cada imagen aparece una vez. Los parciales conservan las filas de los folds evaluados y se identifican con `metadata.oof_completa: false`. Los logits, probabilidades, etiquetas y orden de clases siguen el formato de predicciones v1. El mapping, las raíces de imágenes y las fuentes están en los metadatos.

Los metadatos OOF incluyen `id_configuracion`, arquitectura del `clasificador`, `hiperparametros`, `optimizador`, `semilla_base`, `semillas_folds` y la lista de `folds`. Las claves de `semillas_folds` son los números de fold en formato de texto. Estos campos permiten describir y comparar configuraciones sin depender del JSON de resultados ni de los pesos de sus cabezas.

El NPZ de embeddings contiene una matriz `embeddings` de forma imágenes por dimensión, `vocabulario` y los arrays de identificación, rutas, etiquetas, pacientes y folds. Su descriptor registra las fuentes, pesos, preprocesamiento y mapping. Es un formato específico de embeddings separado del NPZ canónico.

Estas métricas sirven para desarrollar y seleccionar configuraciones dentro de T. Las OOF proceden de distintos modelos y pueden servir para analizar errores y realizar comparaciones pareadas. La estimación independiente de rendimiento y la calibración del predictor final requieren los conjuntos y predictores de sus respectivas fases.

### Ejemplo de configuración

El [JSON de ejemplo](../../configuraciones/ejemplo_comparar_modelos_congelados.json) reserva T y V, divide T en dos folds, compara dos entradas ResNet-50 con pesos y geometrías distintos y prueba Linear y MLP con dos tasas de aprendizaje. Declara 8 configuraciones, 16 entrenamientos y 23 artefactos previstos. Ajusta `ruta_dataset` a un dataset con estructura canónica.

```bash
python main.py --config configuraciones/ejemplo_comparar_modelos_congelados.json --check
python main.py --config configuraciones/ejemplo_comparar_modelos_congelados.json
```

---


## ExperimentoCompararEnsembles

`type: "comparar_ensembles"`

### Qué hace

Compara ensembles de diagnóstico por imagen en la fase de desarrollo sobre T del protocolo B2. En cada fold usa las probabilidades OOF de los miembros entrenados sin ese fold. Admite cambios de backbone, arquitectura del clasificador, semilla, hiperparámetros y preprocesamiento, y cualquier productor futuro que publique el mismo contrato. La comparación funciona sin imágenes, embeddings, NPZ de los folds, checkpoints PT, inferencia, entrenamiento ni calibración.

El ranking orienta la selección para las fases posteriores. El rendimiento observado corresponde a la comparación de desarrollo. La construcción de un predictor definitivo sobre todo T, la selección en V, la calibración en C y las evaluaciones independientes en I y E corresponden a sus etapas respectivas.

### Entradas y alineación

Declara un alias de dependencia de tipo `npz` por predictor. El NPZ usa el [formato de predicciones v1](#formato-de-predicciones-v1), con un solo predictor, eje de modelos de longitud uno, `fold_validacion`, rutas originales, pacientes, etiquetas clínicas y experimentales e índices respecto al vocabulario. Los metadatos identifican diagnóstico, mapping, unidad `imagen`, vocabulario y `oof_completa: true`. La arquitectura, el optimizador, los hiperparámetros y las semillas se muestran si el productor los publica. Los OOF históricos pueden aportar menos información descriptiva.

| Comprobación | Criterio |
| --- | --- |
| Cohorte | Mismo diagnóstico, mapping efectivo del diagnóstico, clases, folds y número de imágenes por fold. El paciente, las dos etiquetas y el fold deben coincidir para cada imagen. |
| Identidad | Rutas originales únicas, normalizadas a partir de la raíz publicada cuando existe. Los SHA-256 publicados del NPZ original de cada fold deben ser coherentes. Dos raíces de origen distintas requieren un SHA-256 del NPZ original en común. |
| OOF históricos | Para un fold con rutas originales vacías se requieren rutas procesadas inequívocas y evidencia del mismo NPZ procesado, mediante su SHA-256 y una raíz común o la identidad del artefacto cuando falta la raíz. |
| Orden | Las filas se reordenan respecto al candidato con más rutas originales disponibles, con desempate por ID. Las columnas se alinean respecto a su vocabulario. |
| Duplicados | La identidad de la salida se verifica por ruta o procedencia de importación. Dos ejecuciones independientes pueden producir las mismas probabilidades. |

El lector valida las dimensiones, los índices y la distribución de probabilidades. Descarta los OOF incompletos o inválidos y bloquea sus ensembles. Si los candidatos completos restantes discrepan y la cohorte común es indeterminada, el informe registra las incompatibilidades y el ranking queda sin posiciones. La política `blando` permite conservar las salidas parciales válidas y el motor aplica las demás políticas habituales.

### Parámetros

| Parámetro | Requisito o valor por defecto |
| --- | --- |
| `predictores` | Lista obligatoria de al menos dos objetos con `id` y `predicciones_oof`. El valor de `predicciones_oof` es un alias de `dependencias`. |
| `ensembles_explicitos` | Lista de objetos con `id` y al menos dos `miembros` distintos. Por defecto, lista vacía. |
| `combinaciones_automaticas` | Bloque opcional con `numero_predictores`, por ejemplo `[2, 3]`. Cada tamaño debe estar entre dos y el número de candidatos. Los tamaños repetidos se consolidan. |
| `evaluacion` | `metrica_seleccion: "auroc"`. Las doce métricas de clasificación compartidas, `calcular_brier_score` y `calcular_nll` están activadas por defecto en este experimento. Cada opción `calcular_*` puede desactivarse. |
| `graficos` | `habilitado: true` y `max_configuraciones: 20`. El límite se aplica a cada figura. |

Puedes usar ambas modalidades juntas. Los conjuntos de miembros son equivalentes bajo cualquier permutación. Se conserva la primera definición explícita de cada conjunto antes de enumerar las combinaciones automáticas con IDs `e001`, `e002`, etc. Los IDs deben ser únicos entre predictores y ensembles y ajustarse a `^[a-z0-9][a-z0-9_-]*$` con hasta 48 caracteres. `folds` se reserva como ID de ensemble por la clave `resultados_folds`. El número de combinaciones crece con los tamaños solicitados. El experimento anuncia el total y emite un aviso a partir de 100 ensembles, sin limitar la evaluación.

### Votación, métricas y diversidad

- La votación `soft_voting` promedia por clase los vectores completos de `probabilidades_originales` con el mismo peso. El ensemble y sus referencias individuales predicen por `argmax` en el vocabulario común.
- La evaluación comparte las reducciones de `evaluar_clasificadores`. Los agregados de CV guardan los valores por fold, media, desviación estándar muestral, mínimo, máximo y número de folds válidos. Los JSON conservan los resultados por clase y las matrices de confusión por fold y sumadas. Las métricas OOF conjuntas se calculan sobre todas las filas y se identifican por separado. La desviación estándar entre folds es descriptiva.
- El Brier Score multiclase promedia la suma de errores cuadrados por clase frente al vector one-hot, con escala de 0 a 2. En binario, esta convención equivale al doble de la formulación con la clase positiva. El NLL promedia `-log(max(p_real, 1e-15))`. El piso solo se aplica dentro del logaritmo. Ambos se minimizan y miden la calidad probabilística.
- El ranking usa la media por fold de la métrica principal y su dirección de optimización. Requiere que esté definida en todos los folds. Registra empates exactos y los resuelve por ID. Incluye posiciones globales y entre ensembles, mejores candidatos y la mejora respecto al mejor miembro individual comparable. Una mejora positiva siempre favorece al ensemble.
- La diversidad usa el total de imágenes OOF como denominador del desacuerdo de clases y de la coincidencia de errores simultáneos (`double-fault`). Pearson compara probabilidades de la misma clase y conserva el valor por clase y la media de los valores definidos. Las correlaciones de probabilidades constantes se guardan como `null`. Cada ensemble resume los pares distintos de sus miembros. La diversidad es descriptiva y el ranking utiliza la métrica principal.

Brier Score y NLL se pueden activar también en `comparar_modelos_congelados`, `evaluar_clasificadores` y la evaluación de características por clasificación. En esos experimentos están desactivados por defecto. El contrato común `EvaluacionComparativa` valida la métrica principal de los experimentos de comparación.

### Salidas

| Directorio | Archivos |
| --- | --- |
| `01_resultados_folds` | `resultados_folds.csv`, una fila por candidato y fold disponible, con métricas, recuentos, estado y referencias. |
| `02_resultados_ensembles` | `resultados_{id}.json` con composición, métricas, diversidad, ranking e incidencias. `predicciones_oof_{id}.npz` para cada ensemble evaluado con OOF válidos. |
| `03_comparacion_global` | `ranking_ensembles.csv` y `resumen_comparacion.json`, con resultados individuales, rankings, cohorte, matrices de diversidad y referencias a los artefactos. |
| `04_figuras` | `ranking_ensembles.png`, `comparacion_individuales_ensembles.png`, `rendimiento_folds.png` y `desacuerdo_predictores.png` si las figuras están activadas. |

Las salidas previstas suman `2 × ensembles distintos + 3`. Las figuras son auxiliares y se excluyen del registro de artefactos. Para un ensemble bloqueado se publica su JSON de diagnóstico y se registra su NPZ como fallido. Un ensemble evaluado con métrica principal indefinida conserva su NPZ.

El OOF del ensemble conserva las filas de referencia, el vocabulario común y las probabilidades agregadas en `probabilidades_originales` y `probabilidades_finales`. Representa los logits ausentes con `logits_disponibles = [False]` y valores NaN. `rutas_imagenes` y `rutas_imagenes_modelos` contienen las rutas de la referencia, identificada en `rutas_imagenes_referencia`. Los metadatos conservan los distintos preprocesamientos, configuraciones, referencias OOF y SHA-256 de los miembros. Los NPZ individuales se consultan en sus ubicaciones originales o importadas.

### Ejemplo de configuración

[ejemplo_comparar_ensembles.json](../../configuraciones/ejemplo_comparar_ensembles.json) importa OOF de dos ejecuciones de [comparar modelos congelados](#experimentocompararmodeloscongelados). Usa los mismos folds y configuraciones de ese ejemplo con `seed_especifica` 42 y 123, respectivamente. Configura `ruta_run_origen` y las claves solicitadas con los valores de tus ejecuciones. También puedes declarar una dependencia directa del productor dentro del mismo pipeline.

El ejemplo evalúa cuatro predictores y anuncia 25 artefactos para once ensembles. Declara dos composiciones explícitas y genera diez automáticas, con un conjunto repetido. Puedes comprobar su configuración y el DAG con `python main.py --config configuraciones/ejemplo_comparar_ensembles.json --check`.

## ExperimentoEvaluarClasificadores

**Tipo** `evaluar_clasificadores`. [Implementación](evaluacion_clasificadores/evaluar_clasificadores.py).

### Qué hace

Evalúa un predictor diagnóstico existente y, opcionalmente, lo compara con otros predictores sobre las mismas unidades. El modelo principal aporta el diagnóstico, el mapping clínico y el orden del vocabulario. Actualmente la unidad es la imagen. Se evalúan clasificadores binarios y multiclase con igual peso por imagen.

### Entradas

| Alias | Tipo | Contenido |
| --- | --- | --- |
| `modelo` | `json` o `pt` | Predictor principal obligatorio. |
| `evaluacion_npz` | `npz` | Conjunto de evaluación obligatorio, en el [contrato canónico](#npz-canónico). |
| `evaluacion_preprocesamiento` | `json` | Contrato del NPZ común. Se exige en ejecución para cada predictor de imágenes que utilice ese NPZ. |
| `baseline_<nombre>` | `json` o `pt` | Predictor de referencia opcional. Se admite cualquier número de alias distintos. |
| `evaluacion_baseline_<nombre>_npz` | `npz` | Conjunto específico para un baseline declarado. Por defecto utiliza `evaluacion_npz`. |
| `evaluacion_baseline_<nombre>_preprocesamiento` | `json` | Contrato del NPZ específico. Solo se admite si también se declara ese NPZ. Se exige si el baseline utiliza imágenes. |
| `calibrador`, `calibrador_baseline_<nombre>` | `json` | Calibrador externo vinculado al modelo indicado. |
| `umbral`, `umbral_baseline_<nombre>` | `json` | Regla binaria externa vinculada al modelo indicado. |

Las clases se interpretan con el mismo lector que usa el entrenamiento. Para D2, un mapping como `{"FAGA": "AGA", "MAGA": "AGA"}` agrupa esas etiquetas sin alterar el NPZ. El mapping de evaluación, si se publica para el diagnóstico seleccionado, debe ser semánticamente equivalente al del modelo. Los modelos históricos sin mapping usan las etiquetas clínicas interpretadas directamente. Las etiquetas ausentes, inválidas o fuera del vocabulario producen un error con el número de filas afectadas. Las clases del vocabulario se mantienen aunque falten en evaluación. Cada baseline debe compartir el diagnóstico, la unidad, las agrupaciones y el conjunto de clases. Su orden puede diferir.

Cada fila debe tener un `id_paciente` válido según la interpretación de metadatos del NPZ canónico. Un identificador ausente o inválido detiene la evaluación antes de generar predicciones. Varias imágenes pueden compartir el identificador de un mismo paciente.

Los NPZ con rutas distintas deben preservar las filas y su orden. Se comprueban todos los metadatos canónicos fila a fila. Cuando hay información de origen en el descriptor, se utiliza `procedencia.rutas_origen_por_procesada`. También se contrastan las rutas y los nombres deterministas que publica el preprocesador. Si la información disponible solo permite comprobar el orden de los metadatos, el resumen registra la limitación. En ese caso, dos imágenes del mismo paciente con metadatos idénticos podrían intercambiarse sin ser detectadas. Las rutas relativas comunes en raíces diferentes tampoco certifican los bytes de las imágenes.

La compatibilidad requiere resolución, formato de píxel, operaciones geométricas, interpolación, padding y normalización compatibles. La política de recorte del marco y los valores de sus perfiles compartidos deben coincidir. Los perfiles adicionales de un conjunto son admisibles. Las rutas, los hashes propios de cada conjunto, las versiones de bibliotecas y la identidad de los pesos pueden diferir si el tratamiento coincide. Para contratos históricos se usan la geometría y las operaciones que declaran y las convenciones del lector, como el escalado uint8 y el recorte central con lado corto. Una operación ausente que no pueda deducirse de esas convenciones impide acreditar la compatibilidad.

### Predictores, calibradores y regla de decisión

El JSON de clase mayoritaria de formato 1 asigna probabilidad 1 a su categoría guardada. Los checkpoints de cabeza lineal diagnóstica admiten el formato 1 con estado completo y el formato 2 con referencia a pesos oficiales. El formato 3 admite cabezas Linear y MLP mediante `metadata.clasificador` y conserva `metadata`, `estado_cabeza` y la configuración del backbone, exige `metadata.unidad_prediccion` y permite un `estado_backbone` completo o una referencia a los pesos. Un estado completo puede contener los pesos finales de un backbone ajustado. Los estados de optimizador, scheduler e historial se omiten en la inferencia.

`metadata.tipo_modelo` y `metadata.backbone` identifican la arquitectura. Los componentes adicionales de inferencia se declaran por nombre en el mapa opcional `metadata.componentes_inferencia`. Cualquier componente adicional activo, como LoRA, VPT o un agregador neuronal, se rechaza antes de restaurar el modelo. Una entrada con valor `null`, `false` o un objeto con `"activo": false` se considera desactivada. Los campos activos sin una función reconocida también se rechazan, tanto en el checkpoint como en `metadata`. Los datos auxiliares libres pueden guardarse en `entrenamiento` o `metadata_entrenamiento`. Estos bloques y los campos reconocidos de optimización, historial e hiperparámetros se omiten durante la inferencia.

`cargarPredictor()` de `utils_modelos.py` restaura los módulos conocidos y verifica las referencias de pesos según la política de caché de [baselines](#experimentobaselines). El dispositivo se selecciona según los parámetros de ejecución. La mayoritaria funciona en CPU y sus predicciones solo requieren las filas del NPZ. El predictor neuronal decodifica las imágenes por lotes, convierte a RGB si hace falta, escala a `[0, 1]` y normaliza con el contrato incluido en el checkpoint. El predictor mayoritario se puede evaluar con un NPZ canónico y sin un JSON de preprocesamiento. Para los predictores neuronales, el evaluador verifica el SHA-256 del NPZ contra su contrato, resuelve la raíz de ese par y contrasta el tratamiento con el checkpoint antes de inferir. Cada baseline aplica esa comprobación a su propio par de entradas o al par común cuando comparte el NPZ. El resumen registra las fuentes utilizadas y el SHA-256 del JSON.

`PredictorBase.predecir()` entrega los identificadores de las unidades, el vocabulario interno, las probabilidades originales y los logits disponibles. `CalibradorBase` define `ajustar()` para otros experimentos y `calibrar()` para inferencia. El contrato de calibración v1 contiene `tipo_calibrador`, `tipo_entrada`, `predictor`, `parametros` y `procedencia_ajuste`. El bloque `predictor` indica `sha256_predictor`, `diagnostico`, `vocabulario` en orden interno y `unidad_prediccion`. La huella incluye el comportamiento de la mayoritaria o la arquitectura, los estados y la referencia de pesos efectivos. Mantiene su valor al añadir el calibrador o la regla al checkpoint. Los métodos concretos se incorporan al registro de constructores de `utils_calibracion.py`. En esta versión el registro de métodos concretos está vacío.

Los dos contratos opcionales se pueden incluir como `calibrador` y `regla_decision` en el checkpoint o su `metadata`, o en sendos JSON externos. Un componente interno y externo del mismo tipo produce un error. La calibración se aplica una sola vez en el orden del predictor. Un método que requiera logits necesita un predictor que los produzca.

La regla implícita es argmax, con empate a favor de la primera clase del vocabulario interno. Una regla explícita v1 declara `metodo: "threshold_binario"`, `predictor`, `clase_positiva`, `umbral` en `[0, 1]`, `operador` (`>=` o `>`) y `espacio` (`probabilidades_originales` o `probabilidades_calibradas`). El bloque `predictor` se puede obtener con `cargarPredictor(artefacto, "cpu").identidad.model_dump(mode="json")`. El espacio calibrado exige el `sha256_calibrador` del calibrador efectivo, calculado sobre su contrato JSON canónico. La clase positiva se busca por nombre. Los umbrales se aplican después de calibrar. Un cambio de espacio, clase, predictor o calibrador exige una regla compatible. Después de decidir, las columnas de salidas y los índices se alinean al vocabulario del modelo principal.

### Parámetros

| Parámetro | Valor por defecto | Uso |
| --- | --- | --- |
| `batch_size` | `32` | Tamaño positivo de lote para la inferencia neuronal. |
| `dispositivo_calculo` | `"auto"` | CUDA cuando está disponible y CPU en otro caso. También acepta `"cpu"` y `"cuda"`. |
| `num_workers` | `0` | Procesos de lectura de imágenes. Cero carga en el proceso principal. |
| `modalidades_evaluacion` | `["imagen"]` | Una o más modalidades distintas de la tabla siguiente. |
| `bootstrap` | `null` | Opciones de intervalos y comparaciones apareadas. |
| `calcular_<métrica>` | `true` | Un interruptor para cada clave de métrica de la tabla de salidas. |
| `seed_especifica` | `null` | Hereda la semilla global del pipeline. |
| `dependencias` | Obligatorio | Declara al menos los dos alias requeridos. |

### Salidas y gráficos

Se prevén 14 artefactos con las doce métricas predeterminadas. `predicciones` y `resumen_evaluacion` se prevén siempre. Cada métrica habilitada añade un JSON v1 con los resultados de los modelos disponibles, el vocabulario, diagnóstico y estado de la comparación. `paciente_agregado` declara además `predicciones_paciente`. Las figuras PNG se guardan en `graficos/`. El parámetro `mostrar_imagenes` controla su visualización durante la ejecución. Las dependencias del DAG consumen los JSON o NPZ.

| Clave del JSON | Resultados | Figuras |
| --- | --- | --- |
| `accuracy`, `balanced_accuracy`, `mcc` | Un valor global por modelo. | Barras comparativas. |
| `precision`, `recall`, `especificidad`, `f1`, `average_precision` | Por clase y macro. | Barras agrupadas por clase y modelo, con el macro. |
| `auroc`, `auprc` | Áreas por clase y macro, coordenadas, umbrales y punto operativo si es definible. | Curvas superpuestas por clase y barras de áreas, con el macro. |
| `vpn` | Valor predictivo negativo por clase. | Barras agrupadas por clase y modelo. |
| `matriz_confusion` | Recuentos absolutos y proporciones por clase real. | Mapas de calor de ambas matrices para cada modelo. |
| `resumen_evaluacion` | Configuración, fuentes y SHA-256, modelos, muestras, métricas, figuras, tiempos, dispositivo, incidencias y publicaciones. | `comparativa_general.png` reúne los resultados globales y macro ya calculados, si existen. |

Las métricas por clase utilizan One-vs-Rest. Accuracy mide la proporción de aciertos y balanced accuracy promedia las sensibilidades de todo el vocabulario. Con verdaderos positivos `VP`, falsos positivos `FP`, falsos negativos `FN` y verdaderos negativos `VN`, la precisión es `VP/(VP+FP)`, la sensibilidad `VP/(VP+FN)`, la especificidad `VN/(VN+FP)`, el F1 `2·VP/(2·VP+FP+FN)` y el VPN `VN/(VN+FN)`.

AUROC y las métricas PR usan las probabilidades finales. ROC integra tasa de verdaderos positivos frente a tasa de falsos positivos y toma como referencia la diagonal. AUPRC trapezoidal integra precisión frente a sensibilidad por trapecios, con el extremo de precisión 1 y sensibilidad 0. Average Precision pondera la precisión de cada escalón por el incremento de sensibilidad. Con puntuaciones constantes y prevalencia positiva `p`, AUPRC trapezoidal puede dar `(1+p)/2` mientras Average Precision da `p`. Para estudiar la discriminación frente a referencias constantes, utiliza Average Precision y la prevalencia de la población evaluada, ponderada cuando corresponde. La curva PR identifica los dos valores, la prevalencia y las puntuaciones constantes.

La leyenda de cada curva identifica el punto operativo calculado a partir de las decisiones finales y distingue entre argmax y umbral binario. En multiclase, el punto de argmax puede quedar fuera de la curva One-vs-Rest. La curva se obtiene al variar un umbral sobre la puntuación de una sola clase, mientras que argmax compara a la vez las puntuaciones de todas las clases.

Los denominadores cero y las filas normalizadas sin muestras generan `null` en el JSON y N/D en los gráficos. ROC requiere positivos y negativos, mientras que AUPRC y Average Precision requieren positivos. Un macro se marca como indefinido si alguna clase necesaria es indefinida. El JSON registra los motivos. El MCC multiclase usa la convención de scikit-learn y devuelve 0 si el denominador se anula. En ROC, el primer umbral `null` representa el extremo superior infinito. En PR, el punto sintético de precisión 1 y sensibilidad 0 carece de umbral.

### Modalidades y soporte por paciente

| Modalidad | Población y contribución |
| --- | --- |
| `imagen` | Una predicción y peso unitario por imagen elegible. |
| `imagen_ponderada_paciente` | Una predicción por imagen con peso `1 / n`, donde `n` es el número de imágenes elegibles de su paciente. Cada paciente aporta un peso total de uno. |
| `paciente_agregado` | Una predicción por paciente con peso unitario. Se promedian las probabilidades finales de sus imágenes y se aplica la regla efectiva del predictor. |

El modelo y los baselines se ejecutan una sola vez. La modalidad agregada conserva un paciente si todas sus etiquetas elegibles coinciden después de aplicar el vocabulario experimental. Por ejemplo, FAGA y MAGA pueden compartir la etiqueta AGA. Los pacientes con etiquetas incompatibles se registran en la cobertura de esa modalidad. Si ningún paciente tiene una etiqueta única, consta `no_aplicable`. La agregación usa la media de predicciones para una regresión con objetivo único. En edad, un paciente con edades reales diferentes entre las imágenes elegibles queda fuera de esta modalidad. El centro y el dispositivo también pueden cambiar entre imágenes.

La agregación utiliza las probabilidades calibradas por imagen cuando el predictor dispone de ellas. Si existe un umbral de imagen, se aplica a la media y queda registrado. La calibración específica por paciente requiere una evaluación propia. La media de probabilidades es una referencia de agregación para comparar con futuros modelos MIL.

El resumen guarda el número de imágenes, pacientes, unidades y pesos acumulados por modalidad. Para cada clase da los recuentos reales positivos y negativos, los predichos por modelo, la prevalencia observada y, cuando se usan pesos, la prevalencia ponderada. Un paciente puede aparecer en ambos grupos si la característica varía entre imágenes. Las matrices indican si acumulan imágenes, peso equivalente a pacientes o pacientes agregados. Las tasas, los errores y las áreas usan los mismos pesos que su población.

Las advertencias señalan menos de cinco pacientes positivos o negativos como soporte reducido. Este umbral es orientativo. Una especificidad de 1 sin positivos predichos y un VPN de 1 sin positivos reales conservan su valor y reciben una marca de resultado trivial. Los macros indican sus clases contribuyentes, estimables, indefinidas, triviales y con soporte reducido. Las figuras muestran valores cero numéricamente, etiquetan N/D y omiten curvas sin series estimables. La comparativa utiliza escalas separadas para MCC, Brier y NLL. Al solicitar varias modalidades, las figuras se guardan en subdirectorios de `graficos/` y la comparación entre modalidades indica que describen poblaciones o ponderaciones diferentes.

### Bootstrap agrupado y comparaciones

El objeto `bootstrap` acepta `activar` (por defecto `true` si se declara el objeto), `numero_remuestreos` (por defecto `2000`, entre 2 y 100 000), `nivel_confianza` (por defecto `0.95`, estrictamente entre 0 y 1) y `comparar_baselines` (por defecto `true`). Se usa la semilla efectiva del experimento.

Para una modalidad con N pacientes se sortean N pacientes con reemplazo. Cada aparición incorpora todas sus imágenes o su predicción agregada y conserva los pesos de partida. En la modalidad ponderada un paciente seleccionado tres veces aporta peso total tres. Los límites son percentiles de las réplicas válidas. Se registra el número de réplicas realizadas, válidas e indefinidas y se exigen al menos 20 válidas y el 90 % de las solicitadas. Los intervalos por clase y para reducciones que requieren todas las clases exigen al menos dos pacientes positivos y dos negativos por cada clase pertinente. Un MCC con denominador nulo conserva el cero convencional como resultado puntual y cuenta como indefinido para el intervalo.

Las diferencias se calculan como **modelo principal menos baseline** en los mismos sorteos. Un valor negativo de la diferencia de MAE favorece al modelo principal. Solo se calculan diferencias si la procedencia acredita la correspondencia de las imágenes y coinciden las etiquetas, clases y modalidad. Los intervalos describen la incertidumbre de la evaluación condicionada a estos predictores entrenados. La variabilidad del entrenamiento, de la selección de modelos y entre centros requiere diseños adicionales.

Cada JSON de métrica incluye `evaluaciones` con sus resultados, intervalos y comparaciones disponibles por modalidad. `resultados` conserva la estructura principal y corresponde a `imagen` cuando se solicita o a la primera modalidad configurada. El soporte común se consulta en `resumen_evaluacion.json`. El NPZ por imagen conserva sus arrays y añade `pesos_imagen_ponderada_paciente` si se solicita. `predicciones_paciente.npz` guarda ID, número de imágenes, etiqueta, predicción, probabilidades finales cuando corresponden, método y reglas de decisión. Si la modalidad agregada carece de pacientes elegibles, el NPZ declara `no_aplicable` y sus arrays de unidades quedan vacíos.

#### Formato de predicciones v1

El NPZ se abre con `allow_pickle=False`. `N` es el número de filas, `C` el número de clases y `M` el número de predictores que completaron la inferencia.

| Campos | Forma | Interpretación |
| --- | --- | --- |
| `id_unidad`, `id_paciente`, `rutas_imagenes` | `N` | Índice de fila de base cero y valores del NPZ común. |
| `rutas_imagenes_modelos` | `M × N` | Rutas relativas por predictor, con la raíz y el NPZ asociado en los metadatos. |
| `etiquetas_originales`, `etiquetas_reales`, `indices_etiquetas_reales` | `N` | Etiqueta clínica original, clase experimental e índice de la clase. |
| `vocabulario`, `nombres_modelos` | `C`, `M` | Órdenes que usan el resto de arrays. El modelo principal va primero y los baselines se ordenan por alias. |
| `probabilidades_originales`, `probabilidades_finales`, `logits` | `M × N × C` | Columnas alineadas. Las probabilidades finales recogen la calibración cuando existe. |
| `logits_disponibles`, `predicciones` | `M`, `M × N` | Máscara de logits e índices de las decisiones finales. Si la máscara es falsa, el bloque de logits se rellena con NaN y debe omitirse al consumirlo. |

El descriptor del NPZ conserva los SHA-256 de los archivos fuente, sus rutas y las identidades efectivas de los predictores. El vocabulario interno figura en cada identidad. Los futuros formatos con un único logit binario necesitarán una representación que declare la forma y el significado de ese logit.

### Ejemplo y resultados parciales

El [JSON de ejemplo](../../configuraciones/ejemplo_evaluar_clasificadores.json) divide el conjunto por paciente, prepara train y evaluación por separado y compara una sonda ResNet-50 con la mayoritaria. Requiere un dataset con la estructura canónica y los recursos de la sonda. Ajusta `ruta_dataset` a tu copia si es necesario.

```bash
python main.py --config configuraciones/ejemplo_evaluar_clasificadores.json --check
python main.py --config configuraciones/ejemplo_evaluar_clasificadores.json
```

Para evaluar solo el principal, retira la referencia con alias `baseline_mayoritaria`. Para un baseline neuronal `baseline_resnet50` con su propio conjunto, enlaza `dataset_preprocesado` a `evaluacion_baseline_resnet50_npz` y el `configuracion_preprocesamiento` correspondiente a `evaluacion_baseline_resnet50_preprocesamiento`. Se puede importar un predictor de una ejecución anterior mediante `importar_artefactos`. Al evaluar, el conjunto debe estar preparado de antemano y separado de los datos utilizados para entrenar o seleccionar componentes.

Si un baseline recibido falla al validarse, cargarse o predecir, el resumen lo identifica en `incidencias` y marca `comparacion_completa: false`. El DAG registra `con_fallos` y conserva las salidas de los predictores válidos de acuerdo con su política. Si un productor upstream falla antes de entregar una entrada solicitada, rigen las políticas habituales de dependencias del DAG. Si falla el principal, el resumen queda para diagnóstico y las salidas predictivas previstas se marcan como fallidas.

Las predicciones neuronales pueden variar numéricamente entre CPU y CUDA debido a los algoritmos y la precisión del dispositivo, incluido TF32. La unidad admitida es la imagen. La agregación por paciente, los modelos MIL o ensemble, el ajuste de calibradores, la selección de umbrales y las comparaciones con intervalos de confianza corresponden a ampliaciones posteriores.
