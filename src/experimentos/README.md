# Experimentos de alopecIA

## Índice

- [Introducción](#introducción)
- [Catálogo de experimentos](#catálogo-de-experimentos)
- [Cómo utilizar esta documentación](#cómo-utilizar-esta-documentación)
- [ExperimentoImportarArtefactos](#experimentoimportarartefactos)
- [ExperimentoAuditoriaCalidad](#experimentoauditoriacalidad)
- [ExperimentoGenerarParticiones](#experimentogenerarparticiones)
- [ExperimentoEstadisticasBD](#experimentoestadisticasbd)
- [ExperimentoCorrelaciones](#experimentocorrelaciones)
- [ExperimentoPrediccionCaracteristicas](#experimentoprediccioncaracteristicas)
- [ExperimentoEvaluarPrediccionCaracteristicas](#experimentoevaluarprediccioncaracteristicas)
- [ExperimentoPreprocesarImagenes](#experimentopreprocesarimagenes)
- [ExperimentoBaselines](#experimentobaselines)
- [ExperimentoCompararModelosCongelados](#experimentocompararmodeloscongelados)
- [ExperimentoCompararEnsembles](#experimentocompararensembles)
- [ExperimentoEvaluarClasificadores](#experimentoevaluarclasificadores)
- [Ejemplos de utilización conjunta](#ejemplos-de-utilización-conjunta)
- [Consideraciones generales](#consideraciones-generales)

## Introducción

alopecIA estudia imágenes tricoscópicas para diferenciar alopecias cicatriciales y no cicatriciales, con especial atención a los casos cicatriciales. Los experimentos de esta guía permiten revisar la calidad de las imágenes, preparar conjuntos reproducibles, describir sus metadatos y estudiar si determinadas características se asocian con el diagnóstico o se pueden predecir a partir de las imágenes.

Una configuración JSON define qué experimentos ejecuta el pipeline y qué salidas necesita cada uno. Por ejemplo, la auditoría proporciona dos CSV para decidir qué imágenes entran en una partición. El NPZ de esa partición puede servir tanto para calcular estadísticas descriptivas como para estudiar asociaciones.

## Catálogo de experimentos

| Experimento | Finalidad | Entrada principal | Salida principal |
| --- | --- | --- | --- |
| [Importar artefactos](#experimentoimportarartefactos) | Reutilizar salidas de una ejecución anterior. | Carpeta de la ejecución de origen y registro del productor. | Copias verificadas de las salidas solicitadas. |
| [Auditoría de calidad](#experimentoauditoriacalidad) | Detectar problemas de estructura, integridad y calidad de imagen. | Directorio de imágenes con estructura canónica. | Inventario, incidencias y resumen de calidad. |
| [Generar particiones](#experimentogenerarparticiones) | Preparar conjuntos reproducibles, con separación por paciente por defecto. | Directorio de imágenes o NPZ canónico. | NPZ por partición, asignaciones, exclusiones y resumen. |
| [Estadísticas de la base de datos](#experimentoestadisticasbd) | Describir imágenes, pacientes, diagnósticos y metadatos. | NPZ con los once campos canónicos. | Resumen, JSON por bloque activado y gráficos opcionales. |
| [Correlaciones](#experimentocorrelaciones) | Estudiar asociaciones entre diagnósticos y atributos, o entre atributos. | NPZ canónico. | Resumen, JSON por pareja seleccionada y gráficos opcionales. |
| [Predicción de características](#experimentoprediccioncaracteristicas) | Estudiar qué características se pueden predecir con embeddings visuales. | NPZ de imágenes preparadas y contrato JSON del backbone. | Modelo PyTorch y resumen del entrenamiento. |
| [Evaluar predicción de características](#experimentoevaluarprediccioncaracteristicas) | Medir el rendimiento por imagen de una sonda auxiliar de clasificación o regresión. | Checkpoint auxiliar, NPZ de evaluación y su contrato de preprocesamiento. | Predicciones, cobertura, resumen y un JSON con figuras por estadística habilitada. |
| [Preprocesar imágenes](#experimentopreprocesarimagenes) | Preparar las fotografías de un conjunto para un backbone preentrenado. | NPZ canónico con acceso a las imágenes originales. | NPZ procesado, contrato JSON y directorio de PNG. |
| [Baselines](#experimentobaselines) | Entrenar clasificadores de referencia de clase mayoritaria y sondas lineales. | NPZ canónico de train y, por cada backbone seleccionado, NPZ procesado y contrato JSON. | Un artefacto por modelo generado y un resumen del entrenamiento. |
| [Comparar modelos congelados](#experimentocompararmodeloscongelados) | Comparar backbones y cabezas diagnósticas mediante Grid Search y CV por paciente sobre T. | Pares de NPZ y contratos de folds preparados. | Ranking, resultados por fold y configuración, predicciones OOF y checkpoints seleccionados. |
| [Comparar ensembles](#experimentocompararensembles) | Comparar combinaciones de predictores y sus miembros individuales mediante CV sobre T. | Un NPZ OOF completo y sus metadatos por predictor. | Ranking, diversidad, resultados por fold y OOF por ensemble. |
| [Evaluar clasificadores](#experimentoevaluarclasificadores) | Evaluar modelos diagnósticos ya entrenados sobre un conjunto común de muestras. | Modelo principal y NPZ de evaluación con su contrato para predictores neuronales. | Predicciones, resumen y un JSON con figuras por métrica habilitada. |

## Cómo utilizar esta documentación

- **Tipo y parámetros.** Escribe el valor de `type` indicado en cada sección. En el objeto `experimentos`, la clave, por ejemplo `"2"`, debe coincidir con el `id` numérico del paso. Los parámetros de las tablas van en el mismo objeto que `id` y `type`. `dependencias` vale `[]` por defecto y `seed_especifica` hereda la semilla global cuando es `null`.
- **Clave, tipo y archivo.** La clave lógica identifica una salida dentro de su productor. Por ejemplo, `train` puede ser una clave de tipo `npz` cuyo archivo sea `train.npz`. El tipo es la etiqueta del artefacto y se escribe en minúsculas donde corresponda.
- **Dependencia y alias.** En `dependencias`, `id_experimento` identifica al productor, `clave` selecciona una salida y `entrada` indica el alias que verá el consumidor. Así, `{"clave": "train", "entrada": "dataset_npz"}` enlaza la salida `train` con el alias `dataset_npz`. Si se omite `entrada` o vale `null`, se usa la clave. Agrupa en una sola dependencia las referencias al mismo productor y usa alias únicos. Una dependencia con `artefactos: []` solo exige que el productor termine con éxito.
- **Ejemplos.** Los fragmentos de cada sección se insertan dentro de `experimentos` con la clave que corresponde a su ID. El [ejemplo conjunto](#ejemplos-de-utilización-conjunta) incluye un JSON de pipeline completo. Consulta la [guía general de configuración](../../README.md#configuración-del-pipeline) y la [guía de ejecución](../../README.md#ejecución-mediante-mainpy) para los campos comunes y las opciones de la CLI.

## ExperimentoImportarArtefactos

**Tipo** `importar_artefactos`.

### Qué hace

Copia archivos o directorios publicados por un experimento de una ejecución anterior. Úsalo para reutilizar un NPZ de particiones, un contrato JSON u otra salida registrada y asignarle una clave en el pipeline actual.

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

### Ejemplo de configuración

Fragmento del experimento `5`. Ajusta la ruta a una ejecución en la que el productor `2` haya publicado `dataset_completo`. El [ejemplo de estadísticas con importación](../../configuraciones/ejemplo_estadisticas_bd.json) muestra también el consumidor.

```json
{
  "id": 5,
  "type": "importar_artefactos",
  "ruta_run_origen": "../Resultados_Experimentos/ejecucion_particiones",
  "id_experimento_origen": 2,
  "artefactos_a_importar": [
    {"clave_origen": "dataset_completo", "clave_salida": "ryc_completo", "tipo": "npz"}
  ]
}
```

### Ejemplo de uso o interpretación

El paso copiaría el NPZ como `artefactos_importados/ryc_completo.npz`. Para usarlo en estadísticas, el consumidor pide la clave `ryc_completo` al experimento `5` y le asigna el alias `dataset_npz`.

### Consideraciones importantes

- Cada importador lee un único productor de una ejecución del framework. Para varios productores o ejecuciones, declara varios importadores. Un archivo suelto requiere haber sido previamente registrado como artefacto de esa ejecución.
- Se calcula SHA-256 de origen y copia. Si el descriptor registraba un hash, se comprueba también ese valor. Cuando el hash original falta, la comprobación confirma la integridad de la copia respecto al recurso disponible en ese momento. Los enlaces simbólicos dentro de un directorio importado se rechazan.
- Se puede trasladar una ejecución con ruta original absoluta si se conserva su estructura. La operación copia los recursos solicitados. Las rutas a imágenes externas contenidas dentro de un NPZ o un contrato conservan su valor original y deben seguir siendo válidas para el consumidor.
- Las solicitudes se procesan individualmente. Un tipo incorrecto, una clave ausente o un hash distinto se registra en `artefactos_fallidos`. Si el registro del productor es inaccesible o incompatible, falla el paso entero.

## ExperimentoAuditoriaCalidad

**Tipo** `auditoria_calidad`.

### Qué hace

Revisa la organización del dataset y comprueba que las imágenes se puedan abrir. Sirve para localizar archivos dañados, etiquetas inesperadas, identificadores repetidos y otros problemas antes de seleccionar las imágenes. La auditoría conserva los archivos de origen y registra sus hallazgos para revisión.

### Entradas

Usa el directorio obligatorio `ruta_dataset` del pipeline. Espera la estructura `<diagnostico1>/<diagnostico2>/<id_paciente>/<imagen>` y toma las etiquetas de los nombres de carpeta. El ID identifica al paciente en todo el dataset. Funciona sin artefactos de entrada y admite esa organización de carpetas.

### Parámetros

| Parámetro | Tipo | Obligatorio | Valor por defecto | Descripción |
| --- | --- | --- | --- | --- |
| `diagnosticos_1_permitidos` | Lista de cadenas | No | `["no_cicatricial", "cicatricial"]` | Nombres aceptados en el primer nivel. Escribe los nombres exactos, incluidas mayúsculas y espacios interiores. |
| `diagnosticos_2_permitidos` | Lista de cadenas o `null` | No | `null` | Restringe los nombres aceptados en el nivel de subtipos solo en esta auditoría. Con `null` se valida la estructura sin restringir el vocabulario. Las listas explícitas requieren al menos un nombre de carpeta válido, sin duplicados ni espacios en los extremos. |
| `extensiones_permitidas` | Lista de cadenas | No | `[".jpg", ".jpeg", ".png", ".tif", ".tiff"]` | Extensiones que entran en el inventario. Se convierten a minúsculas y deben ser únicas, con punto seguido de letras ASCII o dígitos. Los demás archivos quedan registrados como incidencias. |
| `comprobar_duplicados_exactos` | Booleano | No | `true` | Calcula SHA-256 para detectar archivos con contenido idéntico. Al desactivarlo se omite el hash de las imágenes y se mantiene la comprobación de IDs repetidos. |
| `comprobar_calidad_visual` | Booleano | No | `false` | Activa avisos heurísticos de baja resolución, exposición sospechosa y posible desenfoque. Al desactivarlo quedan vacíos los indicadores visuales. Los umbrales son fijos. |

### Salidas

| Clave del artefacto | Formato | Condición de generación | Contenido |
| --- | --- | --- | --- |
| `inventario_auditado` | CSV (`csv`) | Siempre al completar la auditoría. | Una fila por imagen inventariada con ruta relativa, IDs, diagnósticos, dimensiones, formato, modo de color, tamaño, legibilidad, duplicación, indicadores visuales y revisión. |
| `incidencias_calidad` | CSV (`csv`) | Siempre, con cabecera aunque esté vacío. | Una fila por incidencia. Incluye ruta afectada, alcance (`imagen`, `carpeta` o `dataset`), categoría, código, severidad, descripción y necesidad de revisión. |
| `resumen_auditoria` | JSON (`json`) | Siempre al completar la auditoría. | Estado de calidad, totales, imágenes legibles o pendientes de revisión, incidencias por código, categoría y severidad, distribuciones diagnósticas y por formato, imágenes por paciente y grupos duplicados. |

Los archivos se llaman `<clave>.csv` o `<clave>.json`, y el descriptor de cada uno incluye su SHA-256.

### Ejemplo de configuración

Fragmento del experimento `1` para un dataset con carpetas `cicatricial` y `no cicatricial`. Ajusta el catálogo de subtipos a las carpetas del conjunto. Hay un [ejemplo de auditoría](../../configuraciones/ejemplo_auditoria.json) y una [configuración específica de Dataset_RyC](../../configuraciones/dataset_ryc_analisis_completo.json).

```json
{
  "id": 1,
  "type": "auditoria_calidad",
  "diagnosticos_1_permitidos": ["cicatricial", "no cicatricial"],
  "diagnosticos_2_permitidos": ["LPP", "AA", "FAGA"],
  "comprobar_duplicados_exactos": true,
  "comprobar_calidad_visual": true
}
```

### Ejemplo de uso o interpretación

Una imagen oscura que se descodifica correctamente puede tener `imagen_legible: true` y `requiere_revision: true`. Busca su ruta en `incidencias_calidad.csv` para conocer el motivo. Una incidencia de carpeta puede marcar también las imágenes descendientes. El paso de particiones puede consumir ambos CSV para aplicar su política de selección.

### Consideraciones importantes

- Siempre se comprueban la estructura, los identificadores, las etiquetas y la descodificación completa. Un archivo vacío o corrupto, un enlace simbólico o un diagnóstico de carpeta fuera del catálogo genera una incidencia crítica. Un archivo con extensión no permitida se informa y queda fuera del inventario. Una discrepancia entre extensión y formato real genera una advertencia para JPEG, PNG y TIFF.
- Las incidencias que genera el código son `advertencia` o `critica`. El resumen incluye también el contador `informativa`. `estado_calidad` es `no_apto` si hay alguna crítica, `requiere_revision` si solo hay advertencias y `apto` si faltan ambas. El estado de ejecución del pipeline informa si se pudieron generar las salidas, incluso cuando el estado de calidad es `no_apto`.
- Los duplicados exactos del mismo paciente se marcan como advertencia. Los duplicados entre pacientes o con etiquetas diferentes se marcan como críticos. El hash detecta igualdad de bytes y las figuras visualmente parecidas requieren otra revisión.
- La comprobación visual señala el lado menor por debajo de 128 píxeles, luminancia media inferior a 30 o superior a 225 y posible desenfoque con varianza del laplaciano inferior a 20 cuando puede calcularla. Son criterios orientativos para revisión humana.

## ExperimentoGenerarParticiones

**Tipo** `generar_particiones`.

### Qué hace

Selecciona las imágenes de un conjunto, reúne sus metadatos y genera un NPZ por partición configurada. Con la separación por paciente activada, todas las imágenes aceptadas del mismo paciente van al mismo conjunto. Los NPZ contienen rutas y metadatos. Los archivos de imagen permanecen en su ubicación.

### Entradas

| Alias | Tipo | Obligatorio | Descripción |
| --- | --- | --- | --- |
| — | Directorio | Para `origen: "carpeta"` | Lee `ruta_origen` o, por defecto, `ruta_dataset`. Recorre archivos `.jpg`, `.jpeg`, `.png`, `.tif` y `.tiff`, sin distinguir mayúsculas en la extensión. |
| `dataset_npz` | `npz` | Para `origen: "npz"` si falta `ruta_origen` | NPZ con exactamente los once [campos canónicos](#npz-canónico), sin rutas de imagen repetidas. Si el descriptor publica `raiz_imagenes`, debe ser una ruta absoluta. Sin ese metadato, se usa `ruta_dataset` para resolver las imágenes. |
| `csv_pacientes` | `csv` | No | Metadatos de paciente. Se indica mediante el alias o `ruta_csv_pacientes`. |
| `csv_imagenes` | `csv` | No | Metadatos de cada adquisición. Se indica mediante el alias o `ruta_csv_imagenes`. |
| `inventario_auditado` | `csv` | Con `incidencias_calidad` | Inventario de la auditoría de la misma raíz de imágenes. |
| `incidencias_calidad` | `csv` | Con `inventario_auditado` | Incidencias de la misma auditoría. Los dos CSV deben venir de un único productor y el modo `por_centro` es incompatible con ellos. |

Usa una sola vía por archivo, ruta o artefacto. Cuando el descriptor de entrada incluye SHA-256, se contrasta con el archivo. Las cabeceras de los CSV de metadatos son obligatorias y deben ser únicas. Usa UTF-8 y conserva los IDs como texto, incluidos los ceros iniciales.

| CSV | Columnas obligatorias | Columnas adicionales que se utilizan |
| --- | --- | --- |
| Pacientes | `id_paciente`, `sexo`, `fecha_nacimiento`, `centro`, `fototipo` | `pelo_afro` |
| Imágenes | `imagen`, `id_paciente`, `fecha_imagen`, `dispositivo` | `diagnostico1`, `diagnostico2`, `centro` |

En `imagen`, usa la ruta relativa a la raíz o una ruta absoluta dentro de ella. Un nombre de archivo sin directorio se admite si identifica una única imagen. Se rechazan referencias ambiguas, repetidas o ajenas al inventario. `fecha_nacimiento` usa `AAAA-MM-DD`. `fecha_imagen` admite también fecha con hora ISO. Cuando ambas fechas están disponibles, se calcula la edad en años cumplidos para esa imagen. Son válidos `M`, `V`, `M (trans)`, `V (trans)` y los fototipos de `1` a `6` en sus campos respectivos. `pelo_afro` admite `true`, `1`, `yes`, `sí` y `si` para indicar presencia y `false`, `0` y `no` para indicar ausencia de pelo afro. Se ignoran las mayúsculas y los espacios en los extremos. Si se omite la columna, el dato queda como desconocido. Los valores opcionales se pueden dejar vacíos. El centro del CSV de imágenes prevalece sobre el de la carpeta si ambos difieren y se registra un aviso. El centro del paciente completa el centro de adquisición cuando falta.

### Parámetros

| Parámetro | Tipo | Obligatorio | Valor por defecto | Descripción |
| --- | --- | --- | --- | --- |
| `origen` | Cadena | No | `"carpeta"` | `carpeta` recorre un directorio. `npz` lee un inventario canónico ya preparado. |
| `ruta_origen` | Ruta o `null` | Según el origen | `null` | En modo carpeta, sustituye a `ruta_dataset`. En modo NPZ, es obligatoria si falta la entrada `dataset_npz`. |
| `estructura_directorios` | Cadena | No | `"canonica"` | `canonica` interpreta `diagnostico1/diagnostico2/id_paciente/imagen`. `por_centro` antepone `centro/`. En modo NPZ las etiquetas se leen de sus campos. |
| `nivel_directorio_incompleto` | Cadena o `null` | No | `null` | En origen carpeta, si queda un único nivel después del diagnóstico principal, `subtipo` lo interpreta como `diagnostico2` y `paciente` como `id_paciente`. Con `null` se intenta deducir con las rutas completas del dataset y los metadatos. Una ambigüedad requiere explicitar el nivel o aportar evidencia en el CSV de imágenes. |
| `directorios_excluidos` | Lista de cadenas | No | `[]` | Descarta candidatas que tengan alguno de estos nombres en un directorio de su ruta. Usa nombres simples, sin separadores, espacios en los extremos ni componentes `.` o `..`. |
| `ruta_csv_pacientes` | Ruta o `null` | No | `null` | CSV de pacientes. Alternativa al alias `csv_pacientes`. |
| `ruta_csv_imagenes` | Ruta o `null` | No | `null` | CSV de imágenes. Alternativa al alias `csv_imagenes`. |
| `permitir_subconjunto_auditado` | Booleano | No | `false` | Permite que la auditoría incluya imágenes fuera del subconjunto candidato si siguen presentes en la raíz. Las candidatas deben quedar cubiertas, salvo las exclusiones de directorio o los enlaces identificados. Se usa la auditoría completa para resolver duplicados. |
| `filtros` | Objeto | No | `{}` | Listas no vacías de etiquetas originales admitidas en `diagnostico1` o `diagnostico2`. Para `diagnostico1`, usa `cicatricial` y `no_cicatricial`. |
| `agrupaciones_clases` | Objeto | No | `{}` | Por campo diagnóstico, define `clase experimental → lista no vacía de etiquetas originales`. Una etiqueta original puede pertenecer a una única clase. |
| `particiones` | Lista de objetos | No | `train` 0,6, `validacion` 0,2 y `test` 0,2 | Para realizar el reparto, incluye al menos dos objetos con `nombre` y `proporcion`. El nombre determina la clave de salida. Se admite `[]` con `generar_dataset_completo: true`. |
| `particiones[].nombre` | Cadena | Sí, por objeto | — | Entre 1 y 64 caracteres. Empieza por letra ASCII o dígito y puede contener también guiones y guiones bajos. Los nombres son únicos sin distinguir mayúsculas. Se reservan las claves fijas de salida y los nombres de dispositivo `CON`, `PRN`, `AUX`, `NUL`, `COM0` a `COM9` y `LPT0` a `LPT9`. |
| `particiones[].proporcion` | Número | Sí, por objeto | — | Estrictamente entre 0 y 1. La suma debe ser 1, con tolerancia absoluta de `1e-9`. |
| `separar_por_paciente` | Booleano | No | `true` | Agrupa el reparto por paciente y exige un ID utilizable en cada imagen aceptada. Con `false` se reparte por imagen, un paciente puede aparecer en varios conjuntos y se exige `unidad_proporcion: "imagenes"`. |
| `unidad_proporcion` | Cadena | No | `"pacientes"` | `pacientes` calcula las cuotas por número de pacientes. `imagenes` usa el número de imágenes como objetivo y mantiene los grupos si la separación por paciente está activada. |
| `estratificar_por` | Cadena | No | `"diagnostico1"` | `diagnostico1`, `diagnostico2` o `ninguno`. Con diagnóstico principal, `cicatricial` mantiene la prioridad antes de convertir la etiqueta en una clase experimental. Con subtipo, se exige una única clase conocida por unidad. Los diagnósticos ausentes forman su propio estrato. |
| `generar_dataset_completo` | Booleano | No | `false` | Genera el NPZ `dataset_completo` con todas las imágenes aceptadas. |
| `politica_incidencias` | Cadena | No | `"excluir_no_aptas"` | `excluir_no_aptas` y `solo_advertir` aplican las mismas exclusiones básicas en el código actual. `excluir_con_revision` aplica además los códigos conocidos que requieren revisión y siguen sin resolverse, con el tratamiento específico de duplicados e identidad indicado abajo. |
| `excluir_codigos_adicionales` | Lista de cadenas | No | `[]` | Excluye por códigos conocidos que consten en la auditoría o en las advertencias heredadas, por ejemplo `resolucion_baja`. Un código desconocido invalida la configuración. |

#### NPZ canónico

Cada array es unidimensional y tiene tantas posiciones como imágenes. Las posiciones con el mismo índice describen la misma imagen. Para generar particiones desde un NPZ se exigen exactamente los once campos y arrays que se puedan leer con `allow_pickle=False`. Las columnas textuales pueden ser Unicode o bytes UTF-8. `edad` y `fototipo` admiten también números de tipo entero o flotante, y `fecha_imagen` admite `datetime64`.

| Campo | Significado en los NPZ generados | Representación |
| --- | --- | --- |
| `rutas_imagenes` | Ruta de cada imagen respecto a la raíz publicada en `raiz_imagenes`. | Texto relativo con separadores `/`. |
| `id_paciente` | Identificador global del paciente. | Texto. Puede estar vacío si se reparte por imagen. |
| `diagnostico1` | Diagnóstico principal. `no cicatricial` se normaliza a `no_cicatricial`. | Texto. La estratificación principal reconoce `cicatricial` y `no_cicatricial`. |
| `diagnostico2` | Subtipo diagnóstico. | Texto. |
| `edad` | Edad en la adquisición, entre 0 y 120 años. | Número flotante, con `NaN` cuando falta. |
| `sexo` | Sexo registrado. | Texto con las categorías indicadas para el CSV. |
| `fecha_imagen` | Fecha o fecha y hora de la adquisición. | Texto ISO. |
| `centro` | Centro asociado a la adquisición. | Texto. |
| `dispositivo` | Dispositivo de adquisición. | Texto. |
| `fototipo` | Categoría de fototipo de 1 a 6. | Texto `"1"` a `"6"`. |
| `pelo_afro` | Presencia de pelo afro del paciente, independiente del fototipo. | Texto `"false"` o `"true"`. |

Los metadatos textuales ausentes se guardan como cadena vacía. También se reconocen marcadores como `NaN`, `N/A`, `NaT`, `null` o `sin dato` al preparar las entradas. En los diagnósticos, `desconocido` y `no_aplicable` se tratan como ausencia. Una ruta debe identificar un archivo bajo la raíz de imágenes.

Tras las exclusiones de calidad y estructura, se aplican los filtros sobre las etiquetas originales. Cada imagen de un paciente debe cumplir todos los campos configurados (AND), con cualquiera de los valores de cada lista (OR). Si una imagen incumple un criterio, se excluyen todas las imágenes de ese paciente que habían superado el control anterior. Una imagen sin ID también queda fuera cuando hay filtros. Las cuotas se calculan sobre el conjunto elegible. Con `filtros: {}` se conserva la población aceptada por el control previo.

La estratificación utiliza las clases experimentales. Las etiquetas que no figuran en el mapping conservan su valor, y los once campos del NPZ mantienen las etiquetas diagnósticas originales. El mapping `etiqueta original → clase experimental` está en `metadata.clases_experimentales` de cada artefacto NPZ y en `resumen_particiones.json`. Al consumir otro NPZ mediante una dependencia del DAG se hereda su mapping. Una agrupación nueva sustituye la del campo correspondiente. Si se abre únicamente el archivo NPZ, consulta el descriptor publicado o el resumen para recuperar el mapping. Con un origen sin mapping y `agrupaciones_clases: {}` se usan las etiquetas originales para el reparto y el entrenamiento.

### Salidas

| Clave del artefacto | Formato | Condición de generación | Contenido |
| --- | --- | --- | --- |
| Cada `particiones[].nombre` | NPZ (`npz`) | Siempre, una salida prevista por nombre configurado. | `<nombre>.npz` con las imágenes aceptadas asignadas a esa partición. |
| `dataset_completo` | NPZ (`npz`) | Solo con `generar_dataset_completo: true`. | `dataset_completo.npz` con todas las imágenes aceptadas tras las exclusiones. |
| `asignaciones_particiones` | CSV (`csv`) | Siempre. | Ruta, paciente, partición y lista de advertencias por imagen asignada. Si `particiones` está vacía, contiene solo las cabeceras. |
| `imagenes_excluidas` | CSV (`csv`) | Siempre, con cabecera aunque esté vacío. | Ruta, paciente, diagnósticos, motivos, severidad máxima, origen de la decisión y ruta conservada si corresponde. |
| `resumen_particiones` | JSON (`json`) | Siempre. | Semilla, entradas, filtros, mapping, recuentos de origen y del conjunto elegible, exclusiones previas y por elegibilidad. Cada partición incluye proporciones, recuentos clínicos y experimentales, distribución y disponibilidad de metadatos, cobertura y estadísticas de imágenes por paciente. |

Los campos `proporcion_real_pacientes` y `proporcion_real_imagenes` expresan fracciones del conjunto elegible. Centro y dispositivo cuentan cada paciente una vez por categoría observada. Sexo, fototipo y pelo afro usan el valor válido del paciente. La edad se cuenta en años cumplidos y, por paciente, se toma la de la primera fecha válida y la menor en caso de empate o de ausencia de fechas. La disponibilidad se informa por separado. La desviación estándar de imágenes por paciente es muestral y figura como `null` si solo hay un paciente identificado.

El descriptor de un NPZ con información de auditoría conserva en `metadata.advertencias_auditoria` los códigos de advertencia por ruta presente. Las dependencias del DAG y `importar_artefactos` permiten conservar esta información. Con un NPZ histórico sin esos metadatos o una ruta directa sin auditoría, el aviso del registro señala que se desconocen las advertencias y que los códigos adicionales solicitados quedan sin comprobar.

### Ejemplo de configuración

**Diagnostico1.** El experimento `2` consume los dos CSV del paso `1` y estratifica por diagnóstico principal sin filtros ni agrupaciones. Configuración completa en el [ejemplo de particiones con auditoría y estadísticas](../../configuraciones/ejemplo_generar_particiones.json).

```json
{
  "id": 2,
  "type": "generar_particiones",
  "origen": "carpeta",
  "particiones": [
    {"nombre": "train", "proporcion": 0.6},
    {"nombre": "validacion", "proporcion": 0.2},
    {"nombre": "test", "proporcion": 0.2}
  ],
  "separar_por_paciente": true,
  "estratificar_por": "diagnostico1",
  "generar_dataset_completo": true,
  "dependencias": [
    {
      "id_experimento": 1,
      "artefactos": [{"clave": "inventario_auditado"}, {"clave": "incidencias_calidad"}]
    }
  ]
}
```

### Ejemplo de uso o interpretación

Este paso prevé `train.npz`, `validacion.npz`, `test.npz` y `dataset_completo.npz`. Revisa `resumen_particiones.json` para comparar las proporciones de pacientes solicitadas con las obtenidas y verificar qué estratos faltan en algún conjunto. Para generar únicamente el NPZ del conjunto completo tras las exclusiones, configura `particiones: []` y `generar_dataset_completo: true`.

**Diagnostico2.** El [ejemplo de particiones por subtipo](../../configuraciones/ejemplo_particiones_subtipos.json) genera un NPZ completo y lo consume por el alias `dataset_npz`. Selecciona pacientes no cicatriciales con etiquetas `AA`, `FAGA` o `MAGA` y agrupa `FAGA` y `MAGA` como `AGA`. Ajusta `ruta_dataset` a la carpeta canónica de origen. Sus proporciones son ilustrativas.

### Consideraciones importantes

- Con unidades del mismo peso se cumplen las cuotas globales enteras y se calculan conjuntamente las cuotas por estrato. La cobertura completa de los estratos con suficientes unidades depende también de las plazas disponibles en cada partición. Con pacientes de distinto peso, se pueden mover o intercambiar grupos completos para aproximar las proporciones. `limitaciones_estratificacion` señala estratos ausentes en alguna partición o desviaciones de al menos una unidad de peso. Se necesitan al menos tantas unidades elegibles como particiones.
- Se rechazan colisiones de ID por cambios de mayúsculas y contradicciones detectables en el sexo, el fototipo, el pelo afro o la fecha de nacimiento de un paciente. Los registros compatibles del CSV de pacientes pueden completar sus valores entre sí. Los valores coherentes de sexo, fototipo y pelo afro completan las imágenes del mismo paciente que carezcan de ellos. También se rechazan conflictos de etiquetas para una misma imagen entre fuentes. Un mismo paciente puede tener varios diagnósticos principales en distintas imágenes. La prioridad de `cicatricial` afecta al estrato del reparto y las etiquetas de cada imagen se conservan.
- Las exclusiones básicas incluyen imágenes ilegibles, archivos vacíos o corruptos, rutas enlazadas y problemas críticos de estructura o etiquetas que sigan sin resolver. Una auditoría sin cobertura fiable, por ejemplo por un directorio inaccesible, puede bloquear el paso. El experimento comprueba el tamaño registrado de los candidatos auditados y aprovecha los hashes de la auditoría para resolver duplicados. Si solo hay duplicados compatibles del mismo paciente, conserva la primera ruta elegible en orden lexicográfico. Si hay pacientes o etiquetas incompatibles, o identidades sin verificar en el grupo, descarta las candidatas afectadas.
- El paso comprueba las rutas y los metadatos. La revisión de píxeles y la detección de contenido duplicado se obtienen al añadir la auditoría con las comprobaciones correspondientes.

## ExperimentoEstadisticasBD

**Tipo** `estadisticas_bd`.

### Qué hace

Describe el conjunto de imágenes y pacientes representado en un NPZ. Puedes usarlo para revisar el balance de diagnósticos, la disponibilidad de metadatos y las distribuciones demográficas o de adquisición antes de un análisis posterior.

### Entradas

| Alias | Tipo | Obligatorio | Descripción |
| --- | --- | --- | --- |
| `dataset_npz` | `npz` | Sí, única entrada | NPZ con los once [campos canónicos](#npz-canónico), incluso con bloques desactivados. Admite campos adicionales con nombres únicos. Los arrays canónicos deben tener igual longitud y tipos compatibles. Lee metadatos a partir del NPZ y admite valores ausentes y conjuntos vacíos. |

### Parámetros

| Parámetro | Tipo | Obligatorio | Valor por defecto | Descripción |
| --- | --- | --- | --- | --- |
| `nombre_conjunto` | Cadena | Sí | — | Nombre descriptivo para los resultados. Se recortan los espacios de los extremos y se exige texto. |
| `calcular_estadisticas_generales` | Booleano | No | `true` | Totales de imágenes y pacientes, distribución y estadísticos de imágenes por paciente. |
| `calcular_distribuciones_diagnosticos` | Booleano | No | `true` | Distribuciones de ambos diagnósticos y sus combinaciones, cobertura y desbalance. |
| `calcular_estadisticas_demograficas` | Booleano | No | `true` | Estadísticos de edad y distribuciones de sexo, fototipo y pelo afro por imagen y paciente. |
| `calcular_estadisticas_centros_dispositivos` | Booleano | No | `true` | Distribuciones de centro y dispositivo y recuentos de pacientes con varias categorías. |
| `calcular_estadisticas_temporales` | Booleano | No | `true` | Fechas primera y última, fechas válidas, ausentes e inválidas y distribución por periodo. |
| `calcular_completitud_metadatos` | Booleano | No | `true` | Completitud por campo y variabilidad de metadatos por paciente. |
| `intervalos_edad` | Lista de enteros | No | `[0, 18, 30, 40, 50, 60, 70, 80, 120]` | Límites estrictamente crecientes, al menos dos. Cada tramo incluye su límite inferior y el último incluye también el superior. Las edades válidas fuera del rango configurado tienen su propia categoría. |
| `granularidad_temporal` | Cadena | No | `"anyo"` | `anyo` agrupa por año y `mes` por año y mes. |
| `generar_graficos` | Booleano | No | `true` | Guarda figuras de los bloques activos si hay al menos uno. |
| `formato_graficos` | Cadena | No | `"png"` | `png` o `svg`. Se utiliza cuando se generan las figuras. |

Los booleanos se escriben como `true` o `false` en JSON. Desactivar un bloque omite el cálculo, su JSON y sus figuras. Con los seis bloques desactivados se sigue validando el NPZ y se genera únicamente el resumen.

### Salidas

| Clave del artefacto | Formato | Condición de generación | Contenido |
| --- | --- | --- | --- |
| `resumen_estadisticas` | JSON (`json`) | Siempre. | Nombre del conjunto, bloques activos e inactivos, opciones y claves previstas y guardadas. |
| `estadisticas_generales` | JSON (`json`) | `calcular_estadisticas_generales: true`. | Imágenes, pacientes identificados, imágenes sin ID y resúmenes de imágenes por paciente. |
| `distribuciones_diagnosticos` | JSON (`json`) | `calcular_distribuciones_diagnosticos: true`. | Frecuencias por imagen y paciente, combinaciones en una misma imagen, ausencias, multiplicidad y ratio de desbalance. |
| `estadisticas_demograficas` | JSON (`json`) | `calcular_estadisticas_demograficas: true`. | Distribuciones demográficas y recuentos de disponibilidad, valores inválidos y contradicciones. |
| `estadisticas_centros_dispositivos` | JSON (`json`) | `calcular_estadisticas_centros_dispositivos: true`. | Frecuencias, cobertura y multiplicidad por centro y dispositivo. |
| `estadisticas_temporales` | JSON (`json`) | `calcular_estadisticas_temporales: true`. | Intervalo de fechas, disponibilidad, multiplicidad y distribución por año o mes. |
| `completitud_metadatos` | JSON (`json`) | `calcular_completitud_metadatos: true`. | Recuentos y porcentajes de presentes, ausentes e inválidos por campo y variación de atributos por paciente. |

Cada artefacto se guarda como `<clave>.json`. En demografía, `totales` recoge el número de imágenes y pacientes identificados. Esos totales son los denominadores de las distribuciones de sexo, fototipo y pelo afro en su unidad de análisis. El sexo se valida con las categorías `M`, `V`, `M (trans)` y `V (trans)`. Cada paciente se asigna a una categoría si tiene un único valor válido, aunque otras imágenes carezcan del dato. Dos valores válidos distintos impiden la asignación y cuentan como contradicción. Los valores inválidos se registran como incidencias independientes. Las frecuencias extremas y el ratio de desbalance se calculan entre categorías observadas.

Las figuras son archivos auxiliares en `graficos/`. Las distribuciones y los estadísticos se dibujan cuando tienen observaciones válidas en al menos un panel. Los indicadores de disponibilidad y completitud se conservan también para características sin observaciones válidas. Las distribuciones categóricas se paginan según el número y la longitud de las etiquetas y mantienen la escala de cada unidad entre páginas. Las frecuencias de imágenes por paciente se muestran en una única figura con eje numérico. Para sexo, fototipo y pelo afro, `demograficas_<campo>.<formato>` muestra la distribución y `demograficas_calidad_<campo>.<formato>` su disponibilidad y consistencia. Con `mostrar_imagenes: true` el pipeline también intenta mostrar cada figura.

### Ejemplo de configuración

Fragmento del experimento `3` para revisar solo demografía y completitud en el `train` del paso `2`. El [ejemplo de estadísticas del repositorio](../../configuraciones/ejemplo_estadisticas_bd.json) activa todos los bloques y consume un NPZ importado.

```json
{
  "id": 3,
  "type": "estadisticas_bd",
  "nombre_conjunto": "train",
  "dependencias": [
    {"id_experimento": 2, "artefactos": [{"clave": "train", "entrada": "dataset_npz"}]}
  ],
  "calcular_estadisticas_generales": false,
  "calcular_distribuciones_diagnosticos": false,
  "calcular_estadisticas_demograficas": true,
  "calcular_estadisticas_centros_dispositivos": false,
  "calcular_estadisticas_temporales": false,
  "calcular_completitud_metadatos": true,
  "generar_graficos": true,
  "formato_graficos": "svg"
}
```

### Ejemplo de uso o interpretación

El ejemplo genera tres JSON, `resumen_estadisticas`, `estadisticas_demograficas` y `completitud_metadatos`, y sus figuras activas. Los recuentos de valores ausentes, inválidos y contradictorios acompañan a las distribuciones. Si no hay edades válidas, los estadísticos correspondientes se representan como `null`.

### Consideraciones importantes

- Cada fila cuenta como imagen. Los recuentos de pacientes requieren un ID presente. Un paciente puede contar en varias categorías de diagnóstico, centro, dispositivo o periodo. En esos casos los porcentajes pueden sumar más del 100 %.
- La edad por paciente se toma de la primera fecha válida entre imágenes con edad válida. En un empate o sin fechas válidas se usa la menor edad válida. Se acepta el intervalo de 0 a 120 años. El sexo por paciente se asigna cuando hay un único valor disponible. Para fototipo y pelo afro se exige una única categoría válida por paciente y se informa de cualquier valor inválido por separado.
- Las categorías textuales presentes se cuentan tal como aparecen, incluidos los diagnósticos. La normalización de `no cicatricial` a `no_cicatricial` corresponde al generador de particiones. Las fechas de adquisición se validan como ISO y conservan el día local.
- Si falla la generación de figuras, los JSON pueden existir en disco aunque el experimento quede fallido y el pipeline no publique sus artefactos. Para obtener solo los JSON, configura `generar_graficos: false`.

## ExperimentoCorrelaciones

**Tipo** `correlaciones`.

### Qué hace

Estudia asociaciones bivariantes entre edad, sexo, centro, dispositivo, fototipo o pelo afro y los diagnósticos. También puede comparar dos atributos, por ejemplo centro y dispositivo. Úsalo para localizar patrones y posibles factores de confusión. La cobertura de datos y la unidad de análisis ayudan a interpretar cada asociación. Para atribuir causalidad hace falta otro diseño de estudio.

### Entradas

| Alias | Tipo | Obligatorio | Descripción |
| --- | --- | --- | --- |
| `dataset_npz` | `npz` | Sí, única entrada | NPZ con exactamente los once [campos canónicos](#npz-canónico), con arrays de igual longitud, sin nombres repetidos y sin pickle. El análisis utiliza los metadatos del NPZ y admite un conjunto vacío. |

Se reconoce el diagnóstico principal `cicatricial` o `no_cicatricial`, incluida la equivalencia `no cicatricial`. El subtipo usa las etiquetas textuales válidas observadas en el NPZ, en orden lexicográfico descendente, y conserva su escritura literal. Las etiquetas mal formadas cuentan como inválidas. Los diagnósticos con los marcadores `desconocido` o `no_aplicable` cuentan como ausentes. El sexo admite `M`, `V`, `M (trans)` y `V (trans)`. El fototipo admite las categorías 1 a 6, incluidos decimales equivalentes como `3.0`. La edad debe estar entre 0 y 120 años. Centro y dispositivo usan las categorías textuales disponibles.

### Parámetros

| Parámetro | Tipo | Obligatorio | Valor por defecto | Descripción |
| --- | --- | --- | --- | --- |
| `nombre_conjunto` | Cadena | Sí | — | Etiqueta de los resultados y figuras. Se recortan los espacios de los extremos y se exige texto. |
| `calcular_edad` | Booleano | No | `true` | Incluye edad, tratada como variable cuantitativa. |
| `calcular_sexo` | Booleano | No | `true` | Incluye sexo. |
| `calcular_centro` | Booleano | No | `true` | Incluye centro. |
| `calcular_dispositivo` | Booleano | No | `true` | Incluye dispositivo. |
| `calcular_fototipo` | Booleano | No | `true` | Incluye fototipo, tratado como ordinal en la pareja con edad. |
| `calcular_pelo_afro` | Booleano | No | `true` | Incluye el pelo afro como variable binaria. |
| `calcular_diagnostico1` | Booleano | No | `true` | Cruza el diagnóstico principal con todos los atributos activados. |
| `calcular_diagnostico2` | Booleano | No | `true` | Cruza el subtipo con todos los atributos activados. |
| `calcular_entre_atributos` | Booleano | No | `false` | Añade comparaciones entre atributos según `pares_atributos`. |
| `pares_atributos` | Lista de parejas o `null` | No | `null` | Requiere `calcular_entre_atributos: true` si se indica una lista. `null` selecciona todas las parejas de atributos activos y `[]` ninguna. Cada pareja contiene dos atributos distintos y activos. Se rechazan diagnósticos, pares repetidos y repeticiones en orden inverso. |
| `unidad_analisis` | Cadena | No | `"paciente"` | `paciente` agrupa por ID. `imagen` analiza cada fila y condiciona la inferencia a la comprobación de independencia por paciente. |
| `generar_graficos` | Booleano | No | `true` | Guarda figuras por pareja y resúmenes gráficos. |
| `formato_graficos` | Cadena | No | `"png"` | `png` o `svg`. |
| `ajustar_valores_p` | Booleano | No | `true` | Aplica Benjamini–Hochberg conjuntamente a los contrastes con valor p válido de las parejas seleccionadas. Si se desactiva, se conserva el valor p original y el campo ajustado queda en `null`. |
| `filtros` | Objeto | No | `{}` | Selecciona la población por `sexo`, `diagnostico1`, `diagnostico2`, `centro`, `dispositivo`, `fototipo` o `pelo_afro`. Cada lista es no vacía. Se admite cualquiera de sus categorías y se exigen todos los campos indicados. |
| `agrupaciones_clases` | Objeto | No | `{}` | Por diagnóstico, define cada clase experimental y su lista de etiquetas clínicas, con la misma sintaxis que Particiones. Las etiquetas sin mapeo se conservan. |
| `usar_clases_experimentales` | Booleano | No | `false` | Lee el mapeo de `metadata.clases_experimentales` del artefacto `dataset_npz`. Una agrupación explícita sustituye la heredada completa del mismo diagnóstico. |

Se requiere al menos una pareja activa. Para estudiar solo relaciones entre atributos, desactiva ambos diagnósticos y activa al menos una pareja de atributos. Utiliza booleanos JSON `true` o `false`.

Los filtros usan las clases resultantes de las agrupaciones. Por ejemplo, `{"diagnostico2": ["AA", "AGA"]}` admite `AGA` si se agruparon `FAGA` y `MAGA`. Fototipo admite enteros del 1 al 6 y representaciones textuales equivalentes. Para pelo afro se admiten booleanos JSON y las representaciones del NPZ, como `"false"` o `"no"`. Una categoría válida sin casos puede dejar una población vacía. Los mapeos con colisiones o destinos encadenados se rechazan. El resumen avisa si faltan etiquetas originales o se solicita herencia sin mapeo publicado. Los mapeos se aplican en memoria.

### Salidas

| Clave del artefacto | Formato | Condición de generación | Contenido |
| --- | --- | --- | --- |
| `resumen_correlaciones` | JSON (`json`) | Siempre. | Configuración, NPZ de origen, parejas solicitadas, cobertura y calidad de datos por unidad, resumen por pareja, limitaciones y familia de ajuste de valores p. |
| `<atributo>_diagnostico1` | JSON (`json`) | Un archivo por atributo activo si `calcular_diagnostico1: true`. | Cobertura, descripción, prueba, estadístico, tamaño del efecto, valores p y advertencias según los datos disponibles. |
| `<atributo>_diagnostico2` | JSON (`json`) | Un archivo por atributo activo si `calcular_diagnostico2: true`. | Mismo esquema para el subtipo diagnóstico. |
| `<atributo_a>_<atributo_b>` | JSON (`json`) | Un archivo por pareja activa de atributos si `calcular_entre_atributos: true`. | Mismo esquema para la asociación entre atributos. |

En las dos claves de diagnóstico, `<atributo>` puede ser `edad`, `sexo`, `centro`, `dispositivo`, `fototipo` o `pelo_afro`. Entre atributos son posibles estas quince claves:

- `edad_sexo`, `edad_centro`, `edad_dispositivo`, `edad_fototipo`, `edad_pelo_afro`
- `sexo_centro`, `sexo_dispositivo`, `sexo_fototipo`, `sexo_pelo_afro`
- `centro_dispositivo`, `centro_fototipo`, `centro_pelo_afro`
- `dispositivo_fototipo`, `dispositivo_pelo_afro`, `fototipo_pelo_afro`

El orden de la clave es fijo. Por ejemplo, `["dispositivo", "centro"]` genera `centro_dispositivo.json`. Toda pareja activa prevé un JSON, incluso sin observaciones completas. Por defecto se prevén doce JSON de parejas y el resumen.

Los gráficos son archivos auxiliares en `graficos/`. Las parejas con observaciones completas muestran barras de composición y mapas de recuentos con porcentajes por fila y columna, o distribuciones y recuentos de edad. La paginación indica página y total, conserva el orden y comparte escalas dentro de cada pareja. Cada mapa admite hasta 20 filas y 12 columnas, y cada figura de edad, hasta 18 grupos. Los porcentajes indefinidos llevan un guion y los positivos menores de 0,1 % se identifican con un límite.

Con gráficos activos se genera `resumen_cobertura.<formato>`. Los otros resúmenes se generan si hay parejas del tipo correspondiente. V de Cramér se muestra en barras si hay menos de seis parejas o se estudia menos de la mitad de las posibles entre las variables activas. La matriz marca las parejas no estudiadas y las no estimables, y distingue los efectos disponibles sin valor p. Los efectos de edad se muestran en paneles separados por estimador.

### Ejemplo de configuración

Fragmento del experimento `4` que estudia los atributos frente al diagnóstico principal en el `train` del paso `2`. El [ejemplo general](../../configuraciones/ejemplo_correlaciones.json) incluye comparaciones entre atributos. El [ejemplo de correlaciones personalizadas](../../configuraciones/ejemplo_correlaciones_personalizadas.json) contiene tres cohortes, M y V, AA y AGA con agrupación explícita, y AA y AGA en M y V con agrupación heredada.

```json
{
  "id": 4,
  "type": "correlaciones",
  "nombre_conjunto": "train",
  "dependencias": [
    {"id_experimento": 2, "artefactos": [{"clave": "train", "entrada": "dataset_npz"}]}
  ],
  "calcular_diagnostico2": false,
  "unidad_analisis": "paciente",
  "generar_graficos": true,
  "ajustar_valores_p": true
}
```

### Ejemplo de uso o interpretación

Para interpretar `centro_diagnostico1.json`, revisa primero cuántos pacientes tenían ambos datos utilizables. La tabla de contingencia cruza recuentos por centro y diagnóstico. El porcentaje por fila describe la composición diagnóstica dentro del centro. V de Cramér resume la magnitud de la asociación, y el valor p ajustado tiene en cuenta los contrastes válidos de esta ejecución.

| Pareja | Contraste y tamaño del efecto |
| --- | --- |
| Dos variables sin edad | χ² de Pearson mide la separación entre recuentos observados y esperados si hubiera independencia. Con frecuencias esperadas bajas se usa Fisher bilateral exacta en tablas 2 × 2, y χ² de Pearson por Monte Carlo con márgenes fijos en tablas mayores. V de Cramér expresa magnitud entre 0 y 1. En 2 × 2 sin fototipo se informa además Phi con signo según el orden de categorías. |
| Edad y `diagnostico1` o `pelo_afro` | Mann-Whitney U bilateral compara distribuciones por rangos. Exige al menos dos observaciones por grupo y variación en edad. Un efecto biserial positivo indica que el grupo `cicatricial` o `true`, según la variable, tiende a tener edades mayores. El método del valor p depende del tamaño de muestra y de los empates. |
| Edad y `diagnostico2`, sexo, centro o dispositivo | Kruskal–Wallis compara las distribuciones por rangos. Exige al menos dos grupos y cinco observaciones por grupo para inferencia, con variación en edad. Épsilon cuadrado de rangos resume la separación global. |
| Edad y fototipo | Spearman bilateral mide si ambos rangos tienden a subir o bajar juntos. Requiere variación en ambas variables y al menos cuatro observaciones para el contraste. Usa permutaciones hasta 500 observaciones y un contraste asintótico por encima de 500. |

Para el χ² asintótico, una tabla 2 × 2 requiere que todas las frecuencias esperadas sean al menos 5. En tablas mayores, se exige al menos 1 en cada celda con margen positivo y al menos 5 en el 80 % de ellas. Los márgenes nulos quedan fuera del contraste. Monte Carlo utiliza 9.999 remuestreos y la semilla efectiva del experimento, registrada en `metodo_valor_p`. El valor p es una estimación con resolución mínima de 0,0001. Las categorías escasas siguen identificables en la tabla. Benjamini–Hochberg abarca todos los contrastes de las parejas seleccionadas con un valor p válido.

### Consideraciones importantes

- Por paciente, se agrupan las etiquetas antes de resolver los metadatos de todas las imágenes por ID. Varios valores válidos distintos se consideran ambiguos. El diagnóstico principal clínico conserva la prioridad de `cicatricial`. Si se agrupa ese diagnóstico, varias clases experimentales distintas hacen ambiguo el campo. La edad representativa sigue siendo la del primer día válido, con la menor edad válida como desempate o cuando faltan fechas. Los filtros se aplican después de resolver estas características. Con filtros, la descripción complementaria por imagen incluye todas las fotos de los pacientes elegibles.
- Por imagen, los filtros se aplican a cada foto. La inferencia se omite si en la población elegible hay IDs repetidos, ausentes o inválidos. Los recuentos de calidad por paciente para esta población usan los metadatos resueltos con todas las fotos originales de cada ID elegible.
- Los totales originales se conservan. `poblacion` del resumen registra los recuentos originales, elegibles y excluidos por filtros en ambas unidades. `motivos_por_filtro` separa los valores ausentes, inválidos, ambiguos y las categorías no seleccionadas en la unidad principal. Esos recuentos pueden solaparse. Por pareja, `observaciones_potenciales` es el denominador elegible y `observaciones_excluidas` cuenta las filas elegibles sin ambos valores utilizables. `configuracion.agrupaciones_efectivas` conserva el mapeo aplicado.
- `calculado` indica que se obtuvo un valor p. `solo_descriptivo` indica que hay observaciones completas pero faltan condiciones para la inferencia, por ejemplo por datos constantes, grupos pequeños o dependencia entre imágenes. `no_calculable` indica que la pareja carece de observaciones completas. Consulta `motivo`, la cobertura y los recuentos de ausentes, inválidos y ambiguos. Los motivos pueden solaparse.
- La exclusión de pacientes con varios centros o dispositivos puede alterar la composición de la muestra. Compara las coberturas antes de interpretar diferencias entre parejas.
- Si falla la generación de gráficos, pueden quedar JSON escritos sin publicar. Con `generar_graficos: false` se conserva el análisis en JSON.

## ExperimentoPrediccionCaracteristicas

**Tipo** `prediccion_caracteristicas`.

### Qué hace

Entrena una sonda lineal para estudiar si la edad, el sexo, el centro, el dispositivo, el fototipo o el pelo afro se pueden predecir a partir de embeddings tricoscópicos. Un backbone preentrenado y congelado transforma cada imagen preparada en un vector. La cabeza `nn.Linear` aprende a transformar ese vector en un valor de edad o en puntuaciones por categoría. Los pesos del backbone se conservan durante el entrenamiento.

### Entradas

| Alias | Tipo | Obligatorio | Descripción |
| --- | --- | --- | --- |
| `train_npz` | `npz` | Sí | NPZ canónico no vacío. `rutas_imagenes` apunta a las imágenes ya preparadas para el backbone. |
| `train_preprocesamiento` | `json` | Sí | Contrato que describe esas imágenes y contiene el SHA-256 de `train_npz`. |
| `validacion_npz` | `npz` | Junto con `validacion_preprocesamiento` | NPZ canónico no vacío, con pacientes e imágenes de origen distintos de los de entrenamiento. |
| `validacion_preprocesamiento` | `json` | Junto con `validacion_npz` | Contrato con el SHA-256 de su NPZ y el mismo perfil de imagen que el entrenamiento. |

Cada NPZ contiene exactamente los once [campos canónicos](#npz-canónico). Todas las filas necesitan un `id_paciente` válido, incluso si más tarde se descartan por su etiqueta. Antes de extraer embeddings se comparan los IDs, la identidad física de los archivos procesados y la procedencia de los NPZ completos. Con contratos v2, la ruta de origen se compara junto a su raíz absoluta y un SHA-256 coincidente identifica una copia exacta aunque cambien el nombre, la raíz, el paciente o el perfil. El diagnóstico indica el tipo de coincidencia, el recuento y hasta ocho ejemplos por tipo. La comparación usa los hashes registrados y funciona aunque los originales ya no estén disponibles.

Con contratos históricos se mantienen las comprobaciones de paciente y archivo físico. Si falta la raíz original, las rutas relativas se comparan cuando los contratos son salidas directas del mismo DAG e identifican el mismo artefacto de origen y el mismo SHA-256 de su NPZ. El resumen avisa de la cobertura limitada para copias binarias cuando falta algún conjunto de hashes. El experimento verifica el hash del NPZ y del JSON cuando el descriptor de entrada lo publica, y siempre vincula cada contrato a su NPZ mediante `sha256_npz`.

#### Contrato de preprocesamiento

Para preparar nuevos conjuntos, utiliza [`ExperimentoPreprocesarImagenes`](#experimentopreprocesarimagenes). Genera contratos v3 con una estrategia geométrica explícita y los identificadores de pesos del checkpoint. Se admiten también v1, v2 y los contratos sin versión guardados en checkpoints. La tabla de pesos inferior corresponde a los contratos sin versión.

| Campo | Contenido requerido |
| --- | --- |
| `backbone_objetivo`, `pesos` | Arquitectura e identificador exacto de los pesos. Los perfiles actuales se documentan en `preprocesar_imagenes`. |
| `resolucion_salida` | Objeto con `ancho` y `alto` enteros positivos y `canales: 3`. Debe coincidir con los archivos y con el perfil. |
| `formato_imagen`, `modo_color`, `tipo_dato` | `png` o `jpeg` como formato real, `RGB` y `uint8`. Las imágenes deben tener tres canales de 8 bits y carecer de transparencia. |
| `transformaciones_aplicadas` | Secuencia configurada de orientación, conversión RGB, recorte de marco opcional y operaciones de la estrategia. |
| `geometria` | Declara estrategia, interpolación y antialias. La evaluación nativa incluye lado corto y CenterCrop. El padding incluye su color. |
| `recorte_marco` | En v3 indica si se solicitó y conserva los valores de los perfiles utilizados. |
| `normalizacion_tensor` | Objeto con `aplicada: false`, `media: [0.485, 0.456, 0.406]` y `desviacion: [0.229, 0.224, 0.225]`, en orden RGB. |
| `sha256_npz` | SHA-256 de los bytes del NPZ asociado, con 64 caracteres hexadecimales en minúsculas. |
| `raiz_imagenes` | En contratos versionados, `imagenes` junto al JSON de origen. En contratos sin versión admite rutas absolutas y rutas relativas a `ruta_dataset` o a `ruta_run_origen` si el JSON se importó. Si el NPZ publica una raíz, debe resolver al mismo directorio. |
| `procedencia` | Obligatoria en contratos versionados. Contiene el SHA-256 del NPZ de origen y el mapa `rutas_origen_por_procesada`. Predicción verifica el mapa, el recuento y los nombres en el orden del NPZ procesado. V2 y v3 exigen también `raiz_imagenes_origen` y `sha256_por_ruta_origen` para todas las rutas originales distintas. |
| `integridad_imagenes` | Obligatoria en v2 y v3. Declara `algoritmo` como `sha256` y un hash en `imagenes_procesadas` por cada ruta del NPZ procesado. |

| Backbone | Identificador de pesos | Resolución de salida | Redimensionado previo declarado |
| --- | --- | --- | --- |
| ResNet-50 (`resnet50`) | `IMAGENET1K_V1` | 224 × 224 | Lado corto 256, bilineal. |
| ViT-Base/16 224 (`vit_b_16`) | `IMAGENET1K_V1` | 224 × 224 | Lado corto 256, bilineal. |
| ConvNeXt-Base (`convnext_base`) | `IMAGENET1K_V1` | 224 × 224 | Lado corto 232, bilineal. |
| DINOv2 ViT-Base/14 (`dinov2_vitb14`) | `dinov2_vitb14_lvd142m` | Ambos ejes múltiplos de 14. | Bicúbico, con lado corto al menos igual al lado menor del recorte. |

Los contratos de train y validación deben declarar el mismo backbone, pesos, resolución, formato y normalización. Los contratos v3 pueden declarar geometrías distintas. Con v2 y v3 los entrenadores leen cada PNG del conjunto una vez antes de la extracción para comprobar con los mismos bytes su SHA-256, decodificación, resolución y formato. Esto añade una pasada de E/S proporcional al tamaño de los PNG. Durante la extracción se comprueba la identidad y los atributos del archivo abierto para detectar sustituciones o cambios desde la verificación. El `DataLoader` lee los píxeles, convierte a `float32`, divide por 255 y normaliza por canal. Las épocas de la cabeza usan los embeddings ya extraídos y el SHA-256 se calcula una sola vez por imagen.

### Parámetros

| Parámetro | Tipo | Obligatorio | Valor por defecto | Descripción |
| --- | --- | --- | --- | --- |
| `caracteristica` | Cadena | Sí | — | `edad`, `sexo`, `centro`, `dispositivo`, `fototipo` o `pelo_afro`. Se entrena una cabeza para una sola característica. |
| `categorias_incluidas` | Lista o `null` | No | `null` | Selección de dos o más categorías distintas. Solo se aplica a clasificación. |
| `backbone` | Cadena | Sí | — | `resnet50`, `vit_b_16`, `convnext_base` o `dinov2_vitb14`. Debe coincidir con el contrato. |
| `epocas` | Entero | No | `30` | Máximo de épocas de entrenamiento de la cabeza. Mayor que cero. |
| `batch_size` | Entero | No | `64` | Tamaño de lote para extraer embeddings y entrenar. Mayor que cero. |
| `learning_rate` | Número | No | `0.001` | Tasa de aprendizaje de AdamW. Finita y mayor que cero. |
| `weight_decay` | Número | No | `0.0001` | Regularización de AdamW. Finita y mayor o igual que cero. |
| `early_stopping` | Booleano | No | `true` | Con validación, detiene el entrenamiento cuando la pérdida deja de mejorar durante la paciencia indicada. El mejor checkpoint se selecciona por validación incluso con esta opción desactivada. |
| `paciencia` | Entero | No | `5` | Épocas consecutivas sin mejora estricta permitidas antes de la parada anticipada. Mayor que cero. |
| `ponderar_por_paciente` | Booleano | No | `true` | Iguala el peso total de cada paciente dentro de cada partición. Con `false` cada imagen tiene el mismo peso. También afecta a la normalización de edad calculada en train. |
| `dispositivo_calculo` | Cadena | No | `"auto"` | `auto` elige CUDA si está disponible y CPU en otro caso. `cpu` fuerza CPU y `cuda` exige una GPU CUDA visible para PyTorch. |
| `num_workers` | Entero | No | `0` | Procesos de carga de imágenes para la extracción de embeddings. Cero carga en el proceso principal. |

Con `null`, sexo, fototipo y pelo afro conservan sus vocabularios canónicos y centro y dispositivo usan las categorías observadas en train. Una selección explícita conserva el orden canónico relativo en los vocabularios fijos y ordena alfabéticamente centros y dispositivos. Sexo usa las etiquetas canónicas, fototipo los enteros del 1 al 6 o sus representaciones numéricas admitidas por el NPZ, y pelo afro admite booleanos JSON y los valores que se normalizan a `"false"` y `"true"`. Centro y dispositivo usan el texto exacto. Se rechazan categorías duplicadas tras normalizar y cualquier selección en la regresión de edad.

La selección se aplica por igual a train y validación. Los solapamientos y las contradicciones válidas de sexo, fototipo o pelo afro dentro de un paciente se comprueban antes del filtro. Train necesita al menos dos categorías observadas y, si se aporta validación, esta debe conservar alguna muestra utilizable. Las categorías seleccionadas sin ejemplos se mantienen en el vocabulario. La ponderación por paciente y `datos.train.distribucion` se calculan sobre las imágenes utilizadas. El resumen distingue los valores ausentes, inválidos o fuera del vocabulario de las exclusiones solicitadas. Registra tanto los pacientes con alguna imagen excluida por configuración como los pacientes que quedan sin imágenes utilizables por ese filtro.

Las advertencias identifican las categorías ausentes, las presentes en validación sin ejemplos de train y las que tienen poco soporte por paciente. Menos de cinco pacientes es un umbral descriptivo. Entre las clases con al menos cinco pacientes se señala una diferencia de diez veces o más respecto a la clase con mayor soporte en esa partición.

### Salidas

| Clave del artefacto | Formato | Condición de generación | Contenido |
| --- | --- | --- | --- |
| `modelo_caracteristica` | Checkpoint PyTorch (`pt`) | Previsto al completar el entrenamiento, si se guarda correctamente. | `modelo_caracteristica.pt` contiene el formato de checkpoint, los pesos del backbone y de la cabeza seleccionada, dimensiones, vocabulario o normalización de edad, y el contrato de imagen. |
| `resumen_entrenamiento` | JSON (`json`) | Previsto al completar el entrenamiento. Su escritura se intenta aunque falle el guardado del modelo. | `resumen_entrenamiento.json` registra característica, backbone y pesos, configuración, semilla, dispositivo, entradas y hashes, muestras utilizadas y descartadas, épocas, pérdidas, selección y motivo de parada, estado del checkpoint y datos de reproducibilidad. |

El resumen guarda en `resultado.sha256_checkpoint` el SHA-256 de los bytes del archivo definitivo. La misma huella identifica el artefacto `modelo_caracteristica`. La figura `graficos/historial_perdidas.png` muestra las pérdidas registradas, marca la época del checkpoint y señala la parada anticipada cuando ocurre en otra época. Se guarda como archivo del experimento fuera del registro de artefactos. `mostrar_imagenes` controla si también se muestra en pantalla.

### Ejemplo de configuración

Fragmento con dos pasos, `6` y `7`, para insertar dentro del objeto `experimentos`. Supone que el productor `1` de la ejecución anterior publicó los dos NPZ de imágenes preparadas y sus contratos, con las claves y tipos indicados. Esas claves identifican artefactos del origen. Sustituye ruta, ID y claves por los de tu ejecución. El [ejemplo del repositorio](../../configuraciones/ejemplo_prediccion_caracteristicas.json) muestra la misma conexión para DINOv2 con `pelo_afro` como objetivo.

```json
{
  "6": {
    "id": 6,
    "type": "importar_artefactos",
    "ruta_run_origen": "../Resultados_Experimentos/ejecucion_con_imagenes_preparadas",
    "id_experimento_origen": 1,
    "artefactos_a_importar": [
      {"clave_origen": "train_procesado", "clave_salida": "train_procesado", "tipo": "npz"},
      {"clave_origen": "contrato_train", "clave_salida": "contrato_train", "tipo": "json"},
      {"clave_origen": "validacion_procesada", "clave_salida": "validacion_procesada", "tipo": "npz"},
      {"clave_origen": "contrato_validacion", "clave_salida": "contrato_validacion", "tipo": "json"}
    ]
  },
  "7": {
    "id": 7,
    "type": "prediccion_caracteristicas",
    "caracteristica": "fototipo",
    "backbone": "resnet50",
    "batch_size": 32,
    "early_stopping": true,
    "dependencias": [
      {
        "id_experimento": 6,
        "artefactos": [
          {"clave": "train_procesado", "entrada": "train_npz"},
          {"clave": "contrato_train", "entrada": "train_preprocesamiento"},
          {"clave": "validacion_procesada", "entrada": "validacion_npz"},
          {"clave": "contrato_validacion", "entrada": "validacion_preprocesamiento"}
        ]
      }
    ]
  }
}
```

Contrato JSON ilustrativo para el NPZ de entrenamiento del ejemplo. Sustituye el hash por el SHA-256 real de ese NPZ y la raíz por la ubicación de las imágenes. En el ejemplo importado, `imagenes_train` se resuelve desde la ejecución de origen.

```json
{
  "backbone_objetivo": "resnet50",
  "pesos": "IMAGENET1K_V1",
  "resolucion_salida": {"ancho": 224, "alto": 224, "canales": 3},
  "formato_imagen": "png",
  "modo_color": "RGB",
  "tipo_dato": "uint8",
  "transformaciones_aplicadas": ["conversion_rgb", "redimensionado", "recorte_central"],
  "geometria": {"lado_corto": 256, "interpolacion": "bilinear", "antialias": true},
  "normalizacion_tensor": {
    "aplicada": false,
    "media": [0.485, 0.456, 0.406],
    "desviacion": [0.229, 0.224, 0.225]
  },
  "sha256_npz": "0000000000000000000000000000000000000000000000000000000000000000",
  "raiz_imagenes": "imagenes_train"
}
```

### Ejemplo de uso o interpretación

El ejemplo entrena una cabeza con una salida por fototipo, de 1 a 6. El resumen permite comprobar qué categorías estuvieron representadas en train, cuántas imágenes se descartaron y qué época se guardó. Con validación se conserva la primera época que obtiene la pérdida de validación mínima. Si retiras las dos entradas de validación, se ejecutan todas las épocas y se guarda la última.

Para reutilizar el modelo, conserva el archivo `.pt` y su entorno compatible. El cargador `cargarCheckpoint` de `src.utils.utils_entrenamiento` restaura el backbone, la cabeza y los metadatos. La posición de cada puntuación de clasificación corresponde al `vocabulario` guardado. En regresión de edad, recupera los años con la media y escala guardadas, mediante `convertirEdadAnios`. Para aplicar el modelo a otra imagen se requiere el mismo perfil de imagen. La restauración de DINOv2 necesita además el código local de la revisión registrada en el checkpoint, en la caché de PyTorch Hub.

### Consideraciones importantes

- Edad es una regresión con `SmoothL1Loss` sobre edades normalizadas con la media y escala de train. Si la desviación de entrenamiento es casi nula se usa una escala de 1 año. Las características categóricas se entrenan con entropía cruzada. El vocabulario es fijo para sexo, fototipo y pelo afro. En la clasificación binaria las salidas siguen el orden `false`, `true`. En centro y dispositivo se construye a partir de las categorías observadas en train.
- Se descartan etiquetas ausentes o inválidas y categorías de validación ajenas al vocabulario de train. Se requieren al menos dos categorías observadas en train para clasificar, y muestras utilizables en cada partición suministrada. El NPZ conserva una fila por imagen y la ponderación opcional evita que el número de imágenes por paciente determine su peso total.
- La verificación de imágenes compartidas identifica el mismo archivo físico aunque se alcance por rutas distintas. Las copias de un archivo en ubicaciones independientes requieren una comprobación de contenido en la preparación de los conjuntos.
- El entrenamiento necesita los pesos oficiales. PyTorch usa su caché o los descarga si faltan. DINOv2 también requiere el código de la revisión fijada. La extracción conserva los embeddings en RAM y usa lotes en el dispositivo seleccionado.
- Las pérdidas sirven para seguir el entrenamiento y, con validación, seleccionar la época. La estimación de generalización requiere una evaluación independiente con pacientes reservados.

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

En `prediccion_caracteristicas`, conecta el NPZ y el JSON a `train_npz` y `train_preprocesamiento`, y sus equivalentes de validación. En `baselines`, conecta el train original a `train_npz` y cada par procesado a `train_<backbone>_npz` y `preprocesamiento_<backbone>`. Los evaluadores neuronales reciben `dataset_preprocesado` y `configuracion_preprocesamiento` como `evaluacion_npz` y `evaluacion_preprocesamiento`. Cada predictor debe recibir un tratamiento compatible con su checkpoint. El JSON `geometria_imagenes` documenta el tratamiento por fila.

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

Usa `generar_particiones` sobre el NPZ de T para obtener K folds de igual proporción, separados por paciente. Prepara cada fold con `preprocesar_imagenes`. Declara por entrada el mismo número de folds, en el mismo orden y a partir de la misma partición original. Cada elemento de `folds` contiene los alias `npz` y `preprocesamiento`, que apuntan respectivamente a `dataset_preprocesado` y `configuracion_preprocesamiento`. Los alias deben aparecer en `dependencias`. Las entradas equivalentes pueden usar los mismos alias.

El contrato JSON determina los pesos compatibles, la geometría y la normalización. Para comparar checkpoints oficiales compatibles de una arquitectura, selecciona el perfil `pesos` en el productor de cada fold. Por ejemplo, ResNet-50 admite `IMAGENET1K_V1` e `IMAGENET1K_V2`. Una entrada mantiene el mismo perfil en todos sus folds. Varias entradas pueden compartir arquitectura y usar distintos pesos o geometrías.

El experimento compara por posición el tamaño, los pacientes, las etiquetas clínicas y, cuando hay procedencia, las rutas y huellas originales. Para contratos históricos que carecen de identidad verificable, se requiere conservar el orden de las filas y el resumen registra la comprobación disponible. Dentro de cada entrada, los pacientes y las rutas procesadas deben ser disjuntos. También se comprueban las rutas originales con la procedencia disponible y los SHA-256 publicados de las imágenes originales. Una copia exacta puede detectarse aunque cambien el paciente y el nombre, sin abrir los originales. Si un contrato histórico carece de hashes, la comprobación se limita a las identidades que permite establecer su procedencia. Los folds pueden registrar distintos dispositivos. Si comparten un identificador de perfil de recorte, su definición debe ser coherente en todos los folds donde aparezca. Los NPZ deben contener etiquetas válidas para el diagnóstico elegido y cada conjunto de entrenamiento debe contener todas las clases. El mapping original a experimental se lee de `metadata.clases_experimentales` de cada artefacto. Para AA frente a AGA, filtra T y agrupa FAGA y MAGA mediante `agrupaciones_clases` en `generar_particiones`.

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

## ExperimentoEvaluarPrediccionCaracteristicas

**Tipo** `evaluar_prediccion_caracteristicas`. [Implementación](analisis_BD/evaluar_prediccion_caracteristicas.py).

Evalúa un modelo auxiliar de `prediccion_caracteristicas` con backbone congelado y cabeza lineal. La clasificación admite `sexo`, `fototipo`, `centro`, `dispositivo` y `pelo_afro`. La regresión predice `edad` en años. Frente al evaluador diagnóstico, cada instancia analiza una sola sonda auxiliar y puede añadir su propia referencia de entrenamiento. La capacidad predictiva de una sonda por sí sola no demuestra el uso de esa característica por un clasificador diagnóstico.

### Entradas y procedencia

| Alias | Tipo | Requisito |
| --- | --- | --- |
| `modelo` | `pt` | Obligatorio. Salida `modelo_caracteristica` con los estados completos del backbone y la cabeza. |
| `evaluacion_npz` | `npz` | Obligatorio. Dataset canónico de evaluación, asociado a su contrato de preprocesamiento. |
| `evaluacion_preprocesamiento` | `json` | Obligatorio para clasificación y regresión. Salida `configuracion_preprocesamiento` del productor de ese NPZ. |
| `resumen_entrenamiento` | `json` | Obligatorio con `calcular_baseline: true`. Si se incluye sin baseline se verifica y registra su procedencia. |

El DAG permite usar salidas de la misma ejecución o copiarlas mediante `importar_artefactos`. Importa el modelo y su resumen desde el mismo productor de entrenamiento. Se calculan los SHA-256 de las entradas y se comprueba cualquier hash publicado. Para vincular el resumen con el checkpoint se comprueban los metadatos declarados, la procedencia, la identidad del productor, el nombre del checkpoint, la época y la huella del checkpoint cuando está disponible. Con el formato histórico, la identidad del productor y los metadatos coherentes respaldan el vínculo. El resumen de evaluación indica que falta una huella que autentique directamente el checkpoint desde el JSON de entrenamiento.

El checkpoint determina la característica, la arquitectura y el vocabulario. El parámetro `tipo_tarea` permite planificar las salidas antes de abrir el PT. Durante la ejecución se comprueba que coincida con el modelo. Un checkpoint que declara `clasificacion_multiclase` admite dos categorías y se evalúa como clasificación con el mismo procedimiento que uno binario. Se rechazan los modelos diagnósticos, los componentes activos de calibración o decisión personalizados y los checkpoints incompatibles.

### Muestras e inferencia

Se usan las reglas del NPZ canónico para interpretar etiquetas e identificadores. La cobertura distingue etiquetas ausentes, inválidas o contradictorias, categorías válidas excluidas por la selección experimental y categorías desconocidas por el vocabulario entrenado. Registra el índice de fila, paciente, ruta, valor original y motivo. Para sexo, fototipo y pelo afro se comprueba la consistencia por paciente antes de aplicar la selección. Los indicadores describen las categorías admitidas por el modelo. El orden y los tipos del vocabulario se conservan incluso si falta alguna categoría en evaluación. Las categorías canónicas de `pelo_afro` son `"false"` y `"true"`.

Antes de inferir, se resuelve la raíz desde el par NPZ y JSON, se verifica que el SHA-256 del NPZ corresponda al contrato y se compara el tratamiento con el checkpoint mediante las mismas reglas del evaluador diagnóstico. Las imágenes elegibles se decodifican con `ImagenesPreparadas`, se convierten a RGB y se escalan y normalizan una sola vez. Si el contrato o el descriptor publican hashes de PNG, se verifican para las imágenes elegibles. Un ID de paciente inválido, un conjunto vacío, la falta de etiquetas utilizables, una imagen elegible ilegible o una salida neuronal inválida provocan un fallo de evaluación.

El modelo se restaura con sus pesos guardados y se ejecuta en modo de evaluación, sin gradientes y por lotes. Para DINOv2 se requiere el código de la revisión fijada en la caché local de Torch Hub. Se calculan las probabilidades categóricas con softmax y se decide por argmax en orden de vocabulario, sin calibración ni umbrales personalizados. Para edad se conservan las salidas normalizadas y se convierten a años con `salida × escala_edad_train + media_edad_train`. La escala efectiva puede diferir de la desviación del entrenamiento. Cuando el checkpoint contiene huellas de pacientes de entrenamiento o validación, se comprueban contra el NPZ completo antes de filtrar. Se verifica también la disjunción de orígenes cuando los contratos la documentan. Los checkpoints históricos pueden tener procedencia insuficiente para certificar la disjunción de pacientes.

### Baseline interno

- **Clasificación.** `baseline_mayoritaria` utiliza la categoría con más imágenes en `datos.train.distribucion`. Resuelve los empates con la primera categoría del vocabulario. Publica probabilidades deterministas de 1 y 0 y marca los logits como no disponibles.
- **Regresión.** `baseline_media` utiliza `datos.train.edades.media`, la media descriptiva no ponderada por imagen. La media del checkpoint puede ponderar por paciente y se usa para la desnormalización del modelo.

Ambas referencias usan exclusivamente estadísticas del entrenamiento y predicen sobre las mismas filas elegibles que el modelo. Cuando faltan estadísticas requeridas o la procedencia es incompatible, se registra el fallo en lugar de sustituir la referencia con datos de evaluación.

### Parámetros

| Parámetro | Valor por defecto | Función |
| --- | --- | --- |
| `tipo_tarea` | Obligatorio | `clasificacion` o `regresion`. Selecciona las opciones y salidas aplicables. |
| `calcular_baseline` | `false` | Activa la mayoritaria o la media de entrenamiento, según la tarea. |
| `batch_size` | `64` | Imágenes por lote de inferencia. |
| `dispositivo_calculo` | `"auto"` | Selección automática, `"cpu"` o `"cuda"`. |
| `num_workers` | `0` | Trabajadores de carga de imágenes. |
| `calcular_<métrica>` | `true` | Activa cada estadística aplicable y su representación gráfica. |
| `analizar_predicciones`, `analizar_residuos` | `true` | Activa los análisis descriptivos en regresión. |
| `modalidades_evaluacion` | `["imagen"]` | Comparte las [modalidades y reglas de cobertura por paciente](#modalidades-y-soporte-por-paciente). |
| `bootstrap` | `null` | Comparte las [opciones de remuestreo y comparación](#bootstrap-agrupado-y-comparaciones). |

Declara solo opciones de la tarea elegida. Con todas las estadísticas desactivadas se conservan predicciones, cobertura con su gráfico y resumen.

### Métricas y gráficos

**Clasificación.** Las métricas y los gráficos usan las [convenciones del evaluador diagnóstico](#salidas-y-gráficos), incluido el macro sobre el vocabulario completo. La cobertura por modalidad, los avisos por soporte y la distinción entre AUPRC trapezoidal y Average Precision siguen el mismo contrato.

**Regresión.** Las barras individuales muestran el valor o `N/D`. La comparativa general usa figuras con escalas separadas por unidad.

| Métricas | Unidad | Interpretación |
| --- | --- | --- |
| `mae`, `rmse`, `medae` | Años | Media del error absoluto, raíz del error cuadrático medio y mediana del error absoluto. |
| `mse` | Años al cuadrado | Media del error cuadrático. |
| `sesgo` | Años | Media de la predicción menos el valor real. Un resultado positivo indica sobreestimación y uno negativo, infraestimación. |
| `r2` | Adimensional | Coeficiente de determinación. 1 indica ajuste perfecto. Un valor negativo indica que el error cuadrático supera al de la constante igual a la media real de evaluación. Esa media es una referencia matemática del R². |
| `pearson`, `spearman` | Adimensional | Asociación lineal y por rangos. Una correlación alta por sí sola no demuestra precisión. |

R² y correlaciones requieren al menos dos observaciones y variación en los valores reales. Pearson y Spearman requieren además predicciones no constantes. Un valor indefinido se guarda como `null` con motivo. Los errores que sí se pueden calcular se conservan.

En la modalidad ponderada, MedAE es la mediana por masa de peso, con el punto medio cuando se alcanza exactamente la mitad entre dos valores. Pearson usa covarianza y varianzas ponderadas. Spearman calcula Pearson ponderado sobre rangos medios por masa, incluidos los empates. Los análisis descriptivos usan la distribución ponderada para sus percentiles e histogramas, y la desviación típica poblacional en esta modalidad.

`analisis_predicciones` describe las edades reales y predichas con observaciones, media, mediana, desviación típica muestral, extremos y percentiles 5, 25, 50, 75 y 95. Su dispersión usa la misma escala en ambos ejes e incluye `y = x`. `analisis_residuos` describe el error firmado y absoluto, con histograma de intervalos compartidos y dispersión frente a la edad real con referencia en cero. Las figuras se guardan en `graficos/`. El parámetro global `mostrar_imagenes` controla su visualización durante la ejecución.

### Salidas y ejemplo

| Salida | Contenido |
| --- | --- |
| `predicciones.npz` | Índice de fila del NPZ canónico, identificadores, rutas, etiquetas originales y predicciones ordenadas por modelo. Se carga con `allow_pickle=False`. `procedencia_json` contiene las fuentes, sus hashes y el criterio del baseline si se calculó. Incluye el vector de pesos cuando se solicita. |
| `predicciones_paciente.npz` | Salida de la modalidad agregada con el objetivo, número de imágenes, predicciones y probabilidades cuando corresponde. |
| `cobertura_evaluacion.json` | Recuentos y proporciones por imagen y paciente, distribución categórica y detalle de exclusiones. Incluye una figura. |
| `resumen_evaluacion.json` | Configuración, modelo, dispositivo, procedencia, cobertura, tiempo de inferencia, estadísticas, gráficos e incidencias. |
| JSON por estadística | Un documento por métrica o análisis habilitado con los resultados de todos los modelos evaluados. |

El NPZ categórico guarda el vocabulario en su tipo original, las etiquetas reales, sus índices y los logits y probabilidades en el orden de `nombres_modelos`. Las probabilidades originales y finales coinciden. El marcador `logits_disponibles` identifica las filas que contienen logits, con `NaN` en el array NPZ para la referencia determinista. El NPZ de edad guarda `valores_reales`, `predicciones` en años y `salidas_normalizadas_modelo`. Las salidas previstas suman 15 artefactos para clasificación y 13 para regresión con todas sus opciones activas. Los gráficos acompañan a los JSON en el directorio de resultados del experimento. Un fallo de publicación por estadística se registra en `artefactos_fallidos` y el resumen señala el resultado parcial.

El [JSON de ejemplo](../../configuraciones/ejemplo_evaluar_prediccion_caracteristicas.json) configura dos ramas, sexo con `categorias_incluidas: ["M", "V"]` y regresión de edad, con ResNet-50 y sus dos referencias internas. Las dos ramas habilitan las tres modalidades y 2.000 remuestreos agrupados. Crea tres conjuntos de desarrollo disjuntos por paciente para entrenamiento, selección de época y evaluación, y preprocesa cada conjunto. Las dos ramas enlazan el mismo par de evaluación como `evaluacion_npz` y `evaluacion_preprocesamiento`. Ajusta `ruta_dataset` y las rutas de los CSV a tus imágenes y metadatos locales. Se requieren etiquetas de sexo y fechas válidas para las ramas correspondientes y pesos de ResNet-50 para el entrenamiento.

```bash
python main.py --config configuraciones/ejemplo_evaluar_prediccion_caracteristicas.json --check
python main.py --config configuraciones/ejemplo_evaluar_prediccion_caracteristicas.json
```

## Ejemplos de utilización conjunta

| Flujo | Productor y clave | Consumidor y alias | Resultado |
| --- | --- | --- | --- |
| Auditoría y particiones | Auditoría, `inventario_auditado` e `incidencias_calidad`. | Particiones, con ambos alias del mismo nombre. | NPZ y CSV que reflejan qué imágenes se conservaron o excluyeron según la auditoría. |
| Particiones y estadísticas | Particiones, `train` o `dataset_completo`. | Estadísticas, `dataset_npz`. | Descripción del conjunto seleccionado. Para `dataset_completo`, activa `generar_dataset_completo`. |
| Particiones y correlaciones | Particiones, `train` o `dataset_completo`. | Correlaciones, `dataset_npz`. | Asociaciones calculadas en el conjunto seleccionado. |
| Importación y estadísticas | Importación, por ejemplo `ryc_completo` de tipo `npz`. | Estadísticas, `dataset_npz`. | Análisis de una copia verificada del NPZ publicado en otra ejecución. |
| Importación y predicción | Importación, NPZ y JSON de entrenamiento y, si procede, de validación. | Predicción, `train_npz` y `train_preprocesamiento`, y opcionalmente los dos alias de validación. | Entrenamiento con imágenes preparadas y accesibles, y con el contrato requerido por el backbone. |
| Baselines y evaluación | Baselines, `resnet50_nn_linear_diagnostico1` y `mayoritaria_diagnostico1`. | Evaluación, `modelo` y `baseline_mayoritaria`, con un NPZ de evaluación separado de train. | Predicciones por imagen y una comparación de las métricas habilitadas. |

### Pipeline completo de auditoría, particiones y análisis

Guarda este JSON como `configuraciones/analisis_experimentos.json`. Ajusta `ruta_dataset` a un directorio canónico accesible y las listas de etiquetas a los nombres reales de sus carpetas. El ejemplo necesita al menos tres pacientes elegibles para repartir. Los atributos disponibles en el NPZ dependen de los metadatos de origen. Si están en CSV, puedes añadir al paso `2` las rutas de los CSV descritos en [su sección de entradas](#experimentogenerarparticiones).

```json
{
  "id": 20,
  "ruta_dataset": "../Datos",
  "global_seed": 42,
  "mostrar_imagenes": false,
  "politica_resultados": "blando",
  "experimentos": {
    "1": {
      "id": 1,
      "type": "auditoria_calidad",
      "diagnosticos_1_permitidos": ["cicatricial", "no cicatricial", "no_cicatricial"],
      "diagnosticos_2_permitidos": ["LPP", "AA", "androgenetica", "FAGA"],
      "comprobar_calidad_visual": true
    },
    "2": {
      "id": 2,
      "type": "generar_particiones",
      "dependencias": [
        {
          "id_experimento": 1,
          "artefactos": [{"clave": "inventario_auditado"}, {"clave": "incidencias_calidad"}]
        }
      ],
      "particiones": [
        {"nombre": "train", "proporcion": 0.6},
        {"nombre": "validacion", "proporcion": 0.2},
        {"nombre": "test", "proporcion": 0.2}
      ],
      "generar_dataset_completo": true
    },
    "3": {
      "id": 3,
      "type": "estadisticas_bd",
      "nombre_conjunto": "Conjunto completo tras la auditoría",
      "dependencias": [
        {"id_experimento": 2, "artefactos": [{"clave": "dataset_completo", "entrada": "dataset_npz"}]}
      ]
    },
    "4": {
      "id": 4,
      "type": "correlaciones",
      "nombre_conjunto": "Conjunto completo tras la auditoría",
      "calcular_diagnostico2": false,
      "calcular_entre_atributos": true,
      "pares_atributos": [["centro", "dispositivo"], ["edad", "fototipo"], ["edad", "pelo_afro"]],
      "dependencias": [
        {"id_experimento": 2, "artefactos": [{"clave": "dataset_completo", "entrada": "dataset_npz"}]}
      ]
    }
  }
}
```

Desde la raíz del proyecto, con el entorno activo, comprueba el plan antes de ejecutarlo.

```bash
python main.py --config configuraciones/analisis_experimentos.json --check
python main.py --config configuraciones/analisis_experimentos.json
```

Los pasos `3` y `4` usan las mismas imágenes aceptadas. Para estudiar solo train, cambia `clave` a `train` y `nombre_conjunto` en el consumidor correspondiente. Si trabajas con Dataset_RyC, el repositorio incluye una [configuración de auditoría y análisis del conjunto completo](../../configuraciones/dataset_ryc_analisis_completo.json) con todos los bloques descriptivos y todas las parejas activadas. Sus dos particiones auxiliares cumplen el mínimo exigido, y los análisis consumen la unión de imágenes aceptadas.

## Consideraciones generales

- Las rutas relativas declaradas en el JSON se interpretan desde la carpeta que contiene la configuración. Las rutas de imagen en un NPZ se interpretan según la raíz que requiera su consumidor. El pipeline necesita un `ruta_dataset` accesible y, para una ejecución real, algún archivo compatible con el manifiesto del dataset. Consulta la [guía de reproducibilidad](../../README.md#reproducibilidad-y-buenas-prácticas).
- `--check` valida la configuración, el acceso al directorio del dataset, los productores, sus claves previstas y el destino. La apertura de entradas, los contratos de contenido, los hashes, la comprobación de imágenes y el entrenamiento se realizan al ejecutar. Revisa los tipos y alias de las tablas antes de preparar una ejecución.
- Los archivos de cada paso quedan en `Resultados/<type>_<id>/` dentro de la ejecución. Consulta su `resultados.json` para comprobar qué artefactos se publicaron. Las figuras guardadas junto a los resultados son archivos auxiliares. Las dependencias deben pedir claves de artefactos publicadas.
- Conserva la configuración, la semilla, las versiones del entorno y la relación con las entradas. La semilla hace reproducible el reparto con las mismas fuentes y opciones. Las diferencias de dispositivo o versiones pueden afectar al entrenamiento. Para estudiar generalización, conserva grupos de pacientes disjuntos y comprueba las imágenes duplicadas.




