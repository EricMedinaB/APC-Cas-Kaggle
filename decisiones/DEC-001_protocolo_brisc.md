# DEC-001 · Manifest y protocolo de EDA para BRISC

**Fecha** 2026-12-13  
**Fase** Preparación de datos y EDA  
**Configuraciones** `auditoria_brisc_original.json` y `eda_brisc.json`

## Contratos

- `relative_path` es la clave por imagen. Las rutas usan `/` desde la raíz de la versión del dataset. El índice del nombre se comprueba dentro de su split. La secuencia de clasificación es T1 y el código de ausencia de tumor observado es `no`.
- El CSV es la fuente científica común de la ejecución. El JSON replica sus datos con enteros y valores nulos tipados. Las firmas cubren los archivos completos. El directorio canónico es `brisc_manifest/` y la exportación de referencia se conserva en `brisc_manifest_original/`. Git protege los bytes firmados al hacer checkout.
- `reproducibilidad.json` registra `hash_manifest` junto a la huella física preexistente. Las salidas científicas registran ambas huellas. El CSV visual añade esquema, split y SHA-256 del archivo. Su consumidor valida esas propiedades, las claves únicas, la cobertura de train y la unión uno a uno.
- La auditoría puede finalizar correctamente con estado de calidad `no_apto`. Los fallos de integridad se registran como incidencias. La generación de folds comprueba esos mismos hechos directamente. Su único resultado de asignación es un CSV `relative_path,fold`.

## Definiciones y decisiones de análisis

- El target es nominal. Los planos y resoluciones exactas se tratan como categorías. Anchura, altura, tamaño de archivo y los atributos visuales se analizan como variables numéricas.
- Un campo ausente está vacío o no se pudo reconstruir. Un valor inválido contradice el nombre, las carpetas o el vocabulario, tiene un tipo incorrecto o repite una identidad. Archivos ausentes y JPEG ilegibles se contabilizan aparte. Los píxeles oscuros reflejan intensidad.
- La auditoría decodifica el JPEG completo. Una imagen constante es un error de calidad. En una imagen no constante, al menos el 99 % de los píxeles a intensidad ≤ 5 o una desviación típica < 2 generan avisos para revisión. Ambos umbrales se aplican en grises de 8 bits. Su finalidad es técnica.
- Una copia exacta comparte el SHA-256 de los bytes. Cada grupo conserva todas las rutas y puede pertenecer simultáneamente a varios tipos. Las copias redundantes se cuentan como el tamaño del grupo menos uno. Los casos ilustrativos del resumen proceden de train.
- La resolución se define como ancho × alto. La proporción exacta divide ambas dimensiones por su máximo común divisor. Los porcentajes descriptivos usan todas las filas del grupo indicado. Las distribuciones condicionadas usan el soporte de la categoría condicionante. En la estratificación oficial, la diferencia se expresa como porcentaje de test menos porcentaje de train, en puntos porcentuales.
- Las medidas de intensidad, fondo y entropía se calculan en grises sobre los píxeles originales. Para textura y gradientes se escala el lado mayor a 256 píxeles con interpolación bilineal, conservando la proporción y sin relleno. La región no oscura contiene intensidades > 5. Es una aproximación descriptiva basada en intensidad. No hay información sobre escala física ni una delimitación anatómica.
- GLCM usa 16 niveles y cuatro desplazamientos fijos. Se calcula cada descriptor sobre la matriz simétrica normalizada de cada desplazamiento y se promedian las medidas definidas. La densidad de contornos es la fracción de píxeles interiores con magnitud Sobel, dividida por 8, de al menos 20. Una región vacía o la falta de varianza en la correlación GLCM dejan su valor ausente.
- Pearson y Spearman usan pares válidos. Las matrices incluyen sus tamaños muestrales. V de Cramér aplica corrección por sesgo y advierte si más del 20 % de las frecuencias esperadas son menores de 5. Las tablas de contingencia conservan ambos condicionamientos, recuentos y soporte. En resolución y proporción se ordena también por distancia de variación total entre el perfil de diagnósticos de cada categoría y la población correspondiente. η² describe las diferencias de medias entre grupos. Un valor indefinido se guarda como `null`.
- Las asociaciones se estudian en train completo, por plano y tras restringir el tamaño a 512 × 512 o a imágenes cuadradas. Las restricciones cambian la población. Su cobertura por clase acompaña las comparaciones.

## Separación de test y criterio de folds

El test oficial solo participa en las comprobaciones descriptivas y de integridad. `StratifiedKFold` usa cinco folds por defecto, mezcla las rutas previamente ordenadas con la semilla efectiva del pipeline y estratifica por `tumor_label + "_" + plane_code`. Cada ruta de train aparece en una única fila. Se exige soporte para los doce estratos, se comprueba el equilibrio de recuentos y se rechazan duplicados entre test y train o en distintos folds. Los avisos de calidad se publican para revisión y los errores de integridad impiden generar particiones. La verificación de folds inspecciona el contenido de test únicamente para validar que el archivo se pueda decodificar.

BRISC carece de identificadores de paciente. Dos archivos de pacientes compartidos, cortes relacionados o imágenes casi idénticas pueden tener SHA-256 distintos. La depuración y los criterios definitivos de exclusión quedan pendientes. Las transformaciones aprendidas y la selección del modelo corresponden a los futuros folds de entrenamiento. Las asociaciones exploratorias describen los datos y sus posibles atajos técnicos.

## Evidencia local y aplicación

La auditoría inicial validó 6.000 JPEG y encontró 46 grupos de duplicados exactos. Siete grupos se solapan entre las particiones oficiales, con nueve imágenes de train y siete de test implicadas. Trece grupos presentan etiquetas de plano distintas. El resumen de auditoría registra estado `no_apto` para aplicar el protocolo de folds a esta versión. Los pipelines completos y la reutilización del CSV visual se verificaron con datos sintéticos.
