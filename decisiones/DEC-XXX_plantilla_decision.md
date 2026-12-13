# DEC-XXX — [Título de la decisión]

## Información general

- **ID:** DEC-XXX
- **Fecha (UTC):** AAAA-MM-DD
- **Responsable(s):** [Persona o equipo]
- **Estado:** Propuesta / Aprobada / Descartada / Sustituida
- **Fase:** [Backbones / Fine-tuning / Calibración / XAI / Otra]

## 1. Contexto y objetivo

**Pregunta que queremos resolver:**

[Explicar qué decisión debemos tomar y por qué es necesaria.]

## 2. Evidencia utilizada

**Ejecuciones y experimentos de origen:**

| Run | ID de experimento | Resultado o artefacto consultado |
|---|---|---|
| [Run de origen] | [ID] | [Archivo o clave del artefacto] |

**Datos utilizados:** [Train / validación cruzada / predicciones out-of-fold / otros datos de desarrollo]

**Resultados relevantes:**

| Candidato | Métrica principal | Otras métricas / coste | Observaciones |
|---|---|---|---|
| [Candidato A] | [Valor] | [Valores] | [Observaciones] |
| [Candidato B] | [Valor] | [Valores] | [Observaciones] |

## 3. Criterios de decisión

- **Métrica principal:** [Nombre y dirección: maximizar/minimizar]
- **Criterios secundarios:** [Estabilidad, diversidad arquitectónica, tiempo, memoria GPU, etc.]
- **Restricciones:** [Recursos, compatibilidad, requisitos clínicos, etc.]

## 4. Decisión tomada

**Seleccionado(s):** [Modelos, métodos o configuraciones elegidos]

**Descartado(s) o pospuesto(s):** [Alternativas y motivos]

**Justificación:**

[Explicar por qué se han seleccionado estas opciones utilizando la evidencia anterior.]

## 5. Protección de la evaluación final

- **¿Se han utilizado resultados de test interno para decidir?** No / Sí (explicar)
- **¿Se han utilizado resultados de test externo para decidir?** No / Sí (explicar)
- **¿Se han modificado los criterios después de ver los resultados?** No / Sí (explicar)

Las decisiones de selección deben basarse en datos de desarrollo, sin utilizar los tests finales para elegir modelos o hiperparámetros.

## 6. Aplicación y seguimiento

- **Runs que aplican esta decisión:** [IDs o rutas]
- **Configuraciones o artefactos derivados:** [Referencias]
- **Pendientes y riesgos:** [Cuestiones abiertas]
- **Decisión sustituida por:** [ID, si procede]

## 7. Aprobación y notas

[Acuerdos del equipo, fecha de aprobación u observaciones adicionales.]
