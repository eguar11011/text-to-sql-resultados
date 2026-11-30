# Resultados Text-to-SQL con esquemas completos y reducidos

Evaluación de Qwen2.5-Coder-7B-Instruct, Qwen2.5-7B-Instruct y Aya Expanse 8B sobre Spider y BIRD en validación y Catastro en transferencia. Cada escenario registró 7.944 resultados. En el escenario con esquema completo, 80 registros de Aya Expanse en Catastro corresponden a exclusiones por contexto.

| Artefacto | Contenido |
| --- | --- |
| [Informe final en Word](evaluacion_text_to_sql/informe.docx) | Procesamiento, entrenamiento de mBERT, selección de tablas y columnas y comparación de calidad del SQL. |
| [Métricas agregadas](evaluacion_text_to_sql/metricas.csv) | Cobertura, parseo, coincidencia con la referencia, exactitud por ejecución y tokens de entrada. |
| [Detalle por consulta](evaluacion_text_to_sql/detalle.csv) | Indicadores por pregunta, modelo y escenario, con identificadores de corrida. |
| [Resultados con esquema completo](resultados_inferencia/) | Consultas y manifiestos por modelo y partición. |
| [Resultados con esquema reducido](resultados_inferencia_schema_linking/) | Consultas y manifiestos de las corridas completas con DDL reducido. |
| [Schema linking](schema_linking/resultados/) | Notebook, métricas de selección, predicciones por partición y DDL exportado con y sin comentarios de roles. |

La exactitud por ejecución se midió en las bases públicas SQLite de Spider y BIRD. Para Catastro se calcularon métricas estáticas. El informe documenta los criterios de comparación y explica cómo interpretar los denominadores.

El [notebook del baseline](resultados_inferencia.ipynb) conserva sus tablas y figuras. Los insumos de la evaluación y los scripts de inferencia están en el [proyecto de origen](https://github.com/eguar11011/datos-to-server-use).
