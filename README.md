# Inferencia y evaluación Text-to-SQL

La carpeta [inferencia](inferencia/) reúne el código, los insumos, los registros y los resultados de las corridas con esquema completo y reducido. El [notebook de metodología](inferencia/metodologia_inferencia.ipynb) documenta la máquina, los modelos, los scripts y los comandos utilizados.

| Contenido | Ubicación |
| --- | --- |
| Notebooks para preparar y ejecutar la inferencia | [notebooks/ejecucion](inferencia/notebooks/ejecucion/) |
| Análisis de predicciones, comparación de escenarios y análisis de mBERT | [notebooks/analisis](inferencia/notebooks/analisis/) |
| Predicciones y manifiestos con esquema completo | [resultados_inferencia](inferencia/resultados_inferencia/) |
| Predicciones y manifiestos con esquema reducido | [resultados_inferencia_schema_linking](inferencia/resultados_inferencia_schema_linking/) |
| Esquemas exportados y predicciones del selector mBERT | [schema_linking/resultados](inferencia/schema_linking/resultados/) |
| Informe en Word, métricas, detalle por consulta y scripts de evaluación | [evaluacion_text_to_sql](inferencia/evaluacion_text_to_sql/) |
| Lanzador y registros de las corridas | [registros](inferencia/registros/) |
| Código de inferencia tal como se usó en cada escenario | [Esquema completo](inferencia/versiones/esquema_completo/inferir.py) · [Esquema reducido](inferencia/inferir.py) |

Qwen2.5-Coder-7B-Instruct, Qwen2.5-7B-Instruct y Aya Expanse 8B procesaron Spider y BIRD en validación y Catastro en transferencia. Cada escenario guarda 7.944 registros. Con esquema completo, 80 registros de Aya Expanse en Catastro corresponden a exclusiones por longitud de contexto.

## Abrir los notebooks y revisar los resultados

Los notebooks de metodología y análisis tienen sus salidas guardadas. Para volver a ejecutarlos en Jupyter, instala las dependencias desde la carpeta `inferencia/`.

~~~bash
python -m pip install -r requirements.txt matplotlib jupyterlab
~~~

Para generar SQL, usa un entorno con PyTorch y CUDA compatibles con la GPU, y acceso a las revisiones de Hugging Face indicadas en [modelos.json](inferencia/modelos.json). Los comandos del notebook de metodología guardan las nuevas corridas en `pruebas_inferencia/`.

La evaluación por ejecución requiere los archivos SQLite de Spider y BIRD, organizados como `SPIDER/<db_id>.sqlite` y `BIRD/<db_id>.sqlite`. La evaluación estática de Catastro ya está guardada en los CSV. La generación del informe en Word usa Pandoc. [Informe final](inferencia/evaluacion_text_to_sql/informe.docx)
