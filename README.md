# Evaluación de tres modelos Text-to-SQL con el esquema completo

Evalué la exactitud de las consultas SQL de Qwen Coder, Qwen Instruct y Aya Expanse en las mismas 2.648 preguntas. En cada entrada incluí la pregunta, el dialecto SQL y el esquema completo de la base. Reservé la consulta de referencia para evaluar la respuesta. [Metodología y condiciones de reproducción](inferencia/README.md)

En Spider y BIRD medí la exactitud por ejecución. Para cada pregunta cuya consulta de referencia pudo ejecutarse, comprobé si la predicción devolvía el mismo resultado. Qwen Coder obtuvo la mayor exactitud entre los tres modelos en ambas particiones. Acertó en 781 de las 1.034 preguntas evaluables de Spider (75,5 %) y en 498 de las 1.530 de BIRD (32,5 %). [Resultados, criterios de evaluación y análisis de errores](inferencia/evaluacion_text_to_sql/analisis.md)

En Catastro ejecuté las 80 consultas de referencia sobre PostgreSQL/PostGIS. De las consultas de Qwen Coder, 57 se ejecutaron y ninguna devolvió el resultado de referencia. De las de Qwen Instruct, 28 se ejecutaron y una coincidió (1,25 %). En ese caso ambas consultas devolvieron cero filas. Aya Expanse quedó fuera por longitud de contexto en las 80 preguntas. [Resultados de Catastro](inferencia/evaluacion_text_to_sql/analisis.md#catastro) · [Predicciones originales](inferencia/resultados_inferencia/) · [Cuaderno de análisis](inferencia/notebooks/analisis/resultados_inferencia.ipynb)

## Inferencia con los esquemas suministrados

La [corrida con el archivo proporcionado `Datos_esquemas_entrenados.zip`](inferencia/resultados_inferencia_esquemas_entrenados/) contiene 7.704 consultas SQL generadas por los tres modelos sobre Spider y BIRD. El nombre del archivo identifica el insumo suministrado; no implica entrenamiento local. Sus predicciones, manifiestos y registros de preparación se publican sin evaluación de acierto.
