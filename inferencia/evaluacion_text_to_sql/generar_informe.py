"""Construye el informe Word a partir de las métricas y los artefactos del proyecto."""
from __future__ import annotations

import ast
import json
import subprocess
from datetime import datetime
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LINKER = ROOT / "schema_linking" / "resultados"
LABELS = {"SPIDER": "Spider", "BIRD": "BIRD", "CATASTRO": "Catastro",
          "qwen-coder": "Qwen Coder", "qwen-instruct": "Qwen Instruct", "aya-expanse": "Aya Expanse"}


def number(value):
    if pd.isna(value):
        return "—"
    return f"{value:,.0f}".replace(",", ".")


def percent(value):
    return f"{100 * value:.1f} %".replace(".", ",")


def rate(success, total):
    return percent(success / total) if total else "—"


def table(headers, rows):
    heading = "".join(f"<th>{escape(str(value))}</th>" for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table>"


def metric(row, name):
    return rate(row[name], row["execution_eligible"] if name == "execution_correct" else row["recorded"])


def training_snapshot():
    path = ROOT / "notebooks" / "analisis" / "resultados_schema_linking.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        for statement in ast.parse("".join(cell["source"])).body:
            if isinstance(statement, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == "training" for target in statement.targets):
                return json.loads(ast.literal_eval(statement.value.args[0]))
    raise ValueError("No se encontraron las métricas de entrenamiento en el notebook.")


def training_section():
    data_manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    schema_manifest = json.loads((LINKER / "manifest.json").read_text(encoding="utf-8"))
    training = training_snapshot()
    names = {"train": "Spider + BIRD, entrenamiento", "validation": "Spider + BIRD, validación",
             "test": "BIRD, prueba interna", "test_transfer": "Catastro, transferencia"}
    data_rows = []
    for split, name in names.items():
        stats = data_manifest["files"][f"relevance_{split}.jsonl"]
        data_rows.append((name, *(number(stats[key]) for key in ("n_questions", "n_records", "n_positive"))))
    epochs = [("Relevancia" if task == "relevance" else "Roles", row["epoch"],
               f"{row['loss']:.3f}".replace(".", ","), percent(row["validation"]["macro_f1"]),
               "Sí" if row["epoch"] == model["best"]["epoch"] else "")
              for task, model in training.items() for row in model["history"]]
    relevant = training["relevance"]["best"]["validation"]["relevant"]
    roles = training["roles"]["best"]["validation"]
    role_rows = [(name, number(roles[name]["support"]), percent(roles[name]["precision"]),
                  percent(roles[name]["recall"]), percent(roles[name]["f1"])) for name in data_manifest["role_labels"]]
    selection = [(names[split], f"{number(row['annotated_questions'])}/{number(row['questions'])}",
                  f"{number(row['selected_elements'])}/{number(row['candidate_elements'])}",
                  *(percent(row[key]) for key in ("candidate_reduction", "selection_precision", "selection_recall")))
                 for split, row in schema_manifest["splits"].items()]
    return f"""
    <h1>1. Procesamiento y entrenamiento del esquema</h1>
    <p>El dataset maestro reunió preguntas, consultas de referencia, identificadores de base y dialectos.
    El catálogo compacto representó cada tabla, sus columnas y sus claves foráneas. Para construir la supervisión
    se usaron las anotaciones aceptadas en el manifiesto (<code>automatic</code> y <code>validated</code>).
    La tarea de relevancia presentó a mBERT una pregunta y un candidato del catálogo con el contexto de su tabla.
    Cada candidato se etiquetó como relevante o no relevante. La tarea de roles asignó hasta siete etiquetas
    de cláusulas SQL a los elementos relevantes.</p>
    {table(('Partición', 'Preguntas anotadas', 'Candidatos', 'Positivos'), data_rows)}
    <p>Se ajustaron dos instancias independientes de <code>google-bert/bert-base-multilingual-cased</code>
    en NVIDIA GB10 con BF16, secuencias de hasta 96 tokens, lotes de 96, tasa de aprendizaje de 3 × 10⁻⁵ y
    semilla 42. El entrenamiento de relevancia reconstruyó 1.002.292 candidatos desde el catálogo y las
    anotaciones de roles porque los JSONL de relevancia estaban truncados. Usó los 81.949 positivos y hasta
    dos negativos muestreados por positivo. El entrenamiento de roles usó esos 81.949 positivos,
    siete salidas sigmoid independientes y ponderación para dar más peso a los roles raros. Se ajustaron los pesos
    con el entrenamiento de Spider y BIRD y se eligieron los checkpoints y umbrales en validación.</p>
    {table(('Clasificador', 'Época', 'Pérdida', 'F1 validación', 'Elegida'), epochs)}
    <p>El checkpoint de relevancia de la época 2 usó un umbral de 0,90 y obtuvo una precisión del
    {percent(relevant['precision'])}, una recuperación del {percent(relevant['recall'])} y un F1 del
    {percent(relevant['f1'])} en validación. El checkpoint de roles de la época 2 obtuvo un F1 macro del
    {percent(roles['macro_f1'])} sobre elementos relevantes según la anotación. En uso, la predicción de roles se
    aplica a los candidatos retenidos por el selector. HAVING se midió con 20 positivos en validación.</p>
    {table(('Rol', 'Positivos', 'Precisión', 'Recuperación', 'F1'), role_rows)}
    <h1>2. Construcción de los esquemas reducidos</h1>
    <p>El selector combina las puntuaciones de tablas y columnas. Conserva hasta 8 tablas y 24 columnas por
    puntuación y añade claves primarias y foráneas entre las tablas retenidas. Si la selección queda vacía,
    aplica reglas de respaldo para conservar una tabla y las columnas mínimas. El DDL se exportó por
    <code>example_id</code>. La variante con comentarios de roles se exportó por separado. La corrida de SQL
    evaluada usó <code>esquemas_vinculados.json</code>, la variante de relevancia.</p>
    {table(('Partición', 'Anotadas/total', 'Retenidos/candidatos', 'Reducción', 'Precisión', 'Recuperación'), selection)}
    <p>La precisión y la recuperación comparan los elementos retenidos con las anotaciones. En BIRD prueba,
    cuatro preguntas carecen de anotación evaluable. En Catastro, el selector descartó el 99,2 % de los candidatos
    y conservó el 41,9 % de los elementos anotados. Esto cuantifica cuánta información anotada puede perderse
    al reducir el esquema. BIRD prueba se usó para evaluar el selector. La inferencia SQL comparada usa BIRD validación.</p>
    """


def evaluation_section(metrics, details):
    recorded = metrics[metrics.scope == "all_recorded"]
    base = recorded[recorded.schema == "complete"]
    linked = recorded[recorded.schema == "linked"]
    pairs = metrics[metrics.scope == "paired"]
    base_table = [(LABELS[row.source], LABELS[row.model], number(row.recorded),
                   metric(row, "sql_present"), metric(row, "parse_ok"), metric(row, "exact_normalized"),
                   metric(row, "execution_correct")) for _, row in base.iterrows()]
    comparison, costs = [], []
    for key, group in pairs.groupby(["source", "model"], sort=False):
        source, model = map(LABELS.__getitem__, key)
        a, b = (group[group.schema == schema].iloc[0] for schema in ("complete", "linked"))
        if not b.recorded:
            continue
        cells = [source, model, number(b.recorded)]
        comparison.append((*cells, *(f"{metric(a, name)} → {metric(b, name)}" if metric(a, name) != "—" else "—"
                                     for name in ("parse_ok", "exact_normalized", "execution_correct"))))
        rel = 1 - b.input_tokens_median / a.input_tokens_median
        costs.append((*cells, number(a.input_tokens_median), number(b.input_tokens_median), percent(rel)))
    baseline_count, linked_count, planned = (int(value) for value in (base.recorded.sum(), linked.recorded.sum(), linked.expected.sum()))
    pending = planned - linked_count
    gold_failures = details[~details.reference_execution.isin(["ok", "database_unavailable"])]
    gold_failures = gold_failures.groupby("source").example_id.nunique()
    failures = ", ".join(f"{n} en {LABELS[source]}" for source, n in gold_failures.items())
    notes = (f"Se excluyeron referencias por error o por superar los límites ({failures})."
             if failures else "Todas las referencias evaluadas de Spider y BIRD se ejecutaron dentro de los límites.")
    status = (f"Al corte se registraron {number(linked_count)} de {number(planned)} resultados con esquema reducido. "
              f"Quedaron {number(pending)} registros pendientes en el conjunto de modelos y particiones."
              if pending else f"La corrida reducida registró los {number(planned)} resultados previstos.")
    unpaired = [LABELS[source] for source, group in linked.groupby("source", sort=False) if not group.recorded.any()]
    if unpaired:
        status += f" La comparación aún no incluía pares de {', '.join(unpaired)}."
    return f"""
    <h1>3. Inferencia y protocolo de evaluación</h1>
    <p>Cada modelo recibió la pregunta, el dialecto y el esquema completo o el DDL reducido del mismo
    <code>example_id</code>. El SQL de referencia salió del parquet y se usó únicamente para evaluar. Las corridas
    incluyen Spider validación (1.034 preguntas), BIRD validación (1.534) y Catastro transferencia (80).
    Se conservaron los modelos y sus revisiones, la selección de preguntas y sus configuraciones, con generación
    voraz, BF16, SDPA, lote de uno y 512 tokens de salida. BIRD se ejecutó sin evidencia. El baseline se ejecutó
    en secuencia y la corrida reducida arrancó con tres procesos en paralelo sobre la misma GPU.</p>
    <ul>
    <li><strong>Cobertura y SQL presente.</strong> Cobertura es el número de registros sobre los previstos.
    SQL presente, parseo y coincidencias usan los registros disponibles como denominador. Una exclusión por
    contexto cuenta como registro sin SQL. Las preguntas que todavía no tienen un registro quedan pendientes.</li>
    <li><strong>Parseo y coincidencia.</strong> El parseo exige una única consulta reconocida por SQLGlot con el
    dialecto esperado. La coincidencia normalizada compara el SQL que renderiza el parser tras normalizar
    identificadores cuando aplica y quitar comentarios. El CSV incluye también coincidencia textual, que solo
    elimina espacios exteriores y el punto y coma final. Alias, reordenamientos y otras formas equivalentes
    pueden dar cadenas distintas.</li>
    <li><strong>Exactitud por ejecución (EX).</strong> Se ejecutan la consulta generada y la referencia en la misma
    base SQLite de solo lectura. Para Spider, se exige el mismo número y orden de columnas y el mismo multiconjunto
    de filas. Si la referencia exterior incluye ORDER BY, también se exige el orden de filas. Para BIRD se comparan
    conjuntos de filas y se conserva el orden de columnas. El protocolo local de Spider usa una sola instancia
    por base. La métrica oficial de Spider usa una batería de instancias.
    <a href="https://github.com/taoyds/test-suite-sql-eval">Evaluación oficial de Spider</a> ·
    <a href="https://github.com/AlibabaResearch/DAMO-ConvAI/blob/main/bird/README.md">Evaluación de BIRD</a>.</li>
    <li><strong>Denominador de EX.</strong> Solo se incluyen registros con referencia ejecutable. Si la salida
    falta, falla o excede 10 segundos o 100.000 filas, cuenta como incorrecta en un caso elegible. {notes}
    En Catastro se reportan métricas estáticas. La instancia PostgreSQL/PostGIS con los datos no estaba disponible.</li>
    </ul>
    <h1>4. Resultados con esquema completo</h1>
    <p>El baseline registró {number(baseline_count)} resultados. Aya Expanse agotó su ventana de 8.192 tokens
    en las 80 preguntas de Catastro con el esquema completo. Las tres tasas estáticas de esa fila contabilizan la
    ausencia de SQL. El símbolo «—» indica que la métrica carece de observaciones elegibles.</p>
    {table(('Datos', 'Modelo', 'Registros', 'SQL presente', 'Parseo', 'Coinc. norm.', 'EX'), base_table)}
    <h1>5. Comparación con esquema reducido</h1>
    <p>{status} Cada fila usa los mismos identificadores en ambos escenarios. Las flechas indican el cambio
    de esquema completo a reducido. {('Las muestras parciales siguen el orden de procesamiento del archivo. '
    'Las tasas describen esas preguntas y no se pueden extrapolar a toda la partición.' if pending else '')}</p>
    {table(('Datos', 'Modelo', 'Pares', 'Parseo', 'Coinc. norm.', 'EX'), comparison)}
    <h2>Tokens de entrada en las preguntas emparejadas</h2>
    <p>La reducción se calcula como uno menos el cociente de medianas. Las medianas incluyen los tokens del
    prompt entero y usan el mismo tokenizer dentro de cada comparación. La latencia está en el CSV de detalle.
    La concurrencia de los tres modelos afecta la comparación directa de latencia con el baseline en secuencia.</p>
    {table(('Datos', 'Modelo', 'Pares', 'Completo', 'Reducido', 'Reducción'), costs)}
    """


def main():
    metrics_path = HERE / "metricas.csv"
    metrics = pd.read_csv(metrics_path)
    detail = pd.read_csv(HERE / "detalle.csv", low_memory=False)
    observed = metrics[(metrics.scope == "all_recorded") & (metrics.schema == "linked")]
    pending = observed.recorded.sum() < observed.expected.sum()
    captured = metrics["captured_at"].iloc[0] if "captured_at" in metrics else datetime.fromtimestamp(
        metrics_path.stat().st_mtime).astimezone().isoformat(timespec="seconds")
    captured = datetime.fromisoformat(captured).strftime("%d/%m/%Y a las %H:%M (UTC%z)")
    title = "Evaluación Text-to-SQL con esquemas completos y reducidos"
    html = f"""<!DOCTYPE html><html lang="es"><body>
    <p><strong>{'Resultados parciales' if pending else 'Resultados completos de inferencia'}.</strong> Corte del {captured}.</p>
    <p>El proyecto entrenó un selector de esquemas basado en mBERT y probó cuánto cambia la calidad del SQL
    cuando el generador recibe solo las tablas y columnas seleccionadas. El resultado principal es la exactitud
    de las consultas sobre los datos disponibles, acompañada de la cobertura de inferencia y del tamaño de entrada.</p>
    {training_section()}
    {evaluation_section(metrics, detail)}
    <h1>6. Fuentes y reproducción</h1>
    <p>Las fuentes locales fueron <code>master_dataset.parquet</code>, el manifiesto de procesado <code>manifest.json</code>,
    <code>schema_linking/resultados/manifest.json</code>, <code>resultados_schema_linking.ipynb</code> y los
    manifiestos y predicciones de ambas corridas. Las métricas y configuraciones de entrenamiento provienen de la
    copia de los JSON originales incluida en el notebook. La coincidencia de base, pregunta y SQL de referencia
    con los archivos públicos se verificó en los 2.568 registros de validación de Spider y BIRD
    (paquete BIRD Dev del 27/06/2024).
    <a href="https://yale-lily.github.io/spider/">Spider 1.0</a> · <a href="https://bird-bench.github.io/">BIRD Dev</a>.</p>
    <p><code>evaluar.py</code> produce <code>metricas.csv</code> y <code>detalle.csv</code> desde el maestro y los
    resultados registrados. En el CSV de métricas, <code>all_recorded</code> describe toda la salida disponible de
    un escenario y <code>paired</code> se restringe a los pares del mismo modelo y partición.
    <code>generar_informe.py</code> convierte esos CSV a Word con Pandoc. El evaluador lee por defecto las bases
    públicas desde <code>~/.cache/text-to-sql-evaluacion</code>. El parámetro <code>--databases</code> admite
    otra carpeta con <code>SPIDER/&lt;db_id&gt;.sqlite</code> y <code>BIRD/&lt;db_id&gt;.sqlite</code>.</p>
    <pre>python evaluacion_text_to_sql/evaluar.py --linked-logs \\
  registros/esquema_reducido
python evaluacion_text_to_sql/generar_informe.py</pre>
    </body></html>"""
    with TemporaryDirectory(dir=HERE) as tmp:
        report = Path(tmp) / "informe.docx"
        subprocess.run(["pandoc", "--from=html", "--to=docx", "--standalone", "--metadata", "lang=es",
                        "--metadata", f"title={title}", "--output", str(report)], input=html, text=True, check=True)
        report.replace(HERE / "informe.docx")


if __name__ == "__main__":
    main()
