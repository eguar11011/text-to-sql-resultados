"""Evalúa las predicciones guardadas y exporta las métricas por pregunta y corrida."""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime
from pathlib import Path
from statistics import median

import pandas as pd
import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.baseline_inference import prediction_records, read_json, write_text

MODELS = ("qwen-coder", "qwen-instruct", "aya-expanse")
PARTITIONS = (("SPIDER", "validation"), ("BIRD", "validation"), ("CATASTRO", "test_transfer"))
MAX_ROWS = 100_000
TIMEOUT_SECONDS = 10
SQLITE_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                  sqlite3.SQLITE_RECURSIVE}
SAME_CONFIG = ("model_id", "revision", "rows_sha256", "selected", "use_evidence",
               "context_limit", "max_new_tokens", "batch_size", "do_sample", "seed")


def read_runs(logs, source, split, model):
    prefix = f"{source.lower()}_{split}_"
    baseline_manifests = sorted((ROOT / "resultados_inferencia" / model).glob(f"{prefix}*/manifest.json"))
    if len(baseline_manifests) != 1:
        raise ValueError(f"Se esperaba un manifiesto base para {model} {source}/{split}.")
    baseline = baseline_manifests[0].parent
    manifest = read_json(baseline / "manifest.json")
    log = logs / f"{model}.log"
    if not log.exists():
        return baseline, manifest, None, None
    linked = set()
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(f"{model} | {source}/{split} | ") and " | contexto " in line:
            run_name = Path(line.rsplit(" | ", 1)[-1]).name
            path = ROOT / "resultados_inferencia_schema_linking" / model / run_name
            if path.name.startswith(prefix) and (path / "manifest.json").is_file():
                linked.add(path)
    if len(linked) > 1:
        raise ValueError(f"La sesión tiene varias corridas para {model} {source}/{split}.")
    if not linked:
        return baseline, manifest, None, None
    path = linked.pop()
    linked_manifest = read_json(path / "manifest.json")
    if linked_manifest.get("schema_mode") != "linked" or any(
            manifest[key] != linked_manifest[key] for key in SAME_CONFIG):
        raise ValueError(f"Los manifiestos no permiten emparejar {baseline} y {path}.")
    return baseline, manifest, path, linked_manifest


def parse_query(sql, dialect):
    if not sql:
        return None
    try:
        # Una consulta SELECT, un CTE o una operación de conjunto, sin sentencias adicionales.
        parsed = [node for node in sqlglot.parse(sql, read=dialect) if node is not None]
    except (SqlglotError, RecursionError):
        return None
    return parsed[0] if len(parsed) == 1 and isinstance(parsed[0], exp.Query) else None


def canonical_query(query, dialect):
    if query is None:
        return None
    try:
        return query.sql(dialect=dialect, normalize=True, comments=False,
                         unsupported_level=sqlglot.ErrorLevel.RAISE)
    except (SqlglotError, RecursionError):
        return None


def authorize_read(action, name, function, *_):
    if action not in SQLITE_ACTIONS or (action == sqlite3.SQLITE_FUNCTION and function == "load_extension"):
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def execute(conn, sql):
    deadline = time.monotonic() + TIMEOUT_SECONDS
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
    try:
        with closing(conn.execute(sql)) as cursor:
            if cursor.description is None:
                return "sql_error", None
            columns = len(cursor.description)
            rows = cursor.fetchmany(MAX_ROWS + 1)
    except sqlite3.Error as exc:
        code = getattr(exc, "sqlite_errorcode", None)
        return ("timeout" if code == sqlite3.SQLITE_INTERRUPT else "sql_error"), None
    if len(rows) > MAX_ROWS:
        return "row_limit", None
    return "ok", (columns, rows)


def compare_rows(predicted, gold, source, ordered):
    pred_columns, pred_rows = predicted
    gold_columns, gold_rows = gold
    if pred_columns != gold_columns:
        return False
    if source == "BIRD":
        return set(pred_rows) == set(gold_rows)
    if ordered:
        return pred_rows == gold_rows
    return Counter(pred_rows) == Counter(gold_rows)


def evaluate_example(task):
    meta, records, cache = task
    source, dialect, db_id = (meta[key] for key in ("source", "dialect", "db_id"))
    gold = meta["sql_gold"]
    gold_query = parse_query(gold, dialect)
    gold_canonical = canonical_query(gold_query, dialect)
    ordered = gold_query is not None and gold_query.args.get("order") is not None
    path = cache / source / f"{db_id}.sqlite"
    if dialect == "sqlite" and path.is_file():
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
            # wta_1 contiene valores TEXT con bytes que no forman UTF-8 válido.
            conn.text_factory = lambda value: value.decode("utf-8", errors="surrogateescape")
            conn.execute("PRAGMA query_only=ON")
            conn.set_authorizer(authorize_read)
            gold_status, gold_rows = execute(conn, gold)
            sql_results = {}
            for record in records:
                sql = record["sql_generated"]
                if sql and gold_status == "ok" and sql not in sql_results:
                    status, rows = execute(conn, sql)
                    sql_results[sql] = (status, status == "ok" and compare_rows(rows, gold_rows, source, ordered))
    else:
        gold_status, sql_results = "database_unavailable", {}

    for record in records:
        sql = record["sql_generated"]
        query = parse_query(sql, dialect)
        canonical = canonical_query(query, dialect)
        record.update(
            sql_present=bool(sql),
            parse_ok=query is not None,
            exact_text=bool(sql) and sql.strip().removesuffix(";").rstrip() == gold.strip().removesuffix(";").rstrip(),
            exact_normalized=canonical is not None and canonical == gold_canonical,
            reference_execution=gold_status,
            prediction_execution=sql_results.get(sql, ("not_executed", None))[0],
            execution_correct=sql_results.get(sql, ("not_executed", False))[1] if gold_status == "ok" else None,
        )
    return records


def summarize(model, source, split, scope, schema, expected, records, run_id=None):
    flags = ("sql_present", "parse_ok", "exact_text", "exact_normalized", "execution_correct")
    eligible = sum(record["execution_correct"] is not None for record in records)
    return {
        "model": model, "source": source, "split": split, "scope": scope, "schema": schema,
        "expected": expected, "recorded": len(records),
        **{key: sum(record[key] is True for record in records) for key in flags},
        "excluded_context": sum(record["status"] == "excluded_context_length" for record in records),
        "execution_eligible": eligible,
        "execution_ok": sum(record["prediction_execution"] == "ok" for record in records),
        "input_tokens_median": median([r["input_tokens"] for r in records]) if records else None,
        "run_id": run_id,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--linked-logs", type=Path, required=True,
                        help="Directorio de logs de la sesión de inferencia con esquema reducido.")
    parser.add_argument("--databases", type=Path, default=Path.home() / ".cache" / "text-to-sql-evaluacion",
                        help="Carpeta con archivos SPIDER/<db_id>.sqlite y BIRD/<db_id>.sqlite.")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()

    captured_at = datetime.now().astimezone().isoformat(timespec="seconds")
    master = pd.read_parquet(ROOT / "master_dataset.parquet").set_index("example_id", verify_integrity=True)
    questions = master[["source", "split", "db_id", "schema_id", "dialect", "sql_gold"]].to_dict("index")
    runs, by_example = {}, defaultdict(list)
    for source, split in PARTITIONS:
        for model in MODELS:
            base_path, base_manifest, linked_path, linked_manifest = read_runs(args.linked_logs, source, split, model)
            for schema, path, manifest in (("complete", base_path, base_manifest), ("linked", linked_path, linked_manifest)):
                records = prediction_records(path, manifest) if path is not None else {}
                for example_id, record in records.items():
                    reference = questions[example_id]
                    if any(record[key] != reference[key] for key in ("source", "split", "db_id", "schema_id", "dialect")):
                        raise ValueError(f"Predicción incompatible con el maestro: {example_id}")
                    by_example[example_id].append({**record, "model": model, "schema": schema})
                runs[source, split, model, schema] = (len(base_manifest["selected"]), manifest["run_id"] if manifest else None)

    tasks = ((questions[example_id], records, args.databases.resolve()) for example_id, records in by_example.items())
    detail = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, records in enumerate(pool.map(evaluate_example, tasks), 1):
            detail.extend(records)
            if index % 500 == 0:
                print(f"{index}/{len(by_example)} preguntas evaluadas", flush=True)

    by_run = defaultdict(dict)
    for row in detail:
        by_run[row["source"], row["split"], row["model"], row["schema"]][row["example_id"]] = row
    summaries = []
    for source, split in PARTITIONS:
        for model in MODELS:
            base = by_run[source, split, model, "complete"]
            linked = by_run[source, split, model, "linked"]
            paired = sorted(base.keys() & linked.keys())
            for schema, records in (("complete", base), ("linked", linked)):
                expected, run_id = runs[source, split, model, schema]
                summaries.append(summarize(model, source, split, "all_recorded", schema, expected, list(records.values()), run_id))
                summaries.append(summarize(model, source, split, "paired", schema, len(paired), [records[key] for key in paired], run_id))

    fields = ("source", "split", "db_id", "example_id", "model", "schema", "run_id", "status",
              "input_tokens", "output_tokens", "generation_seconds", "sql_present", "parse_ok", "exact_text",
              "exact_normalized", "reference_execution", "prediction_execution", "execution_correct")
    scores = pd.DataFrame(detail, columns=fields).sort_values(["source", "model", "example_id", "schema"])
    write_text(args.output / "metricas.csv", pd.DataFrame(summaries).assign(captured_at=captured_at).to_csv(index=False))
    write_text(args.output / "detalle.csv", scores.to_csv(index=False))
    print(f"{len(detail)} registros en {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
