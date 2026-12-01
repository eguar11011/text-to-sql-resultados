#!/usr/bin/env bash
set -euo pipefail

model_python=/home/eguards/miniconda3/envs/text2sql/bin/python
log_dir=$(dirname -- "${BASH_SOURCE[0]}")
schema_source=${1:-schema_linking/resultados/esquemas_vinculados.json}
output_dir="$PWD/resultados_inferencia_schema_linking"
snapshot="$log_dir/esquemas_vinculados.json"
models=(qwen-coder qwen-instruct aya-expanse)
args=(--master master_dataset.parquet --schemas schemas.json --dataset ALL
      --schema-linking-json "$snapshot" --output "$output_dir")
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false

exec >> "$log_dir/lanzamiento.log" 2>&1
printf '%s | Esperando %s\n' "$(date -Is)" "$schema_source"
deadline=$((SECONDS + 86400))
seen_version=""
while true; do
    if (( SECONDS >= deadline )); then
        printf '%s | Plazo agotado. Falta un JSON válido de esquemas reducidos.\n' "$(date -Is)"
        exit 1
    fi
    if schema_version=$(stat -Lc '%d:%i:%s:%y' -- "$schema_source" 2>/dev/null) &&
       [[ "$schema_version" != "$seen_version" ]]; then
        seen_version=$schema_version
        if cp --reflink=auto -- "$schema_source" "$snapshot" &&
           "$model_python" -u inferir.py "${args[@]}" --model qwen-coder --plan; then
            break
        fi
        printf '%s | El JSON aún no es válido para las tres particiones.\n' "$(date -Is)"
    fi
    sleep 10
done

"$model_python" -u inferir.py --check-gpu
pids=()
for alias in "${models[@]}"; do
    "$model_python" -u inferir.py "${args[@]}" --model "$alias" > "$log_dir/$alias.log" 2>&1 &
    pids+=("$!")
    printf '%s\n' "$!" > "$log_dir/$alias.pid"
    printf '%s | %s iniciado con PID %s\n' "$(date -Is)" "$alias" "$!"
done

failed=0
for index in "${!pids[@]}"; do
    if wait "${pids[index]}"; then
        code=0
    else
        code=$?
        failed=1
    fi
    printf '%s | %s terminó con código %s\n' "$(date -Is)" "${models[index]}" "$code"
done
exit "$failed"
