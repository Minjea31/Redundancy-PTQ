#!/usr/bin/env bash
# Single persistent queue. Identical masks share cached losses within each scope.
set -uo pipefail
cd "$(dirname "$0")/.."
exec 9>results/suite.lock
flock -n 9 || exit 3
exec >>results/suite.log 2>&1
# If started during model discovery, let the already running GPU job finish.
for pid in "$@"; do
    echo "$(date -Is) waiting for active calibration PID $pid"
    while kill -0 "$pid" 2>/dev/null; do sleep 10; done
done
models=(gpt2 opt125m smollm2 qwen2_5 tinyllava)
failed=0
job() {
    local id="$1"
    shift
    if [[ -e "results/$id.ok" ]]; then return; fi
    echo "$(date -Is) start $id"
    if ./run "$@" >> "results/$id.log" 2>&1; then
        date -Is > "results/$id.ok"
        echo "$(date -Is) done $id"
    else
        echo "$(date -Is) FAILED $id. Inspect results/$id.log"
        failed=1
    fi
    ./run scripts/report.py >>results/report.log 2>&1 || failed=1
}
sha256sum --check docs/data.sha256 || exit 1
./run -m unittest discover tests || exit 1
for m in "${models[@]}"; do job "$m-primary" src/study.py "$m" --stage main; done
for m in "${models[@]}"; do job "$m-profile" src/benchmark.py "$m"; done
job gpt2-protected src/study.py gpt2 --protected --stage main
for m in "${models[@]}"; do job "$m-grid" src/study.py "$m"; done
job downstream src/tasks.py tinyllava
for scope in mlp attention; do
    for m in "${models[@]}"; do
        job "$m-$scope" src/study.py "$m" --scope "$scope" --stage main
    done
done
./run scripts/report.py || failed=1
echo "$(date -Is) queue end, failure flag $failed"
exit "$failed"
