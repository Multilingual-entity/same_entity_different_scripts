#!/usr/bin/env bash
# Install the TACL extension code into the Paper B pipeline on the server.
#
#   bash ~/paperB_tacl_code/server/install.sh
#
# Copies new files only (cp -n never overwrites an existing file), checks that the shared
# pipeline files are the versions the new stages were tested against, and runs the CPU
# tests. Edit PIPE if the pipeline lives elsewhere.
set -euo pipefail

PIPE=${PIPE:-$HOME/paperB_pipeline}
SRC=$(cd "$(dirname "$0")/.." && pwd)

echo "== pipeline: $PIPE    source: $SRC"
test -f "$PIPE/pipeline_common.py" || { echo "no pipeline_common.py in $PIPE"; exit 1; }
mkdir -p "$PIPE/analysis"

echo "== shared files: first 16 hex of sha256 (tested against the zip copy)"
declare -A WANT=(
  [pipeline_common.py]=0a0d0ac75dde6ee3
  [02_extract_states.py]=ada061665b5f3666
  [04_run_causal_patching.py]=deb3e09f3e95f104
  [05_run_component_patching.py]=ec3e71bfa0a7123d
  [06_run_head_patching.py]=70b9e38aa33eb8a4
  [07_run_recovery.py]=228f32a21a0b490b
)
mismatch=0
for f in "${!WANT[@]}"; do
  got=$(sha256sum "$PIPE/$f" | cut -c1-16)
  if [ "$got" = "${WANT[$f]}" ]; then echo "   ok        $f"
  else echo "   DIFFERENT $f  (server $got, tested ${WANT[$f]})"; mismatch=1; fi
done
if [ $mismatch = 1 ]; then
  echo "   -> the server copy differs from the zip. The new stages may still work, but"
  echo "      look at 'diff' against the zip copy before trusting their numbers."
fi

echo "== copying (never overwrites)"
for f in "$SRC"/pipeline/*.py; do
  b=$(basename "$f")
  if [ -e "$PIPE/$b" ]; then echo "   exists, NOT copied: $b"; else cp "$f" "$PIPE/$b"; echo "   copied  $b"; fi
done
for f in "$SRC"/analysis/*.py; do
  b=$(basename "$f")
  if [ -e "$PIPE/analysis/$b" ]; then echo "   exists, NOT copied: analysis/$b"
  else cp "$f" "$PIPE/analysis/$b"; echo "   copied  analysis/$b"; fi
done

echo "== CPU tests (tiny random models; GPU hidden)"
export PIPELINE="$PIPE" ANALYSIS="$PIPE/analysis" CUDA_VISIBLE_DEVICES=""
python -c "import transformers; print('   transformers', transformers.__version__, '(tests used 4.48.3)')"
for t in test_logit_attribution test_e2e test_new_stages; do
  echo -n "   $t: "; python "$SRC/tests/$t.py" 2>&1 | grep -E "all passed|Error" | tail -1
done
echo -n "   test_new_stages (gemma): "
TINY_MODEL=gemma python "$SRC/tests/test_new_stages.py" 2>&1 | grep -E "all passed|Error" | tail -1

echo "== template review flags"
python - "$PIPE/question_templates.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
print("   " + ", ".join(f"{k}={d['languages'][k].get('reviewed')}" for k in ("mr", "hi", "en", "ml")
                       if k in d["languages"]))
PY
echo "   (set hi and ml with: python $SRC/server/set_reviewed.py $PIPE/question_templates.json hi ml --yes)"
echo "== disk"
df -h "$PIPE" | tail -1
