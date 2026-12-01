#!/usr/bin/env bash
# Leave-one-activity-out: for each DIPSER activity E, train on the other activities and score on E
# (5 folds by student, so the test students are new too).
#   scripts/loao.sh TARGET SUFFIX MODELS [extra dipser_train.py args...]
#   scripts/loao.sh boredom "" lr_now,lr_win,hgb_win,gru,lstm
#   scripts/loao.sh enjoyment _emb32 lr_now,lr_win,gru,lstm --emb 32
#   ACTS="2 3 4 5" scripts/loao.sh boredom _no8 lr_now,lstm      # leave an activity out of everything
#   DATA=data/dipser/dataset_all_hse scripts/loao.sh boredom _hse_emb32 lr_now,lr_win,gru,lstm --emb 32
# Results: results/train/scores_loao_<TARGET>_e<E><SUFFIX>.csv
set -u
T=$1; SUF=$2; MODELS=$3; shift 3
PY=${PY:-python}
ACTS=${ACTS:-2 3 4 5 8}
DATA=${DATA:-data/dipser/dataset_all}
for E in $ACTS; do
  TRAIN=$(echo $ACTS | tr ' ' '\n' | grep -vx "$E" | paste -sd, -)
  echo "=== $T e$E$SUF  train $TRAIN  $(date)"
  "$PY" -u src/dipser_train.py --data "$DATA" \
    --experiment "$TRAIN" --test-experiment "$E" --target "$T" \
    --models "$MODELS" --tag "loao_${T}_e${E}${SUF}" "$@"
done
echo "=== finished $(date)"
