#!/usr/bin/env bash
# Table 23 (Appendix J): AQR (Adaptive Quantile Recalibration, Mehrbod et al., WACV 2026)
# vs QuAR on the quantized W6A6 ViT-B, ImageNet-C 15 corruptions, severity 5, 5k subset.
#
# AQR runs in its paper-default ViT configuration:
#   after-LayerNorm placement (--aqr_hook ln_output), blocks 6-11 (--aqr_scope block6_to_11_all),
#   101 percentiles, standard tails (raw min/max on source and target, --aqr_target_tail raw).
# Cells: batch 1/64/128/512 x seeds 0/1/2. Source percentiles are built once with seed 0;
# --seed changes only the evaluation order.
#
# Source percentiles: stats/aqr_stats_w6a6_ln_block6_to_11_all_standard_seed0.pt (shipped).
# To rebuild them (first 10,000 clean ImageNet validation images, unshuffled):
#   python tools/stats/build_aqr_stats.py --data $DATA \
#     --quant --quant_w_bit 6 --quant_a_bit 6 --ptq_checkpoint checkpoints/ptq4vit_w6a6_vitb.pt \
#     --aqr_scope block6_to_11_all --aqr_hook ln_output --n_pct 101 --reservoir 50000 \
#     --tail_calib standard --batch_size 100 --max_batches 100 --seed 0 \
#     --output stats/aqr_stats_w6a6_ln_block6_to_11_all_standard_seed0.pt
# The builder's defaults differ (avg_sample tails, 200 batches, blocks 8-11): pass every flag.
#
# Expected 15-corruption mean top-1 (our logs; AQR):
#   batch 1   : 18.73 / 18.73 / 18.73   (seeds 0/1/2)
#   batch 64  : 51.40 / 51.33 / 51.37
#   batch 128 : 51.66 / 51.56 / 51.67
#   batch 512 : 51.77 / 51.72 / 51.75
# Table 23 reports the 3-seed mean +/- std. A fresh rerun of this script from the public
# tree matched every cell to 0.01 except batch 512 seed 0 (51.79), from GPU nondeterminism
# at large batch; the 3-seed means are unchanged.
#
# Usage: DATA=... DATA_C=... bash scripts/run_aqr_table23.sh
#   BATCHES="64" SEEDS="0" GPUS="0" to run a subset.
set -uo pipefail
PY="${PY:-python3}"; QUAR="${QUAR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DATA="${DATA:?set DATA to the ImageNet root}"; DATA_C="${DATA_C:?set DATA_C to the ImageNet-C root}"
IDS=$QUAR/robustbench/data/imagenet_test_image_ids.txt; CMAP=$QUAR/robustbench/data/imagenet_class_to_id_map.json
PTQ=${PTQ:-$QUAR/checkpoints/ptq4vit_w6a6_vitb.pt}
AQR_STATS=${AQR_STATS:-$QUAR/stats/aqr_stats_w6a6_ln_block6_to_11_all_standard_seed0.pt}
BATCHES=${BATCHES:-"1 64 128 512"}; SEEDS=${SEEDS:-"0 1 2"}; read -r -a GPU <<< "${GPUS:-0 1 2 3}"
[ -f "$PTQ" ] || { echo "missing $PTQ (bash tools/fetch_artifacts.sh --only w6a6_vitb)"; exit 1; }
[ -f "$AQR_STATS" ] || { echo "missing $AQR_STATS (see the build command at the top of this script)"; exit 1; }
OUT=$QUAR/runs/aqr_table23/eval_$(date +%Y%m%d_%H%M%S); mkdir -p "$OUT"
log(){ echo "[$(date '+%H:%M:%S')] $*"; }
aqr="--algorithm no_adapt --aqr_enable --aqr_stats_file $AQR_STATS \
  --aqr_scope block6_to_11_all --aqr_hook ln_output --aqr_alpha 1.0 --aqr_eps 1e-6 --aqr_target_tail raw"
run(){ local gpu=$1 bs=$2 seed=$3 tag="aqr_bs$2_s$3"; mkdir -p "$OUT/$tag"; log "[$tag g$gpu] start"
  CUDA_VISIBLE_DEVICES=$gpu $PY -u $QUAR/main.py --data $DATA --data_corruption $DATA_C --level 5 \
    --corruption all --imagenet_5k_eval --imagenet_5k_indices_file $IDS --imagenet_class_map_file $CMAP \
    --batch_size $bs --workers 8 --seed $seed \
    --quant --quant_w_bit 6 --quant_a_bit 6 --ptq_checkpoint $PTQ $aqr \
    --output "$OUT/$tag" --tag "_$tag" >"$OUT/$tag.log" 2>&1 && log "[$tag] done" || log "[$tag] FAIL exit=$?"; }
cd "$QUAR"; log "OUT=$OUT | stats=$AQR_STATS"
i=0; for bs in $BATCHES; do for seed in $SEEDS; do
  run "${GPU[$((i % ${#GPU[@]}))]}" $bs $seed & i=$((i+1))
  [ $((i % ${#GPU[@]})) -eq 0 ] && wait
done; done; wait
log "=== AQR W6A6, 15-corruption mean top-1 ==="
for f in "$OUT"/aqr_bs*_s*.log; do
  m=$(grep -oE "Top-1 Accuracy: [0-9.]+" "$f" | grep -oE "[0-9.]+$" | awk '{s+=$1;n++} END{if(n>0)printf "%.2f (n=%d)",s/n,n; else print "NA"}')
  log "$(basename "$f" .log) = $m"
done
