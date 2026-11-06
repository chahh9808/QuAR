#!/usr/bin/env bash
# NOT the Table 23 setup. Table 23 is scripts/run_aqr_table23.sh (AQR's paper-default
# after-LayerNorm placement, blocks 6-11, standard tails, batch 1/64/128/512 x 3 seeds).
#
# This is a placement variant that applies AQR at QuAR's own sites (pre-quantizer inputs
# of blocks 8-11, linear_prehook). AQR does poorly there, below No Adapt: with source
# percentiles built using --tail_calib standard, 38.13 at batch 64 and 40.82 at batch 128
# (No Adapt 47.69), seed 0. Appendix J covers it in one line: varying AQR's placement and
# scope never lifts it above QuAR.
#
# Build the matching percentiles with --tail_calib standard. The builder's default
# (avg_sample) on the source with raw target tails is asymmetric and collapses this
# variant to about 8% top-1.
#
# W6A6 PTQ4ViT, ImageNet-C 15-corruption level-5 5k seed0, same harness and checkpoint as
# QuAR. Cells: aqr_bs64 / aqr_bs128 (this variant), na_bs64 / na_bs128 (No Adapt).
set -uo pipefail
PY="${PY:-python3}"; QUAR="${QUAR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DATA="${DATA:?set DATA to the ImageNet root}"; DATA_C="${DATA_C:?set DATA_C to the ImageNet-C root}"
IDS=$QUAR/robustbench/data/imagenet_test_image_ids.txt; CMAP=$QUAR/robustbench/data/imagenet_class_to_id_map.json
PTQ=$QUAR/checkpoints/ptq4vit_w6a6_vitb.pt
AQR_STATS=${AQR_STATS:-$QUAR/stats/aqr_stats_w6a6_block8_9_10_11_all_standard_seed0.pt}
W6A6="--quant --quant_w_bit 6 --quant_a_bit 6 --ptq_checkpoint $PTQ"
OUT=$QUAR/runs/aqr_baseline/eval_$(date +%Y%m%d_%H%M%S); mkdir -p "$OUT"; echo "$OUT">"$QUAR/runs/aqr_baseline/last_eval_dir.txt"
log(){ echo "[$(date '+%H:%M:%S')] $*"; }
# AQR flags: parity placement (same pre-quantizer sites as QuAR), pure AQR (alpha=1).
aqr(){ echo "--algorithm no_adapt --aqr_enable --aqr_stats_file $AQR_STATS \
  --aqr_scope block8_9_10_11_all --aqr_hook linear_prehook --aqr_alpha 1.0 --aqr_eps 1e-6"; }
na(){ echo "--algorithm no_adapt"; }
basef(){ echo "--data $DATA --data_corruption $DATA_C --level 5 --imagenet_5k_eval --batch_size $1 --workers 8 \
  --corruption all --seed 0 --imagenet_5k_indices_file $IDS --imagenet_class_map_file $CMAP"; }
run(){ local gpu=$1 tag=$2 bs=$3; shift 3; mkdir -p "$OUT/$tag"; log "[$tag g$gpu] start"
  CUDA_VISIBLE_DEVICES=$gpu $PY -u $QUAR/main.py $(basef $bs) $W6A6 "$@" --output "$OUT/$tag" --tag "_$tag" \
    >"$OUT/$tag.log" 2>&1 && log "[$tag] done" || log "[$tag] FAIL exit=$?"; }
cd "$QUAR"
log "OUT=$OUT | AQR stats=$AQR_STATS"
run 0 aqr_bs64  64  $(aqr) &
run 1 aqr_bs128 128 $(aqr) &
run 2 na_bs64   64  $(na)  &
run 3 na_bs128  128 $(na)  &
wait
log "=== AQR/NA W6A6 (15-corruption mean top-1) ==="
for tag in aqr_bs64 aqr_bs128 na_bs64 na_bs128; do
  m=$(grep -oE "Top-1 Accuracy: [0-9.]+" "$OUT/$tag.log" | grep -oE "[0-9.]+$" | awk '{s+=$1;n++} END{if(n>0)printf "%.4f (n=%d)",s/n,n; else print "NA"}')
  log "$tag = $m"
done
log "ALL DONE: $OUT   (expected: aqr 38.13 / 40.82, na 47.69 / 47.69)"
