#!/bin/bash
# Body of one chain link (called by train_link.sbatch; kept in a file so a fix applies to jobs already queued).
# usage: train_link_body.sh CFG BUDGET_M SEED
set -eo pipefail
CFG=$1; BUD=$2; SEED=$3
case $CFG in
  nd-conv) source $HOME/stsae_base/scripts/env.sh; MODEL=EleutherAI/pythia-160m; ARM=conv; NAME=conv4; SUF=nd; KW=4
           SETARM="arm=conv model.kernel_width=4 model.n_atoms=param_matched model.k=matched model.causal=true";;
  dd-bt)   source $HOME/stsae_base/scripts/env_dd.sh; ARM=batchtopk; NAME=batchtopk; SUF=dd; KW=1
           SETARM="arm=batchtopk model.kernel_width=1 model.n_atoms=feature_matched model.k=20";;
  dd-conv) source $HOME/stsae_base/scripts/env_dd.sh; ARM=conv; NAME=conv4; SUF=dd; KW=4
           SETARM="arm=conv model.kernel_width=4 model.n_atoms=param_matched model.k=matched model.causal=true";;
  *) echo "bad CFG $CFG"; exit 2;;
esac
LABEL=$NAME-s$SEED-b${BUD}M-$SUF
RUN=bt16k-$LABEL
[ -f $B/status/$LABEL.done ] && { echo "$LABEL already complete"; exit 0; }
[ -f $B/status/HALT.$CFG ] && { echo "HALT.$CFG present: $(cat $B/status/HALT.$CFG)"; exit 1; }
if [ $SUF = dd ]; then   # meta.json appears as soon as task 0 finishes, so it does not mean the cache is complete
  [ -f $B/status/cache_dd.done ] && [ -f $B/status/parity_dd.done ] || { echo "deduped cache not complete+verified (cache_dd.done / parity_dd.done missing)"; exit 1; }
fi
[ -f $ACTS/meta.json ] || { echo "no meta.json in $ACTS"; exit 1; }
# A run directory that exists must be ours from an earlier link of this same run, never a stale one with another schedule.
if [ -f $RESULTS/$RUN/config.yaml ]; then
  python - <<PY
import sys, yaml
c = yaml.safe_load(open("$RESULTS/$RUN/config.yaml"))
want = dict(arm="$ARM", seed=$SEED); bad = [(k, c.get(k), v) for k, v in want.items() if c.get(k) != v]
if c["train"]["total_tokens"] != $BUD * 1_000_000: bad.append(("total_tokens", c["train"]["total_tokens"], $BUD * 1_000_000))
if c["model"]["kernel_width"] != $KW: bad.append(("kernel_width", c["model"]["kernel_width"], $KW))
if c["data"]["root"] != "$ACTS": bad.append(("data.root", c["data"]["root"], "$ACTS"))
if bad: sys.exit("STALE RUN DIR $RUN does not match this link: %s" % bad)
PY
fi
cd $B/repo
echo "node=$(hostname) label=$LABEL acts=$ACTS model=$MODEL rev=$MODEL_REV job=$SLURM_JOB_ID"; nvidia-smi -L | head -1 || true
# train.py falls back to CPU when CUDA is unavailable (a broken GPU on a node does this: ~700 tok/s, no error).  Refuse, and keep later jobs off this node.
if ! python -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  H=$(hostname -s); echo "CUDA UNAVAILABLE on $H (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES): refusing to train on CPU"; touch $B/status/badnode.$H
  BAD=$EXCL; for f in $B/status/badnode.*; do BAD="$BAD,${f##*badnode.}"; done
  for j in $(squeue -u $USER -h -t PD -o %F | sort -u); do scontrol update JobId=$j ExcNodeList=$BAD 2>/dev/null || true; done
  exit 1
fi
# model-only milestone snapshots: the loop keeps just the first and the last two checkpoints, so copy every 10000th step as it appears
KEEP=$RESULTS/$RUN/ckpt_keep; mkdir -p $KEEP
( set +e; while true; do for f in $RESULTS/$RUN/ckpt/step_*.pt; do [ -e "$f" ] || continue; n=$(basename $f .pt); s=${n#step_}
    [[ $s =~ ^[0-9]+$ ]] || continue; s=$((10#$s)); [ $((s % 10000)) -eq 0 ] && [ ! -e $KEEP/$n.pt ] && { cp $f $KEEP/$n.tmp && mv $KEEP/$n.tmp $KEEP/$n.pt; }; done; sleep 45; done ) &
WATCH=$!; trap "kill $WATCH 2>/dev/null" EXIT
if [ ! -f $B/status/$LABEL.trained ]; then
  python -m stsae.train --config configs/base.yaml --results $RESULTS --set $SETARM seed=$SEED \
    data.root=$ACTS data.layer=9 data.pin.model_name=$MODEL data.pin.model_revision=$MODEL_REV data.pin.dataset_revision=$DS_REV \
    wandb.enabled=false accounting.enforce_write_budget=false train.total_tokens=$((BUD*1000000)) run_id=$RUN
  touch $B/status/$LABEL.trained
fi
python -m stsae.evaluate --results $RESULTS --acts $ACTS --model $MODEL --layer 9 --runs $RUN --batch-size 16 --n-batches 64
# evaluate swallows a failed CE/downstream pass and carries on, so "done" needs the metrics to actually be there and finite
python - <<PY
import json, math, sys
m = json.load(open("$RESULTS/$RUN/metrics.json"))
bad = [k for k in ("fve", "cos_sim", "loss_recovered", "ce_clean", "ce_recon", "measured_writes_mean", "effective_l0", "trace_l0", "frac_alive") if not (isinstance(m.get(k), (int, float)) and math.isfinite(m[k]))]
if bad: sys.exit("metrics missing or non-finite, not marking done: %s" % bad)
print("METRICS", {k: round(m[k], 4) for k in ("fve", "loss_recovered", "measured_writes_mean", "trace_l0", "effective_l0", "frac_alive")})
PY
if [ $ARM = conv ] && [ $BUD = 50 ] && [ $SEED = 0 ]; then
  python -m stsae.evaluate --results $RESULTS --runs $RUN --first-checkpoint --temporal-use || { echo "first-checkpoint kernel collapse check failed" > $B/status/HALT.$CFG; exit 1; }
fi
touch $B/status/$LABEL.done
