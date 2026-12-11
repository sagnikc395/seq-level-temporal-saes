#!/bin/bash
B=$HOME/stsae_base
echo "=== $(date)"
echo "cache shards: $(ls $B/acts525M/shard_*.safetensors 2>/dev/null | wc -l)/501   status files: $(ls $B/status 2>/dev/null | tr '\n' ' ')"
squeue -u $USER -h -o "%T" | sort | uniq -c | tr '\n' ' '; echo
echo "done runs: $(ls $B/status/*.done 2>/dev/null | grep -v -E "gates|smoke|cache" | wc -l)/18   jobs: $(squeue -u $USER -h -t RUNNING | wc -l) running, $(squeue -u $USER -h -t PENDING | wc -l) pending"; echo "recent errors (last 90 min):"; find $B/logs -name "train-*.out" -mmin -90 | xargs grep -l -E "Traceback|OutOfMemory" 2>/dev/null | head -8
for f in $(ls -t $B/logs/train-*.out 2>/dev/null | head -30); do echo "-- $(basename $f): $(grep -o '"step": [0-9]*, "tokens": [0-9]*' $f | tail -1) $(grep -o '"fve": [-0-9.e]*' $f | tail -1) $(grep -o '"tok_per_s": [0-9.]*' $f | tail -1)"; done

echo "stale logs (running job, no log line for >10 min):"
for j in $(squeue -u $USER -h -t RUNNING -o %i); do f=$(ls $B/logs/train-*-$j.out 2>/dev/null | head -1); [ -n "$f" ] && [ -z "$(find $f -mmin -10)" ] && echo "  job $j $(basename $f)"; done
