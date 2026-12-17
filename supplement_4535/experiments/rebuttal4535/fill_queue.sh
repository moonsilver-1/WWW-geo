source src/environment.sh
exec 8>locks/fill.queue
flock -n 8 || exit
exec 9>locks/gpu3
flock -w 18000 9 || exit
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 3 --query-gpu=uuid --format=csv,noheader)
for k in qwen3vl8b smolvlm2_22b; do
    for i in {1..20}; do
        if [ "$(nvidia-smi -i 3 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 512 ]; then break; fi
        sleep 2
    done
    test "$(nvidia-smi -i 3 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 512 || exit 1
    echo "starting $k $(date)"
    python src/fill_masks.py "$k" 3 || echo "failed $k"
done
flock -u 9
cat results/repaired_masks/*/*.json | wc -c
python -c "from pathlib import Path; import json; root=Path('results/repaired_masks'); files=sorted(root.glob('*/*.json')); assert len(files)==613; (root/'qa.jsonl').write_text(''.join(f.read_text()+'\n' for f in files)); wanted={json.loads(f.read_text())['page'] for f in files}; (root/'subset.jsonl').write_text(''.join(t+'\n' for t in Path('offline/pages.jsonl').read_text().splitlines() if json.loads(t)['page'] in wanted))"
python src/score_filled.py --pages results/repaired_masks/subset.jsonl --runs results/repaired_masks/qa.jsonl --out results/repaired_masks/scores
echo "complete $(date)"
