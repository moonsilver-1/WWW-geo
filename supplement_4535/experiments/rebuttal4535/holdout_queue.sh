source src/environment.sh
exec 8>locks/holdout.queue
flock -n 8 || exit
exec 9>locks/gpu3
flock -w 14400 9 || exit
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 3 --query-gpu=uuid --format=csv,noheader)
export VISION_CACHE=1 CHECK_CACHE=1
for k in qwen3vl8b smolvlm2_22b; do
    for i in {1..20}; do
        if [ "$(nvidia-smi -i 3 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 512 ]; then break; fi
        sleep 2
    done
    test "$(nvidia-smi -i 3 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 512 || exit 1
    echo "starting $k $(date)"
    python src/qa_holdout.py "$k" 3 || echo "failed $k"
done
echo "complete $(date)"
