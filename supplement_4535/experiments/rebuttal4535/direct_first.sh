source src/environment.sh
exec 8>locks/direct_first
flock -n 8 || exit
exec 9>locks/gpu3
touch locks/switch3
flock -w 240 9 || exit
for i in {1..30}; do
    if [ "$(nvidia-smi -i 3 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 512 ]; then break; fi
    sleep 2
done
test "$(nvidia-smi -i 3 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 512 || exit 1
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 3 --query-gpu=uuid --format=csv,noheader)
export VISION_CACHE=1 CHECK_CACHE=1
echo "running $(date)"
python src/direct_qa.py smolvlm2_22b 3 holdout fresh100
echo "first pass complete $(date)"
