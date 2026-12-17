set -eu
source src/environment.sh
exec 8>locks/pair_grid
flock -n 8 || exit
for j in {1..1440}; do
 for id in 0 1 3; do
  exec 9>locks/gpu$id
  flock -n 9 || continue
  if [ "$(nvidia-smi -i "$id" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 512 ] && [ -z "$(nvidia-smi -i "$id" --query-compute-apps=pid --format=csv,noheader)" ]; then
   export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$id" --query-gpu=uuid --format=csv,noheader)
   echo "GPU $id $(date)"
   exec python -u src/pair_grid.py smolvlm2_22b "$id"
  fi
  flock -u 9
 done
 sleep 10
done
