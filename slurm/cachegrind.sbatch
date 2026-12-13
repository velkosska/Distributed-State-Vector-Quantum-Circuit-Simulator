#!/bin/bash -l
#SBATCH --job-name=qsim-cachegrind
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=/home/hpcb37/qsim_profile/slurm-%x-%j.out
set -e
cd ~/qsim && source env/modules.sh && module load Valgrind/3.21.0-gompi-2023a
cmake -S . -B build-vg -DQSIM_NATIVE=OFF >/dev/null && cmake --build build-vg -j 4 --target qsim >/dev/null
OUT=~/qsim_profile/cachegrind_$SLURM_JOB_ID; mkdir -p $OUT; git rev-parse HEAD > $OUT/git_commit.txt
for c in qft_24_seed_1 random_24_seed_1_depth_10; do
  valgrind --tool=cachegrind --cache-sim=yes --LL=33554432,16,64 --cachegrind-out-file=$OUT/$c.cg build-vg/qsim data/baseline/$c.txt > $OUT/$c.out 2> $OUT/$c.summary
  cg_annotate $OUT/$c.cg | head -60 > $OUT/$c.annotate.txt
done
echo done
