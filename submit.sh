#!/bin/bash
#PBS -N HierFinMem_Final
#PBS -q gpu
#PBS -l select=1:ncpus=16:ngpus=8:mem=256gb
#PBS -l walltime=8:00:00
#PBS -j oe

cd $PBS_O_WORKDIR
source /home/soft/anaconda3/etc/profile.d/conda.sh
conda activate hierfinmem

# Critical: disable wandb causes hang in DDP
export WANDB_MODE=disabled
export TORCH_USE_CUDA_DSA=1
export NCCL_BLOCKING_WAIT=1

python main.py --mode train