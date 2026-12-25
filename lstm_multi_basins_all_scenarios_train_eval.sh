#!/bin/bash
#SBATCH --job-name=LSTMgpu
#SBATCH --output=/bighome/hdagne1/NeuralNGEN/runs/logs/lstmgpu_%A_%a.out
#SBATCH --error=/bighome/hdagne1/NeuralNGEN/runs/logs/lstmgpu_%A_%a.err
#SBATCH --partition=main
#SBATCH --qos=main
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-5
#SBATCH --requeue

source ~/.bashrc
conda activate nh-dev

cd /bighome/hdagne1/NeuralNGEN
export PYTHONPATH=/bighome/hdagne1/NeuralNGEN:${PYTHONPATH}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/logs

# MSE, MAE-Q, MAE-Q+dQ, CRPS-Q, CRPS-dQ, CRPS-Q+dQ
SCENARIOS=(mse_v6 mae_v6 mae_all_v6 fdc_v6 rfl_v6 all_v6)
SCENARIO=${SCENARIOS[$SLURM_ARRAY_TASK_ID]}
CFG=configs/scoring_rule_multi_${SCENARIO}.yml
RUN=runs/scoring_rule_multi_${SCENARIO}

echo "Task $SLURM_ARRAY_TASK_ID -> scenario=$SCENARIO  config=$CFG"

if [ -f "$RUN/model_final.pt" ] && [ -z "$FORCE" ]; then
    echo "model_final.pt exists in $RUN -> skipping training (set FORCE=1 to retrain)"
else
    python -u main.py train_multi --config $CFG --gpu 0
fi

python -u main.py evaluate_multi --config $CFG --gpu 0











# #!/usr/bin/env bash
# #SBATCH --job-name=LSTMgpu
# #SBATCH --output=/bighome/hdagne1/NeuralNGEN/runs/logs/lstmgpu_%A_%a.out
# #SBATCH --error=/bighome/hdagne1/NeuralNGEN/runs/logs/lstmgpu_%A_%a.err
# #SBATCH --partition=gpu
# #SBATCH --qos=gpu
# #SBATCH --gres=gpu:1
# #SBATCH --cpus-per-task=8
# #SBATCH --mem=192G
# #SBATCH --time=1-12:00:00
# #SBATCH --array=5
# #SBATCH --exclude=uahpc-gpu002,uahpc-gpu010


# source ~/.bashrc
# conda activate nh-dev

# cd /bighome/hdagne1/NeuralNGEN
# export PYTHONPATH=/bighome/hdagne1:${PYTHONPATH}
# export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# mkdir -p runs/logs

# VER=${VER:-v5}      # v5 = pure CRPS scenarios + MAE controls; MSE baseline is runs/scoring_rule_multi_mse (task 0 not run)
# SCENARIOS=(mse rfl fdc all mae mae_all)
# SCENARIO=${SCENARIOS[$SLURM_ARRAY_TASK_ID]}
# CFG=configs/scoring_rule_multi_${SCENARIO}_${VER}.yml
# RUN=runs/scoring_rule_multi_${SCENARIO}_${VER}

# echo "Task $SLURM_ARRAY_TASK_ID -> scenario=$SCENARIO  version=$VER  config=$CFG"

# if [ -f "$RUN/model_final.pt" ] && [ -z "$FORCE" ]; then
#     echo "model_final.pt exists in $RUN -> skipping training (set FORCE=1 to retrain)"
# else
#     python -u main.py train_multi --config $CFG --gpu 0
# fi

# python -u main.py evaluate_multi --config $CFG --gpu 0







# #!/bin/bash
# #SBATCH --job-name=LSTMgpu
# #SBATCH --output=/bighome/hdagne1/NeuralNGEN/runs/logs/lstmgpu_%A_%a.out
# #SBATCH --error=/bighome/hdagne1/NeuralNGEN/runs/logs/lstmgpu_%A_%a.err
# #SBATCH --partition=gpu
# #SBATCH --qos=gpu
# #SBATCH --time=08:00:00
# #SBATCH --cpus-per-task=16
# #SBATCH --mem=192G
# #SBATCH --gres=gpu:1
# #SBATCH --array=5
# #SBATCH --requeue

# source ~/.bashrc
# conda activate nh-dev

# cd /bighome/hdagne1/NeuralNGEN
# export PYTHONPATH=/bighome/hdagne1:${PYTHONPATH}
# export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# mkdir -p runs/logs

# VER=${VER:-v5}      # v5 = pure CRPS scenarios + MAE control; MSE baseline stays at v2 (task 0 not run)
# SCENARIOS=(mse rfl fdc all mae)
# SCENARIO=${SCENARIOS[$SLURM_ARRAY_TASK_ID]}
# CFG=configs/scoring_rule_multi_${SCENARIO}_${VER}.yml
# RUN=runs/scoring_rule_multi_${SCENARIO}_${VER}

# echo "Task $SLURM_ARRAY_TASK_ID -> scenario=$SCENARIO  version=$VER  config=$CFG"

# if [ -f "$RUN/model_final.pt" ] && [ -z "$FORCE" ]; then
#     echo "model_final.pt exists in $RUN -> skipping training (set FORCE=1 to retrain)"
# else
#     python -u main.py train_multi --config $CFG --gpu 0
# fi

# python -u main.py evaluate_multi --config $CFG --gpu 0
















# #!/bin/bash
# #SBATCH --job-name=LSTM4
# #SBATCH --output=/bighome/hdagne1/NeuralNGEN/runs/logs/lstm4_%A_%a.out
# #SBATCH --error=/bighome/hdagne1/NeuralNGEN/runs/logs/lstm4_%A_%a.err
# #SBATCH --partition=gpu
# #SBATCH --qos=gpu
# #SBATCH --time=72:00:00
# #SBATCH --cpus-per-task=32
# #SBATCH --mem=256G
# #SBATCH --gres=gpu:1
# #SBATCH --array=0-3
# #SBATCH --requeue

# source ~/.bashrc
# conda activate nh-dev

# cd /bighome/hdagne1/NeuralNGEN
# export PYTHONPATH=/bighome/hdagne1:${PYTHONPATH}
# export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# mkdir -p runs/logs

# SCENARIOS=(mse rfl fdc all)
# SCENARIO=${SCENARIOS[$SLURM_ARRAY_TASK_ID]}
# CFG=configs/scoring_rule_multi_${SCENARIO}_v2.yml
# RUN=runs/scoring_rule_multi_${SCENARIO}_v2

# echo "Task $SLURM_ARRAY_TASK_ID -> scenario=$SCENARIO  config=$CFG"

# if [ -f "$RUN/model_final.pt" ] && [ -z "$FORCE" ]; then
#     echo "model_final.pt exists in $RUN -> skipping training (set FORCE=1 to retrain)"
# else
#     python -u main.py train_multi --config $CFG --gpu 0
# fi

# python -u main.py evaluate_multi --config $CFG --gpu 0