#!/usr/bin/bash

# Activate virtual environment
source /home/hanlaw/tmp2/.venv/bin/activate

# Set up configuration
export basename="qm9_train_seed"
export tmuxname="qm9ts"
export logdir="logs"

# Create log directory if it doesn't exist
mkdir -p "$logdir"

for seed in 0 1 2 3 4; do
    session="${tmuxname}_$seed"
    logfile="${logdir}/${session}.log"

    # Start session
    tmux new-session -d -s "$session"

    # Send logging and python command (stderr and stdout via tee)
    tmux send-keys -t "$session" "
        exec > >(tee \"$logfile\") 2>&1;
        echo 'Logging started for seed $seed';
        python main.py --config-name=qm9_regression ++save_dir='${basename}_$seed' ++training.training_seed=$seed ++training.split_seed=$seed;
        tmux kill-session -t $session
    " C-m
done

# 
