#!/usr/bin/bash

# Parse command line arguments
DRY_RUN=false

# Activate virtual environment
source /home/hanlaw/tmp2/.venv/bin/activate

export CUDA_VISIBLE_DEVICES=2
# Set up configuration
export epochs=500
export basename="ablate_c_mnist_7_29_1" 
export logdir="logs"
export base_command="python main.py --config-name=mnist_task_detection ++training.epochs=$epochs "

# Define the model ablation configs
export MLP_ABLATION_CONFIGS=("" "_shallow" "_deep" "_small_hidden" "_large_hidden" "_tiny")

# this is wrong, the ablation has to happen on c -- this is actually ablating the second model that predicts y from c. alas!

# Create log directory if it doesn't exist
mkdir -p "$logdir"

for a in "${!MLP_ABLATION_CONFIGS[@]}"; do
    export suffix="${MLP_ABLATION_CONFIGS[$a]}"
    export mlp_config="mlp_for_rot_90_y${suffix}"

    export run_command="${base_command} model=${mlp_config} ++save_dir=${basename}_${suffix}"
        
    session="${basename}${suffix}"
    logfile="${logdir}/${session}.log"

    echo $session
    echo 'running command'
    echo $run_command
    echo 'log file:'
    echo $logfile

    if [ "$DRY_RUN" = true ]; then
        echo "=== DRY RUN - Would execute: ==="
        echo "tmux new-session -d -s \"$session\""
        echo "tmux send-keys -t \"$session\" \"$run_command\" C-m"
        echo "=================================="
        echo ""
    else
        # Start session
        tmux new-session -d -s "$session"

        # Send logging and python command (stderr and stdout via tee)
        tmux send-keys -t "$session" "
            exec > >(tee \"$logfile\") 2>&1;
            echo 'Logging started for config ${mlp_config}';

            $run_command ;
            
            tmux kill-session -t $session
        " C-m
    fi
done
