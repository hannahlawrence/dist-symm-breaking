#!/usr/bin/bash

# Parse command line arguments
DRY_RUN=false

# Activate virtual environment
source /home/hanlaw/tmp2/.venv/bin/activate

export CUDA_VISIBLE_DEVICES=2
# Set up configuration
export epochs=500
export basename="ablate_trans_size_7_28_1" 
export logdir="logs"
export base_command="python main.py --config-name=qm9_detection  ++dataset.name=qm9 ++dataset.split_args.split_type=ignorethis ++training.epochs=$epochs "

TRANSFORMER_ABLATION_CONFIGS=("") #("_small_hidden" "_large_hidden" "_few_heads" "_many_heads" "_shallow" "_deep" "_tiny" "_micro")

# Create log directory if it doesn't exist
mkdir -p "$logdir"

for a in "${!TRANSFORMER_ABLATION_CONFIGS[@]}"; do
    
    export suffix="${TRANSFORMER_ABLATION_CONFIGS[$a]}"
    if [ "$suffix" = "baseline" ]; then
        export trans_config="transformer"
    else
        export trans_config="transformer${suffix}"
    fi
    export run_command="${base_command} model=${trans_config} ++save_dir=${basename}_${suffix}"
    #export run_name="${suffix}"
        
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
            echo 'Logging started for seed $seed';

            $run_command ;
            
            tmux kill-session -t $session
        " C-m
    fi
done
