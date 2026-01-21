#!/usr/bin/bash

# Parse command line arguments
DRY_RUN=false

# Activate virtual environment
source /home/hanlaw/tmp2/.venv/bin/activate

export CUDA_VISIBLE_DEVICES=2
# Set up configuration
export epochs=500
export basename="ablate_c_fixed_7_28_4" 
export logdir="logs"
#export extra_for_both=" ++dataset.name=qm9 ++dataset.split_args.split_type=ignorethis"
export base_command="python main.py --config-name=qm9_task_detection  ++dataset.name=qm9 ++dataset.split_args.split_type=ignorethis ++training.epochs=$epochs "

# Define the model architecture options
export NUM_LAYERS_OPTIONS=(2 3 4)
export IRREPS_HIDDEN_OPTIONS=("16x0e + 4x1e" "8x0e + 2x1e" "32x0e + 8x1e")

# ++save_dir=${basename}

# note: not using atomic datasets version, need to fix. also compare generally that it's fair

# Create log directory if it doesn't exist
mkdir -p "$logdir"

for num_layers in "${NUM_LAYERS_OPTIONS[@]}"; do
    for irreps_hidden in "${IRREPS_HIDDEN_OPTIONS[@]}"; do
        # Create descriptive suffix for this configuration
        export suffix="layers_${num_layers}_hidden_${irreps_hidden// /_}"
        export run_command="${base_command} ++dataset.task_dependent_args.c_args.model_args.num_layers=${num_layers} ++dataset.task_dependent_args.c_args.model_args.irreps_hidden=\"${irreps_hidden}\" ++save_dir=${basename}_${suffix}"
        
        session="${basename}_${suffix}"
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
                echo 'Logging started for layers ${num_layers} hidden ${irreps_hidden}';

                $run_command ;
                
                tmux kill-session -t $session
            " C-m
        fi
    done
done
