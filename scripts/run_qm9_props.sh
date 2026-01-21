#!/usr/bin/bash

# Activate virtual environment
source /home/hanlaw/tmp2/.venv/bin/activate

# Set up configuration
export basename="qm9_prop"
export tmuxname="qm9p"
export logdir="logs"

export valfrac=0.1
train_props=(0.1 0.5 0.8 0.9 0.97)

# Create log directory if it doesn't exist
mkdir -p "$logdir"

for seed in 3 4 5 6; do
    for i in "${!train_props[@]}"; do
        run_id="${seed}_tp_${i}"
        session="${tmuxname}_${run_id}"
        logfile="${logdir}/${session}.log"

        export train_prop="${train_props[$i]}"
        export absolute_train_prop=$(awk -v train_prop="$train_prop" -v valfrac="$valfrac" 'BEGIN { print (1 - valfrac) * train_prop }') 
        export test_prop=$(awk -v train="$train_prop" 'BEGIN { print 1.0 - train }') 
        export val_abs_prop=$(awk -v train_prop="$train_prop" -v valfrac="$valfrac"  'BEGIN { print ($valfrac * $train_prop) }') #this one is printing as 0, not sure why, shouldn't matter for performance

        # Start session
        tmux new-session -d -s "$session"

        # Send logging and python command (stderr and stdout via tee)
        tmux send-keys -t "$session" "
            exec > >(tee \"$logfile\") 2>&1;
            echo 'Logging started for seed $seed';

            echo 'overall train_prop ${train_prop} absolute_train_prop ${absolute_train_prop} valfrac $valfrac val_abs_prop  ${val_abs_prop} test_prop ${test_prop}';

            python main.py --config-name=qm9_regression ++save_dir='${basename}_${run_id}' ++training.training_seed=$seed ++training.split_seed=$seed ++dataset.split_args.train_prop=${train_prop} ++dataset.split_args.test_prop=${test_prop} ++dataset.split_args.validation_args.val_prop=${valfrac};
            
            tmux kill-session -t $session
        " C-m
    done
done

# 
