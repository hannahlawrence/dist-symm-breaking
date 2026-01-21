#!/usr/bin/bash

# Activate virtual environment
source /home/hanlaw/tmp2/.venv/bin/activate

export CUDA_VISIBLE_DEVICES=2
# Set up configuration
export epochs=500
export basename="new1_qm9_predict_g_fixed_e${epochs}" 
export logdir="logs"
export extra_for_both=""


# note: not using atomic datasets version, need to fix. also compare generally that it's fair
run_commands=("python main.py --config-name=local_qm9_predict_g ++save_dir=local_${basename} ++training.epochs=$epochs $extra_for_both" "python main.py --config-name=qm9_predict_g ++save_dir=${basename} ++training.epochs=$epochs $extra_for_both" "python main.py --config-name=local_outrot_qm9_predict_g ++save_dir=local_${basename} ++training.epochs=$epochs $extra_for_both model=transformer_for_rot" "python main.py --config-name=qm9_outrot_predict_g ++save_dir=${basename} ++training.epochs=$epochs $extra_for_both model=transformer_for_rot") # "mnist_detection")
run_names=("local" "regular" "local_outrot" "regular_outrot")

# Create log directory if it doesn't exist
mkdir -p "$logdir"

for a in "${!run_commands[@]}"; do
    export run_command="${run_commands[$a]}"
    export run_name="${run_names[$a]}"
        
    session="${basename}_${run_name}"
    logfile="${logdir}/${session}.log"

    echo $session
    echo 'running command'
    echo $run_command
    echo 'log file:'
    echo $logfile

    # Start session
    tmux new-session -d -s "$session"

    # Send logging and python command (stderr and stdout via tee)
    tmux send-keys -t "$session" "
        exec > >(tee \"$logfile\") 2>&1;
        echo 'Logging started for seed $seed';

        $run_command ;
        
        tmux kill-session -t $session
    " C-m
done
