#!/usr/bin/bash

# Activate virtual environment
source /home/hanlaw/tmp2/.venv/bin/activate

export CUDA_VISIBLE_DEVICES=2
# Set up configuration
export epochs=40
export basename="random_qm9_predict_g_fixed_e${epochs}" 
export logdir="logs"
export extra_for_both=" ++dataset.augment_args.do_augment=True ++dataset.augment_args.transform=1.0 ++dataset.augment_args.train=True ++dataset.augment_args.val=True ++dataset.augment_args.test=True"


# note: not using atomic datasets version, need to fix. also compare generally that it's fair
run_commands=("python main.py --config-name=local_qm9_predict_g ++save_dir=local_${basename} ++training.epochs=$epochs $extra_for_both" "python main.py --config-name=qm9_predict_g ++save_dir=${basename} ++training.epochs=$epochs $extra_for_both") # "mnist_detection")
run_names=("local" "regular")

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
