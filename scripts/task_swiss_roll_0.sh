#!/usr/bin/bash

# Activate virtual environment
source /home/hanlaw/tmp2/.venv/bin/activate

# Set up configuration
export basename="sr0"
export tmuxname="sr0"
export logdir="logs"

export valfrac=0.1
config_names=("swiss_roll_task_detection" "swiss_roll_task_direct")
c_learned_arr=("True" "False")
sr_prob_arr=("0" "0.25" "0.5" "0.75" "1.0")

# Create log directory if it doesn't exist
mkdir -p "$logdir"

for seed in 0 1; do
    for i in "${!config_names[@]}"; do
        for v in "${!c_learned_arr[@]}"; do
            for s in "${!sr_prob_arr[@]}"; do
                export config_name="${config_names[$i]}"
                export c_learned="${c_learned_arr[$v]}"
                export sr_prob="${sr_prob_arr[$s]}"

                run_id="seed_${seed}_prob_${s}_cfg_${config_name}_c_learned_${c_learned}"
                session="${tmuxname}_${run_id}"
                logfile="${logdir}/${session}.log"

                echo $run_id

                # Start session
                tmux new-session -d -s "$session"

                # Send logging and python command (stderr and stdout via tee)
                tmux send-keys -t "$session" "
                    exec > >(tee \"$logfile\") 2>&1;
                    echo 'Logging started for seed $seed';


                    python main.py --config-name=${config_name} ++save_dir='${basename}_${run_id}' ++training.training_seed=$seed ++training.split_seed=$seed ++training.task_dependent_args.c_args.learned=${c_learned} ++training.learning_rate=3e-4 ++dataset.prob=${sr_prob}; 
                    
                    tmux kill-session -t $session
                " C-m
                done
            done
    done
done

# 
