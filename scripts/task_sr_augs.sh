#!/usr/bin/bash

# Activate virtual environment
source /home/hanlaw/tmp2/.venv/bin/activate

# Set up configuration
export basename="sr0"
export tmuxname="sr0"
export logdir="logs"

export valfrac=0.1
config_names=("swiss_roll_classification")
train_aug_arr=("True" "False")
test_aug_arr=("True" "False")
sr_prob_arr=("0" "0.25" "0.5" "0.75" "1.0")

# Create log directory if it doesn't exist
mkdir -p "$logdir"

for seed in 0 1; do
    for i in "${!config_names[@]}"; do
        for v in "${!train_aug_arr[@]}"; do
            for w in "${!test_aug_arr[@]}"; do
                for s in "${!sr_prob_arr[@]}"; do
                    export config_name="${config_names[$i]}"
                    export train_aug="${train_aug_arr[$v]}"
                    export test_aug="${test_aug_arr[$w]}"
                    export sr_prob="${sr_prob_arr[$s]}"

                    run_id="seed_${seed}_prob_${s}_cfg_${config_name}_tr_aug_${train_aug}_test_aug_${test_aug}"
                    session="${tmuxname}_${run_id}"
                    logfile="${logdir}/${session}.log"

                    echo $run_id

                    # Start session
                    tmux new-session -d -s "$session"

                    # Send logging and python command (stderr and stdout via tee)
                    tmux send-keys -t "$session" "
                        exec > >(tee \"$logfile\") 2>&1;
                        echo 'Logging started for seed $seed';


                        python main.py --config-name=${config_name} ++save_dir='${basename}_${run_id}' ++training.training_seed=$seed ++training.split_seed=$seed ++training.learning_rate=3e-4 ++dataset.prob=${sr_prob} ++dataset.augment_args.do_augment=True ++dataset.augment_args.train=${train_aug} ++dataset.augment_args.val=${test_aug} ++dataset.augment_args.test=${test_aug}; 
                        
                        tmux kill-session -t $session
                    " C-m
                done
            done
        done
    done
done

# 
