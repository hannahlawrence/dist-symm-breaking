#!/usr/bin/bash

# Activate virtual environment
source /home/hanlaw/tmp2/.venv/bin/activate

export CUDA_VISIBLE_DEVICES=2
# Set up configuration
export basename="softmax_0_001_2_mnist" 
export logdir="logs"

config_names=("mnist_task_detection") # "mnist_detection")
c_learned_arr=("True" "False")
transform_levels=(0 0.25 0.5 0.75 1.0) #0.2 0.4 0.6 0.8 1.0)
train_aug_arr=("True") # "False")
test_aug_arr=("True") # "False")

# Create log directory if it doesn't exist
mkdir -p "$logdir"

for seed in 0 1; do
    for tai in "${!train_aug_arr[@]}"; do
        for ttai in "${!test_aug_arr[@]}"; do
            for tl in "${!transform_levels[@]}"; do
                for c in "${!config_names[@]}"; do
                    for cl in "${!c_learned_arr[@]}"; do
                        export train_aug="${train_aug_arr[$tai]}"
                        export test_aug="${test_aug_arr[$ttai]}"
                        export transform_level="${transform_levels[$tl]}"
                        export config_name="${config_names[$c]}"
                        export c_learned="${c_learned_arr[$cl]}"

                        run_id="seed_${seed}_cfg_${config_name}_c_learned_${c_learned}_transform_${tl}"
                        session="${basename}_${run_id}"
                        logfile="${logdir}/${session}.log"

                        echo $run_id

                        # Start session
                        tmux new-session -d -s "$session"

                        # Send logging and python command (stderr and stdout via tee)
                        tmux send-keys -t "$session" "
                            exec > >(tee \"$logfile\") 2>&1;
                            echo 'Logging started for seed $seed';

                            python main.py --config-name=${config_name} ++save_dir='${basename}_${run_id}' ++training.training_seed=$seed ++training.split_seed=$seed ++dataset.augment_args.do_augment=True ++dataset.augment_args.transform=${transform_level} ++dataset.augment_args.canonicalize=0.0 ++dataset.augment_args.train=${train_aug} ++dataset.augment_args.val=${test_aug} ++dataset.augment_args.test=${test_aug} ;
                            
                            tmux kill-session -t $session
                        " C-m
                    done
                done
            done
        done
    done

    # for v in "${!c_learned_arr[@]}"; do
    #     export c_learned="${c_learned_arr[$v]}" # will run each task-independent detection one twice. oh well!

    #     for t in "${!transform_levels[@]}"; do
    #         export transform_level="${transform_levels[$t]}"

    #         # classification with/without aug
            
            
    #         # all the metrics
    #         for i in "${!config_names[@]}"; do
    #             export config_name="${config_names[$i]}"
    #             run_id="seed_${seed}_cfg_${config_name}_c_learned_${c_learned}_transform_${t}"
    #             session="${basename}_${run_id}"
    #             logfile="${logdir}/${session}.log"

    #             echo $run_id

    #             # Start session
    #             tmux new-session -d -s "$session"

    #             # Send logging and python command (stderr and stdout via tee)
    #             tmux send-keys -t "$session" "
    #                 exec > >(tee \"$logfile\") 2>&1;
    #                 echo 'Logging started for seed $seed';


    #                 python main.py --config-name=${config_name} ++save_dir='${basename}_${run_id}' ++training.training_seed=$seed ++training.split_seed=$seed ++dataset.task_dependent_args.c_args.learned=${c_learned} ++dataset.augment_args.do_augment=True ++dataset.augment_args.transform=${transform_level} ++dataset.augment_args.canonicalize=0.0 ++dataset.augment_args.train=True ++dataset.augment_args.val=True ++dataset.augment_args.test=True ;
                    
    #                 tmux kill-session -t $session
    #             " C-m
    #         done
    #     done
    # done
done

# 
