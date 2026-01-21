#!/usr/bin/bash

# Activate virtual environment
source /home/hanlaw/tmp2/.venv/bin/activate

# Set up configuration
export basename="new8_a_qm9_atomic" 
export logdir="logs"

config_names=("qm9_task_detection" "qm9_task_direct")
c_learned_arr=("True" "False")
target_names=('mu' 'U0' 'G' 'H' 'alpha' 'homo' 'lumo' 'gap' 'r2' 'zpve' 'U' 'Cv' 'U0_atom' 'U_atom' 'H_atom' 'G_atom' 'A' 'B' 'C')

# Create log directory if it doesn't exist
mkdir -p "$logdir"

max_jobs=5

for i in "${!config_names[@]}"; do
    for v in "${!c_learned_arr[@]}"; do
        for seed in 0; do        
            for t in "${!target_names[@]}"; do
                export target="${target_names[$t]}"
                export config_name="${config_names[$i]}"
                export c_learned="${c_learned_arr[$v]}"
                

                run_id="seed_${seed}_cfg_${config_name}_c_learned_${c_learned}_target_${target}"
                session="${basename}_${run_id}"
                logfile="${logdir}/${session}.log"

                echo $run_id

                #running=$(nvidia-smi -i 0 | grep python | wc -l)
                free_mem=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
                sleep 60
                echo "free mem is $free_mem"
                if [ "$free_mem" -ge 10000 ]; then
                    echo "Launching job ${session} at $(date)"                

                    # Start session
                    tmux new-session -d -s "$session"

                    # Send logging and python command (stderr and stdout via tee)
                    tmux send-keys -t "$session" "
                        exec > >(tee \"$logfile\") 2>&1;
                        echo 'Logging started for seed $seed';
                    
                            python main.py --config-name=${config_name} ++save_dir='${basename}_${run_id}' ++training.training_seed=$seed ++training.split_seed=$seed ++dataset.task_dependent_args.c_args.learned=${c_learned} ++dataset.target=${target} ++training.epochs=50; 
                        
                        tmux kill-session -t $session
                    " C-m
                else
                    echo "Too many jobs running ($running/$max_jobs), waiting..."
                    sleep 10
                fi
            done
        done
    done
done

#  ++dataset.task_dependent_args.c_args.model_args.irreps_hidden="32x0e+16x1o"