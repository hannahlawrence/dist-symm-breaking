#!/usr/bin/bash

export CUDA_VISIBLE_DEVICES=1
# Activate virtual environment
source /home/hanlaw/tmp2/.venv/bin/activate

# Set up configuration
export basename="new9_a_qm9_atomic" 
export logdir="logs"

config_names=("qm9_task_detection") # "qm9_task_direct")
c_learned_arr=("False")
target_names=('mu' 'alpha' 'homo' 'lumo' 'gap')
#('r2' 'zpve' 'U0' 'U' 'H' 'G' 'Cv')

#[“mu”, “alpha”, “homo”, “lumo”, “gap”, “r2", “zpve”,“U0", “U”, “H”, “G”, “Cv”]
#('mu' 'U0' 'G' 'H' 'alpha' 'homo' 'lumo' 'gap' 'r2')
# ('zpve' 'U' 'Cv' 'U0_atom' 'U_atom' 'H_atom' 'G_atom' 'A' 'B' 'C')

# Create log directory if it doesn't exist
mkdir -p "$logdir"

max_jobs=5

for i in "${!config_names[@]}"; do
    for v in "${!c_learned_arr[@]}"; do
        for seed in 1; do        
            for t in "${!target_names[@]}"; do
                export target="${target_names[$t]}"
                export config_name="${config_names[$i]}"
                export c_learned="${c_learned_arr[$v]}"
                

                run_id="seed_${seed}_cfg_${config_name}_c_learned_${c_learned}_target_${target}"
                session="${basename}_${run_id}"
                logfile="${logdir}/${session}.log"

                echo $run_id

                python main.py --config-name=${config_name} ++save_dir=${basename}_${run_id} ++training.training_seed=$seed ++training.split_seed=$seed ++dataset.task_dependent_args.c_args.learned=${c_learned} ++dataset.target=${target} ++training.epochs=50; 

            done
        done
    done
done

#  ++dataset.task_dependent_args.c_args.model_args.irreps_hidden="32x0e+16x1o"