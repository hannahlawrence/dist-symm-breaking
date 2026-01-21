#!/bin/bash

split_seeds=(
    0
)

baselines=(
    'mmd_chamfer'
    'mmd_hausdorff'
    'mmd_stupid'
)

script_name="main.py"
save_base_dir="results/try_local_1"
# Iterate over each split, and transformed_balance value
for split in "${split_seeds[@]}"; do

    save_dir="$save_base_dir/split_$split/classifier"
    
    echo "Running script for qm9 -- split seed: $split"

    # value computation on full dataset
    python $script_name dataset=local_qm9_detection training.use_wandb=True ++save_dir=$save_dir training.split_seed=$split

    for baseline in "${baselines[@]}"; do
        

        # p-value computation 
        save_dir="$save_base_dir/split_$split/$baseline"
        python $script_name dataset=local_qm9_detection training.use_wandb=False ++save_dir=$save_dir pvalue=pvalue_1000 ++pvalue.method=$baseline training.split_seed=$split 

        echo "Finished processing split: $split"
        echo "-------------------------------------------------------------"

    done
done

echo "All splits and transformed balances have been processed."