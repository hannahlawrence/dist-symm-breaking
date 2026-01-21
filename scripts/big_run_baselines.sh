#!/bin/bash

split_seeds=(
    0
    42
    568
    931
    2048
)

transformed_balance=(
    0.0
    0.25
    0.5
    0.75
    1.0
)

baselines=(
    'mmd_chamfer'
    'mmd_hausdorff'
    'mmd_stupid'
)

script_name="main.py"
save_base_dir="results/big_baselines_3"
# Iterate over each split, and transformed_balance value
for split in "${split_seeds[@]}"; do
    for balance in "${transformed_balance[@]}"; do
        for baseline in "${baselines[@]}"; do
            save_dir="$save_base_dir/split_$split/balance_$balance"
            echo "Running script for qm9 -- split seed: $split, balance: $balance"

            # value computation on full dataset
            # save_dir="$save_base_dir/split_$split/balance_$balance/$baseline"
            # python $script_name dataset=qm9_detection training.use_wandb=True ++dataset.augment_args.transform=$balance ++save_dir=$save_dir pvalue=pvalue_1000 ++pvalue.method=$baseline dataset.augment_args.do_augment=True

            # p-value computation 
            save_dir="$save_base_dir/split_$split/balance_$balance/$baseline"
            python $script_name dataset=qm9_detection training.use_wandb=True ++dataset.augment_args.transform=$balance ++save_dir=$save_dir pvalue=pvalue_1000 ++pvalue.method=$baseline dataset.augment_args.do_augment=True

            echo "Finished processing split: $split, balance: $balance"
            echo "-------------------------------------------------------------"

        done
    done
done

echo "All splits and transformed balances have been processed."