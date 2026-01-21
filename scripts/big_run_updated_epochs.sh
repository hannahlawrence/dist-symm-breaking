#!/bin/bash

split_seeds=(
    0
    # 42
    # 568
    # 931
    # 2048
)

transformed_balance=(
    0.0
    0.25
    0.5
    0.75
    1.0
)

script_name="main.py"
save_base_dir="results/big_qm9_updated_epochs"
# Iterate over each split, and transformed_balance value
for split in "${split_seeds[@]}"; do
    for balance in "${transformed_balance[@]}"; do
        save_dir="$save_base_dir/split_$split/balance_$balance"
        echo "Running script for qm9 -- split seed: $split, balance: $balance"

        # value computation on full dataset
        # python $script_name dataset=qm9_detection training.use_wandb=True ++dataset.augment_args.transform=$balance ++save_dir=$save_dir dataset.augment_args.do_augment=True

        # p-value computation 
        save_dir="$save_base_dir/split_$split/balance_$balance/pvalue"
        python $script_name dataset=qm9_detection training.use_wandb=True ++dataset.augment_args.transform=$balance ++save_dir=$save_dir pvalue=pvalue_1000 dataset.augment_args.do_augment=True training.epochs=150 training.learning_rate=3e-4

        echo "Finished processing molecule: split: $split, balance: $balance"
        echo "-------------------------------------------------------------"

    done
done

echo "All splits and transformed balances have been processed."