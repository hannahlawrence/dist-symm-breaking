#!/usr/bin/bash

source /home/hanlaw/tmp/.venv/bin/activate

for tri in {1}; do
    python main.py +save_dir='fixed_transformer_without_rot' model=transformer dataset=qm9_regression dataset.augment_args.transform=0.0 # dataset.split_args.use_full_dataset=False dataset.split_args.subset_size=1000

    python main.py +save_dir='fixed_transformer_with_rot' model=transformer dataset=qm9_regression dataset.augment_args.transform=1.0 

    python main.py +save_dir='fixed_equiv_molnet_without_rot' model=molnet dataset=qm9_regression dataset.augment_args.transform=0.0 

    python main.py +save_dir='fixed_equiv_molnet_with_rot' model=molnet dataset=qm9_regression dataset.augment_args.transform=1.0 
done
