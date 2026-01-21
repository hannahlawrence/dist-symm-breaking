#!/usr/bin/bash

source /home/hanlaw/tmp/.venv/bin/activate

for tri in {1 2 3}; do
    #python main.py +save_dir='seed0_transformer_without_rot' model=transformer dataset=qm9_regression dataset.augment_args.transform=0.0 training.epochs=3 # dataset.split_args.use_full_dataset=False dataset.split_args.subset_size=1000

    #python main.py +save_dir='seed0_transformer_with_rot' model=transformer dataset=qm9_regression dataset.augment_args.transform=1.0  training.epochs=3

    python main.py +save_dir='fixed_seed0_equiv_molnet_without_rot' model=molnet dataset=qm9_regression dataset.augment_args.transform=0.0  training.epochs=3

    #python main.py +save_dir='seed0_equiv_molnet_with_rot' model=molnet dataset=qm9_regression dataset.augment_args.transform=1.0  training.epochs=3
done


# python main.py +save_dir='temp' model=molnet dataset=qm9_regression dataset.augment_args.transform=0.0 dataset.split_args.use_full_dataset=False dataset.split_args.subset_size=1000