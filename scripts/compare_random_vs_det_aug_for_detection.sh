#!/usr/bin/bash

source /home/hanlaw/tmp/.venv/bin/activate

python main.py +save_dir='randomized_aug_1k' dataset.randomized_transform=True dataset.split_args.use_full_dataset=False dataset.split_args.subset_size=1000

python main.py +save_dir='deterministic_aug_1k' dataset.randomized_transform=False dataset.split_args.use_full_dataset=False dataset.split_args.subset_size=1000