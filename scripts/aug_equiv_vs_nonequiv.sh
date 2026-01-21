#!/usr/bin/bash

source /home/hanlaw/tmp/.venv/bin/activate
export basename=e2000_qm9
export epochs=2000

for tri in 1; do
    # No aug train, no aug test
    tmux new-session -d -s "run_no_no_$tri" "python main.py +save_dir='${basename}_aug_no_no_seed_$tri' model=transformer dataset=qm9_regression dataset.augment_args.transform=1.0 dataset.augment_args.train=False dataset.augment_args.val=False dataset.augment_args.test=False training.training_seed=$tri ++training.epochs=$epochs > ${basename}_no_no_seed_${tri}.log 2>&1"

    # Aug train, no aug test
    tmux new-session -d -s "run_yes_no_$tri" "python main.py +save_dir='${basename}_aug_yes_no_seed_$tri' model=transformer dataset=qm9_regression dataset.augment_args.transform=1.0 dataset.augment_args.train=True dataset.augment_args.val=False dataset.augment_args.test=False training.training_seed=$tri ++training.epochs=$epochs > ${basename}_yes_no_seed_${tri}.log 2>&1"

    # No aug train, aug test
    tmux new-session -d -s "run_no_yes_$tri" "python main.py +save_dir='${basename}_aug_no_yes_seed_$tri' model=transformer dataset=qm9_regression dataset.augment_args.transform=1.0 dataset.augment_args.train=False dataset.augment_args.val=True dataset.augment_args.test=True training.training_seed=$tri ++training.epochs=$epochs > ${basename}_no_yes_seed_${tri}.log 2>&1"

    # Aug train, aug test
    tmux new-session -d -s "run_yes_yes_$tri" "python main.py +save_dir='${basename}_aug_yes_yes_seed_$tri' model=transformer dataset=qm9_regression dataset.augment_args.transform=1.0 dataset.augment_args.train=True dataset.augment_args.val=True dataset.augment_args.test=True training.training_seed=$tri ++training.epochs=$epochs > ${basename}_yes_yes_seed_${tri}.log 2>&1"

    # python main.py +save_dir="${basename}_aug_no_no_seed_$tri" model=transformer dataset=qm9_regression dataset.augment_args.transform=1.0 dataset.augment_args.train=False dataset.augment_args.val=False dataset.augment_args.test=False training.training_seed=$tri ++training.epochs=$epochs # no aug train, no aug test

    # python main.py +save_dir="${basename}_aug_yes_no_seed_$tri" model=transformer dataset=qm9_regression dataset.augment_args.transform=1.0 dataset.augment_args.train=True dataset.augment_args.val=False dataset.augment_args.test=False training.training_seed=$tri ++training.epochs=$epochs # aug train, no aug test

    # python main.py +save_dir="${basename}_aug_no_yes_seed_$tri" model=transformer dataset=qm9_regression dataset.augment_args.transform=1.0 dataset.augment_args.train=False dataset.augment_args.val=True dataset.augment_args.test=True training.training_seed=$tri ++training.epochs=$epochs # no aug train, aug test

    # python main.py +save_dir="${basename}_aug_yes_yes_seed_$tri" model=transformer dataset=qm9_regression dataset.augment_args.transform=1.0 dataset.augment_args.train=True dataset.augment_args.val=True dataset.augment_args.test=True training.training_seed=$tri ++training.epochs=$epochs # aug train, aug test

done
