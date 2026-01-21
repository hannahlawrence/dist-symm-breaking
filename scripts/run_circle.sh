#!/usr/bin/bash

source /home/hanlaw/tmp/.venv/bin/activate
export basename="e200_sub100"
export tmuxname="fc"  # controls tmux session & log file prefixes
export logdir="logs"


for tri in 9; do

# still not augmenting correctly? why not?

    tmux new-session -d -s "${tmuxname}_no_yes_$tri" \
        "python main.py +save_dir='${basename}_aug_no_yes_seed_$tri' dataset=toy_circle training=toy_circle_training model=mlp_for_toy_circle dataset.augment_args.transform=1.0 dataset.augment_args.train=False dataset.augment_args.val=True dataset.augment_args.test=True training.training_seed=$tri; tmux kill-session -t ${tmuxname}_no_yes_$tri"
    tmux pipe-pane -t "${tmuxname}_no_yes_$tri" -o "cat > ${logdir}/${tmuxname}_no_yes_seed_${tri}.log"

    tmux new-session -d -s "${tmuxname}_yes_yes_$tri" \
        "python main.py +save_dir='${basename}_aug_yes_yes_seed_$tri' dataset=toy_circle training=toy_circle_training model=mlp_for_toy_circle dataset.augment_args.transform=1.0 dataset.augment_args.train=True dataset.augment_args.val=True dataset.augment_args.test=True training.training_seed=$tri; tmux kill-session -t ${tmuxname}_yes_yes_$tri"
    tmux pipe-pane -t "${tmuxname}_yes_yes_$tri" -o "cat > ${logdir}/${tmuxname}_yes_yes_seed_${tri}.log"

    tmux new-session -d -s "${tmuxname}_no_no_$tri" \
        "python main.py +save_dir='${basename}_aug_no_no_seed_$tri' dataset=toy_circle training=toy_circle_training model=mlp_for_toy_circle dataset.augment_args.transform=1.0 dataset.augment_args.train=False dataset.augment_args.val=False dataset.augment_args.test=False training.training_seed=$tri; tmux kill-session -t ${tmuxname}_no_no_$tri"
    tmux pipe-pane -t "${tmuxname}_no_no_$tri" -o "cat > ${logdir}/${tmuxname}_no_no_seed_${tri}.log"

    tmux new-session -d -s "${tmuxname}_yes_no_$tri" \
        "python main.py +save_dir='${basename}_aug_yes_no_seed_$tri' dataset=toy_circle training=toy_circle_training model=mlp_for_toy_circle dataset.augment_args.transform=1.0 dataset.augment_args.train=True dataset.augment_args.val=False dataset.augment_args.test=False training.training_seed=$tri; tmux kill-session -t ${tmuxname}_yes_no_$tri"
    tmux pipe-pane -t "${tmuxname}_yes_no_$tri" -o "cat > ${logdir}/${tmuxname}_yes_no_seed_${tri}.log"

done