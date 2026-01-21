#!/usr/bin/bash

source /home/hanlaw/tmp/.venv/bin/activate

python main.py dataset=qm9_detection  dataset.augment_args.transform=0
python main.py dataset=qm9_detection  dataset.augment_args.transform=0.2
python main.py dataset=qm9_detection  dataset.augment_args.transform=0.4 # dataset.split_args.use_full_dataset=False dataset.split_args.subset_size=10000 
python main.py dataset=qm9_detection  dataset.augment_args.transform=0.6
python main.py dataset=qm9_detection  dataset.augment_args.transform=0.8
python main.py dataset=qm9_detection  dataset.augment_args.transform=1.0