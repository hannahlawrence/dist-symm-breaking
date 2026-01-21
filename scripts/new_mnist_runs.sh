#!/usr/bin/bash

# Activate virtual environment
source /home/hanlaw/tmp2/.venv/bin/activate

export CUDA_VISIBLE_DEVICES=2

# MNIST task-independent detection metric on full dataset: verify (lot of epochs)

#python /home/hanlaw/dist-symm-breaking/materials/main.py --config-name=mnist_detection ++save_dir=mnist_full_dataset_detection_defaults_e80 ++training.epochs=50;

# MNIST classification with selective sampling 

ds_options=("++dataset.split_args.subset_size=200 ++dataset.split_args.use_full_dataset=False" "++dataset.split_args.subset_size=500 ++dataset.split_args.use_full_dataset=False") #("" "++dataset.split_args.subset_size=5000 ++dataset.split_args.use_full_dataset=False")
ds_names=("subset_200_ds" "subset_500_ds") #)("full_ds" "subset_5k_ds")

EPOCHS=80

for i in {0..1}; do
    extra_ds_args=${ds_options[$i]}
    ds_name=${ds_names[$i]}

    # MNIST classification with sampling from all four
    python /home/hanlaw/dist-symm-breaking/materials/main.py --config-name=mnist_classification ++save_dir=mnist_classification_${ds_name}_try_all_then_sample_e${EPOCHS} ++dataset.augment_args.do_augment=True ++dataset.augment_args.transform=1.0 ++dataset.augment_args.transform_method_args.method='rotate_selectively' ++dataset.augment_args.transform_method_args.rotation_selection_strategy='try_all_then_sample' ++training.epochs=$EPOCHS ${extra_ds_args}

    # MNIST classification with random sample then check
    python /home/hanlaw/dist-symm-breaking/materials/main.py --config-name=mnist_classification ++save_dir=mnist_classification_${ds_name}_random_then_check_e${EPOCHS} ++dataset.augment_args.do_augment=True ++dataset.augment_args.transform=1.0 ++dataset.augment_args.transform_method_args.method='rotate_selectively' ++dataset.augment_args.transform_method_args.rotation_selection_strategy='random_then_check' ++training.epochs=$EPOCHS ${extra_ds_args};

    # MNIST classification with regular old augmentation
    python /home/hanlaw/dist-symm-breaking/materials/main.py --config-name=mnist_classification ++save_dir=mnist_classification_${ds_name}_regular_rotation_e${EPOCHS} ++dataset.augment_args.do_augment=True ++dataset.augment_args.transform=1.0 ++dataset.augment_args.transform_method_args.method='rotate' ++training.epochs=$EPOCHS ${extra_ds_args};

    # MNIST classification with no augmentation
    python /home/hanlaw/dist-symm-breaking/materials/main.py --config-name=mnist_classification ++save_dir=mnist_classification_${ds_name}_no_augmentation_e${EPOCHS} ++dataset.augment_args.do_augment=False ++training.epochs=$EPOCHS ${extra_ds_args};
done