#!/usr/bin/bash

# Activate virtual environment
source /home/hanlaw/tmp2/.venv/bin/activate

export CUDA_VISIBLE_DEVICES=2

# Set up configuration
export BASE_NAME="mnist_detection_ablation_subset_size"
export logdir="logs"

# Default parameters
DEFAULT_SUBSET_SIZE=5000
DEFAULT_LR=3e-4
DEFAULT_ARCH="cnn"
DEFAULT_SIZE="medium"
DEFAULT_SEED=0

# Varying parameter
SUBSET_SIZES=(500 1000 5000 10000 30000)

# Build arrays of run commands and names
run_commands=()
run_names=()

for subset_size in "${SUBSET_SIZES[@]}"; do
    # Format save_dir
    save_dir="${BASE_NAME}-seed_${DEFAULT_SEED}-subset_${subset_size}-lr_${DEFAULT_LR}-model_${DEFAULT_ARCH}-size_${DEFAULT_SIZE}"
    # Format run_name
    run_name="seed_${DEFAULT_SEED}-subset_${subset_size}-lr_${DEFAULT_LR}-model_${DEFAULT_ARCH}-size_${DEFAULT_SIZE}"
    
    # Build model config name
    model_config="${DEFAULT_ARCH}_for_mnist_${DEFAULT_SIZE}"
    
    # Build command
    cmd="python main.py --config-name=mnist_detection"
    cmd="${cmd} ++save_dir=${save_dir}"
    cmd="${cmd} ++dataset.split_args.subset_size=${subset_size}"
    cmd="${cmd} ++dataset.split_args.use_full_dataset=False"
    cmd="${cmd} ++training.learning_rate=${DEFAULT_LR}"
    cmd="${cmd} ++training.training_seed=${DEFAULT_SEED}"
    cmd="${cmd} ++training.split_seed=${DEFAULT_SEED}"
    cmd="${cmd} ++model=${model_config}"
    
    run_commands+=("$cmd")
    run_names+=("$run_name")
done

# Create log directory if it doesn't exist
mkdir -p "$logdir"

# Run all commands
for a in "${!run_commands[@]}"; do
    export run_command="${run_commands[$a]}"
    export run_name="${run_names[$a]}"
        
    session="${BASE_NAME}_${run_name}"
    logfile="${logdir}/${session}.log"

    echo $session
    echo 'running command'
    echo $run_command
    echo 'log file:'
    echo $logfile

    # Start session
    tmux new-session -d -s "$session"

    # Send logging and python command (stderr and stdout via tee)
    tmux send-keys -t "$session" "
        exec > >(tee \"$logfile\") 2>&1;
        echo 'Logging started for ${run_name}';

        $run_command ;
        
        tmux kill-session -t $session
    " C-m
done













