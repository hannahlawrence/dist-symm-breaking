#!/usr/bin/bash

# Activate virtual environment
source /home/hanlaw/tmp2/.venv/bin/activate

export CUDA_VISIBLE_DEVICES=2

# Set up configuration
export BASE_NAME="mnist_detection_ablation5_e400"
export logdir="logs"

# Ablation parameters
SUBSET_SIZES=(500 1000 5000 10000 30000)
LEARNING_RATES=(1e-4 3e-4 1e-3)
MODEL_ARCHS=("cnn" "transformer" "mlp")
MODEL_SIZES=("small" "medium" "large")
SEEDS=(2)

# Build arrays of run commands and names
run_commands=()
run_names=()

# Outer loop: seeds
for seed in "${SEEDS[@]}"; do
    # Inner loops: subset_size, lr, model_arch, model_size
    for subset_size in "${SUBSET_SIZES[@]}"; do
        for lr in "${LEARNING_RATES[@]}"; do
            for arch in "${MODEL_ARCHS[@]}"; do
                for size in "${MODEL_SIZES[@]}"; do
                    # Format save_dir (for wandb, keep descriptive)
                    save_dir="${BASE_NAME}-seed_${seed}-subset_${subset_size}-lr_${lr}-model_${arch}-size_${size}"
                    # Format run_name (for tmux session, use shorter format)
                    # Convert lr to compact format (e.g., 3e-4 -> 3e4)
                    lr_compact=$(echo "${lr}" | tr -d '-')
                    run_name="s${seed}_sub${subset_size}_lr${lr_compact}_${arch}_${size}"
                    
                    # Build model config name
                    model_config="${arch}_for_mnist_${size}"
                    
                    # Build command
                    cmd="python /home/hanlaw/dist-symm-breaking/materials/main.py --config-name=mnist_detection ++training.epochs=400"
                    cmd="${cmd} ++save_dir=${save_dir}"
                    cmd="${cmd} ++dataset.split_args.subset_size=${subset_size}"
                    cmd="${cmd} ++dataset.split_args.use_full_dataset=False"
                    cmd="${cmd} ++training.learning_rate=${lr}"
                    cmd="${cmd} ++training.training_seed=${seed}"
                    cmd="${cmd} ++training.split_seed=${seed}"
                    cmd="${cmd} model=${model_config}"
                    
                    run_commands+=("$cmd")
                    run_names+=("$run_name")
                done
            done
        done
    done
done

# Create log directory if it doesn't exist
mkdir -p "$logdir"

# Function to count running tmux sessions with BASE_NAME prefix
count_running_sessions() {
    tmux list-sessions -F "#{session_name}" 2>/dev/null | grep "^${BASE_NAME}_" | wc -l
}

# Maximum number of concurrent sessions
MAX_CONCURRENT=5

# Run all commands
for a in "${!run_commands[@]}"; do
    export run_command="${run_commands[$a]}"
    export run_name="${run_names[$a]}"
        
    session="${BASE_NAME}_${run_name}"
    logfile="${logdir}/${session}.log"

    # Wait until we have fewer than MAX_CONCURRENT sessions running
    while [ $(count_running_sessions) -ge $MAX_CONCURRENT ]; do
        echo "Waiting for sessions to finish... ($(count_running_sessions)/$MAX_CONCURRENT running)"
        sleep 10  # Check every 10 seconds
    done

    echo $session
    echo 'running command'
    echo $run_command
    echo 'log file:'
    echo $logfile
    echo "Starting session called ${session} with ($(count_running_sessions)/$MAX_CONCURRENT running)"

    # Start session
    if ! tmux new-session -d -s "$session" 2>/dev/null; then
        echo "ERROR: Failed to create session $session (may already exist)"
        continue
    fi

    # Send logging and python command (stderr and stdout via tee)
    tmux send-keys -t "$session" "
        exec > >(tee \"$logfile\") 2>&1;
        echo 'Logging started for ${run_name}';

        $run_command
        
        exit_code=\$?
        echo 'Command finished with exit code: '\$exit_code
        tmux kill-session -t $session
    " C-m
done

echo "All sessions submitted. Waiting for remaining sessions to finish..."
# Wait for all sessions to complete
while [ $(count_running_sessions) -gt 0 ]; do
    echo "Waiting for $(count_running_sessions) session(s) to finish..."
    sleep 10
done
echo "All sessions completed!"

