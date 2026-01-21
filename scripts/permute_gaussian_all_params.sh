#!/usr/bin/bash

# Activate virtual environment
source /home/hanlaw/tmp2/.venv/bin/activate

export CUDA_VISIBLE_DEVICES=2

# Set up configuration
export BASE_NAME="permute_gaussian_detection_all_params"
export logdir="logs"
export N=100  # Dimension parameter from ridge regression
export DATA_DIR="/data/NFS/potato/hanlaw"

# Parameters: t varies from 00 to 99
T_VALUES=($(seq -f "%04g" 0 3 98))

# Build arrays of run commands and names
run_commands=()
run_names=()

# Loop through all t values
for t in "${T_VALUES[@]}"; do
    # Format save_dir
    save_dir="permute_gaussian_t_${t}_N_${N}_try1"
    
    # Format run_name (for tmux session, use shorter format)
    run_name="t${t}"
    
    # Build cov_file path (4-digit format for the file)
    cov_file="${DATA_DIR}/ridge_regression_params_N_${N}/params_t_${t}.pkl"
    
    # Build command
    cmd="python /home/hanlaw/dist-symm-breaking/materials/main.py --config-name=gaussian_detection ++dataset.augment_args.transform_method_args.method=permute ++training.epochs=20"
    cmd="${cmd} ++save_dir=${save_dir}"
    cmd="${cmd} ++dataset.cov_file='${cov_file}'"
    
    run_commands+=("$cmd")
    run_names+=("$run_name")
done

# Create log directory if it doesn't exist
mkdir -p "$logdir"

# Function to count running tmux sessions with BASE_NAME prefix
count_running_sessions() {
    tmux list-sessions -F "#{session_name}" 2>/dev/null | grep "^${BASE_NAME}_" | wc -l
}

# Maximum number of concurrent sessions
MAX_CONCURRENT=4 #20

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

