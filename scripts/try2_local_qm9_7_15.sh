#!/usr/bin/bash

# Activate virtual environment
source /home/hanlaw/tmp2/.venv/bin/activate

export CUDA_VISIBLE_DEVICES=2
# Set up configuration
export epochs=200
export basename="qm9_7_16_try_5_atomic_e${epochs}" 
export logdir="logs"

# Define augmentation settings as variables
export no_augment="++dataset.augment_args.do_augment=False"
export canonicalized="++dataset.augment_args.do_augment=True ++dataset.augment_args.val=True ++dataset.augment_args.test=True ++dataset.augment_args.canonicalize=1.0"
export rotated="++dataset.augment_args.do_augment=True ++dataset.augment_args.val=True ++dataset.augment_args.test=True ++dataset.augment_args.transform=1.0 "

# Define save_dir suffixes as variables
export suffix_no_aug="_no_aug"
export suffix_canonicalized="_canonicalized"
export suffix_rotated="_rotated"

# Define scopes and their prefixes
declare -A scope_prefixes
scope_prefixes["local"]="local"
scope_prefixes["global"]=""

# Define tasks and their config name patterns
declare -A task_config_patterns
task_config_patterns["detection"]="qm9_detection"
task_config_patterns["predict_g"]="qm9_predict_g"

# Define augmentation settings and their suffixes
declare -A aug_settings
aug_settings["no_aug"]="$no_augment"
aug_settings["canonicalized"]="$canonicalized"
aug_settings["rotated"]="$rotated"

declare -A aug_suffixes
aug_suffixes["no_aug"]="$suffix_no_aug"
aug_suffixes["canonicalized"]="$suffix_canonicalized"
aug_suffixes["rotated"]="$suffix_rotated"

# Build run_commands and run_names arrays using nested loops
run_commands=()
run_names=()

# Add justprint variable (set to 0 or 1)
justprint=0  # set to 1 to only print commands, 0 to run them

for scope in "${!scope_prefixes[@]}"; do
    for task in "${!task_config_patterns[@]}"; do
        for aug_type in "${!aug_settings[@]}"; do
            scope_prefix="${scope_prefixes[$scope]}"
            task_pattern="${task_config_patterns[$task]}"
            aug_args="${aug_settings[$aug_type]}"
            aug_suffix="${aug_suffixes[$aug_type]}"
            
            # Build config name based on scope
            if [ "$scope" = "local" ]; then
                config_name="local_${task_pattern}"
            else
                config_name="${task_pattern}"
            fi
            
            # Build save_dir with scope prefix
            save_dir_prefix="${scope_prefix}${basename}"
            if [ "$scope" = "global" ]; then
                save_dir_prefix="${basename}"
            fi
            
            command="python main.py --config-name=$config_name model=transformer $aug_args ++training.epochs=${epochs} ++dataset.split_args.split_type=ignorethis ++save_dir=${save_dir_prefix}_${task}${aug_suffix}"
            run_name="${scope}_${task}_${aug_type}"
            
            run_commands+=("$command")
            run_names+=("$run_name")
        done
    done
done

echo "run_commands:"
for cmd in "${run_commands[@]}"; do
    echo "$cmd"
done

echo ""
echo "run_names:"
for name in "${run_names[@]}"; do
    echo "$name"
done

# If justprint is set, exit after printing
if [ "$justprint" -eq 1 ]; then
    echo "justprint is set: not running any commands."
    exit 0
fi

# Create log directory if it doesn't exist
mkdir -p "$logdir"

for a in "${!run_commands[@]}"; do
    export run_command="${run_commands[$a]}"
    export run_name="${run_names[$a]}"
        
    session="${basename}_${run_name}"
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
        echo 'Logging started for $run_name';

        $run_command ;
        
        tmux kill-session -t $session
    " C-m
done 