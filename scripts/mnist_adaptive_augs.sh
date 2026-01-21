#!/usr/bin/bash

# Activate virtual environment
source /home/hanlaw/tmp2/.venv/bin/activate

export CUDA_VISIBLE_DEVICES=2

# Change to materials directory
cd /home/hanlaw/dist-symm-breaking/materials

# Set up configuration
export BASE_NAME="mnist_adaptive_augs"
export logdir="logs"
export checkpoint_path="/data/NFS/potato/hanlaw/checkpoints"

# Prefix for all save directories (set this to organize runs)
PREFIX="try3_"

# If PREFIX is set, it will be prepended to all save_dir names
# Example: if PREFIX="exp1_", then save_dir becomes "exp1_mnist_detection_..."

# Dry run option: set to "true" to print commands without executing them
DRY_RUN="false" #"${DRY_RUN:-false}"

# Classification-only mode: set to "true" to skip detection runs and only run classification
# Uses existing detection checkpoints with the same detection_save_dir names
# Useful for rerunning classification experiments with different parameters without retraining detection models
CLASSIFICATION_ONLY="true" #"${CLASSIFICATION_ONLY:-false}"

# Classification suffix: extra part added to classification save_dir names to avoid overwriting
# This suffix does NOT appear in detection checkpoint directories
# Example: if CLASSIFICATION_SUFFIX="_v2", then classification save_dir becomes "..._strategy_v2_e200"
# Useful for running multiple classification experiments with the same detection checkpoints
CLASSIFICATION_SUFFIX="_prob_thresh_0p5" #"${CLASSIFICATION_SUFFIX:-}"

# Create log directory if it doesn't exist
mkdir -p "$logdir"

# Function to count running tmux sessions with BASE_NAME prefix
count_running_sessions() {
    tmux list-sessions -F "#{session_name}" 2>/dev/null | grep "^${BASE_NAME}_" | wc -l
}

# Maximum number of concurrent sessions for classification runs
MAX_CONCURRENT=4

# Seeds (set to multiple values to loop over seeds)
SEEDS=("0" "1" "2" "3")

# Outer loop: subset sizes
SUBSET_SIZES=("1000") #("500" "1000") # "10000" "full")
SUBSET_SIZE_NAMES=("1k") #("500" "1k") # "10k" "full")

# Rotate classes configurations (Hydra list syntax: [value1,value2] without spaces)
ROTATE_CLASSES_VALUES=("[]" "[3,4,5]" "[6,7,8,9]" "[0,1,2,3,4,5,6,7,8,9]") #("[]" "[6,9]" "[3,4,5]" "[6,7,8,9]" "[0,1,2,3,4,5,6,7,8,9]")
ROTATE_CLASSES_NAMES=("none" "345" "6789" "all")

# Classification transform strategies
TRANSFORM_STRATEGIES=("try_all_then_sample" "regular_rotation" "no_augmentation") #"random_then_check" 
TRANSFORM_STRATEGY_NAMES=("try_all_then_sample" "regular_rotation" "no_augmentation") #"random_then_check

# Detection epochs
DETECTION_EPOCHS=150 #400
# Classification epochs
CLASSIFICATION_EPOCHS=150

# Loop over seeds
for seed in "${SEEDS[@]}"; do
    echo "##########################################"
    echo "Processing seed: ${seed}"
    echo "##########################################"
    
    # Loop over subset sizes (outer loop)
    for size_idx in "${!SUBSET_SIZES[@]}"; do
        subset_size="${SUBSET_SIZES[$size_idx]}"
        subset_name="${SUBSET_SIZE_NAMES[$size_idx]}"
        
        echo "=========================================="
        echo "Processing subset size: ${subset_name}"
        echo "=========================================="
        
        # Loop over rotate_classes configurations
        for rot_idx in "${!ROTATE_CLASSES_VALUES[@]}"; do
            rotate_classes="${ROTATE_CLASSES_VALUES[$rot_idx]}"
            rotate_name="${ROTATE_CLASSES_NAMES[$rot_idx]}"
            
            echo "----------------------------------------"
            echo "Processing rotate_classes: ${rotate_classes}"
            echo "----------------------------------------"
            
            # Build subset size argument
            if [ "$subset_size" == "full" ]; then
                subset_arg="++dataset.split_args.use_full_dataset=True"
            else
                subset_arg="++dataset.split_args.subset_size=${subset_size} ++dataset.split_args.use_full_dataset=False"
            fi
            
            # Build detection save_dir
            detection_save_dir="${PREFIX}mnist_detection_seed_${seed}_subset_${subset_name}_rotate_${rotate_name}_e${DETECTION_EPOCHS}"
            
            # Run detection and wait for completion (skip if CLASSIFICATION_ONLY is true)
            if [ "$CLASSIFICATION_ONLY" = "true" ]; then
                echo "SKIPPING detection run (CLASSIFICATION_ONLY=true)"
                echo "Using existing detection checkpoint: ${detection_save_dir}"
                detection_exit_code=0
            else
                # Build detection command
                detection_cmd="python /home/hanlaw/dist-symm-breaking/materials/main.py --config-name=mnist_detection"
                detection_cmd="${detection_cmd} ++save_dir=${detection_save_dir}"
                detection_cmd="${detection_cmd} ++training.epochs=${DETECTION_EPOCHS}"
                detection_cmd="${detection_cmd} ++training.training_seed=${seed}"
                detection_cmd="${detection_cmd} ++training.split_seed=${seed}"
                detection_cmd="${detection_cmd} ${subset_arg}"
                detection_cmd="${detection_cmd} ++dataset.mnist_args.rotate_classes=${rotate_classes}"
                detection_cmd="${detection_cmd} model=mlp_for_mnist_small"
                
                if [ "$DRY_RUN" = "true" ]; then
                    echo "[DRY RUN] Would run detection: ${detection_cmd}"
                    # Simulate successful detection for dry run
                    detection_exit_code=0
                else
                    echo "Running detection: ${detection_cmd}"
                    eval $detection_cmd
                    detection_exit_code=$?
                    
                    if [ $detection_exit_code -ne 0 ]; then
                        echo "ERROR: Detection run failed with exit code ${detection_exit_code}"
                        echo "Skipping classification runs for this configuration"
                        continue
                    fi
                fi
            fi
            
            # Construct model path from detection run
            if [ "$DRY_RUN" = "true" ]; then
                # For dry run, use a placeholder path
                model_path="${checkpoint_path}/results/${detection_save_dir}/model.pt"
                echo "[DRY RUN] Would use model path: ${model_path}"
                echo "[DRY RUN] Starting classification runs..."
            else
                # Hydra may change working directory, so search for the model file
                # The model should be in results/ directory (either in current dir or in Hydra outputs)
                model_path=""
                
                if [ "$CLASSIFICATION_ONLY" = "true" ]; then
                    echo "Looking for existing detection model checkpoint: ${detection_save_dir}"
                fi
                
                # First try the standard location (if we're still in materials directory)
                if [ -f "${checkpoint_path}/results/${detection_save_dir}/model.pt" ] || [ -L "${checkpoint_path}/results/${detection_save_dir}/model.pt" ]; then
                    model_path="${checkpoint_path}/results/${detection_save_dir}/model.pt"
                else
                    # Search for it (Hydra might have created it in outputs directory)
                    found_path=$(find . -path "${checkpoint_path}/results/${detection_save_dir}/model.pt" \( -type f -o -type l \) 2>/dev/null | head -1)
                    if [ -n "$found_path" ]; then
                        model_path="$found_path"
                    else
                        echo "ERROR: Model checkpoint not found for ${detection_save_dir}"
                        if [ "$CLASSIFICATION_ONLY" = "true" ]; then
                            echo "In CLASSIFICATION_ONLY mode, but detection checkpoint does not exist."
                            echo "Please run detection first or check the detection_save_dir name."
                        fi
                        echo "Skipping classification runs for this configuration"
                        continue
                    fi
                fi
                
                # Convert to absolute path for use in commands
                model_path=$(cd "$(dirname "$model_path")" && pwd)/$(basename "$model_path")
                
                if [ "$CLASSIFICATION_ONLY" = "true" ]; then
                    echo "Found existing detection model at: ${model_path}"
                else
                    echo "Detection completed. Model saved at: ${model_path}"
                fi
                echo "Starting classification runs..."
            fi
            
            # Build classification commands
            classification_commands=()
            classification_names=()
            
            for strat_idx in "${!TRANSFORM_STRATEGIES[@]}"; do
                strategy="${TRANSFORM_STRATEGIES[$strat_idx]}"
                strategy_name="${TRANSFORM_STRATEGY_NAMES[$strat_idx]}"
                
                # Add CLASSIFICATION_SUFFIX to classification save_dir (not to detection save_dir)
                classification_save_dir="${PREFIX}mnist_classification_seed_${seed}_subset_${subset_name}_rotate_${rotate_name}_${strategy_name}${CLASSIFICATION_SUFFIX}_e${CLASSIFICATION_EPOCHS}"
                
                if [ "$strategy" == "no_augmentation" ]; then
                    classification_cmd="python /home/hanlaw/dist-symm-breaking/materials/main.py --config-name=mnist_classification"
                    classification_cmd="${classification_cmd} ++save_dir=${classification_save_dir}"
                    classification_cmd="${classification_cmd} ++training.epochs=${CLASSIFICATION_EPOCHS}"
                    classification_cmd="${classification_cmd} ++training.training_seed=${seed}"
                    classification_cmd="${classification_cmd} ++training.split_seed=${seed}"
                    classification_cmd="${classification_cmd} ${subset_arg}"
                    classification_cmd="${classification_cmd} ++dataset.mnist_args.rotate_classes=${rotate_classes}"
                    classification_cmd="${classification_cmd} ++dataset.augment_args.do_augment=False"
                elif [ "$strategy" == "regular_rotation" ]; then
                    classification_cmd="python /home/hanlaw/dist-symm-breaking/materials/main.py --config-name=mnist_classification"
                    classification_cmd="${classification_cmd} ++save_dir=${classification_save_dir}"
                    classification_cmd="${classification_cmd} ++training.epochs=${CLASSIFICATION_EPOCHS}"
                    classification_cmd="${classification_cmd} ++training.training_seed=${seed}"
                    classification_cmd="${classification_cmd} ++training.split_seed=${seed}"
                    classification_cmd="${classification_cmd} ${subset_arg}"
                    classification_cmd="${classification_cmd} ++dataset.mnist_args.rotate_classes=${rotate_classes}"
                    classification_cmd="${classification_cmd} ++dataset.augment_args.do_augment=True"
                    classification_cmd="${classification_cmd} ++dataset.augment_args.transform=1.0"
                    classification_cmd="${classification_cmd} ++dataset.augment_args.transform_method_args.method='rotate'"
                    classification_cmd="${classification_cmd} ++dataset.augment_args.transform_method_args.classifier_path='${model_path}'"
                else
                    classification_cmd="python /home/hanlaw/dist-symm-breaking/materials/main.py --config-name=mnist_classification"
                    classification_cmd="${classification_cmd} ++save_dir=${classification_save_dir}"
                    classification_cmd="${classification_cmd} ++training.epochs=${CLASSIFICATION_EPOCHS}"
                    classification_cmd="${classification_cmd} ++training.training_seed=${seed}"
                    classification_cmd="${classification_cmd} ++training.split_seed=${seed}"
                    classification_cmd="${classification_cmd} ${subset_arg}"
                    classification_cmd="${classification_cmd} ++dataset.mnist_args.rotate_classes=${rotate_classes}"
                    classification_cmd="${classification_cmd} ++dataset.augment_args.do_augment=True"
                    classification_cmd="${classification_cmd} ++dataset.augment_args.transform=1.0"
                    classification_cmd="${classification_cmd} ++dataset.augment_args.transform_method_args.method='rotate_selectively'"
                    classification_cmd="${classification_cmd} ++dataset.augment_args.transform_method_args.rotation_selection_strategy='${strategy}'"
                    classification_cmd="${classification_cmd} ++dataset.augment_args.transform_method_args.classifier_path='${model_path}'"
                    classification_cmd="${classification_cmd} ++dataset.augment_args.transform_method_args.probability_threshold=0.5"
                fi
                
                classification_commands+=("$classification_cmd")
                classification_names+=("seed${seed}_${subset_name}_rot${rotate_name}_${strategy_name}")
            done
            
            if [ "$DRY_RUN" = "true" ]; then
                for cmd_idx in "${!classification_commands[@]}"; do
                    classification_cmd="${classification_commands[$cmd_idx]}"
                    classification_name="${classification_names[$cmd_idx]}"
                    session="${BASE_NAME}_${classification_name}"
                    logfile="${logdir}/${session}.log"
                    
                    echo "[DRY RUN] Would start classification session: ${session}"
                    echo "[DRY RUN] Command: ${classification_cmd}"
                    echo "[DRY RUN] Log file: ${logfile}"
                    echo ""
                done
            else
                for cmd_idx in "${!classification_commands[@]}"; do
                    classification_cmd="${classification_commands[$cmd_idx]}"
                    classification_name="${classification_names[$cmd_idx]}"
                    
                    session="${BASE_NAME}_${classification_name}"
                    logfile="${logdir}/${session}.log"
                    
                    while [ $(count_running_sessions) -ge $MAX_CONCURRENT ]; do
                        echo "Waiting for sessions to finish... ($(count_running_sessions)/$MAX_CONCURRENT running)"
                        sleep 10
                    done
                    
                    echo "Starting classification session: ${session}"
                    echo "Command: ${classification_cmd}"
                    echo "Log file: ${logfile}"
                    
                    if ! tmux new-session -d -s "$session" 2>/dev/null; then
                        echo "ERROR: Failed to create session $session (may already exist)"
                        continue
                    fi
                    
                    tmux send-keys -t "$session" "
                        exec > >(tee \"$logfile\") 2>&1;
                        echo 'Logging started for ${classification_name}';
                        
                        $classification_cmd
                        
                        exit_code=\$?
                        echo 'Command finished with exit code: '\$exit_code
                        tmux kill-session -t $session
                    " C-m
                done
            fi
    done
    
    # Wait for all classification sessions for this subset size to complete
    if [ "$DRY_RUN" != "true" ]; then
        echo "Waiting for all classification runs for subset ${subset_name} to finish..."
        while [ $(count_running_sessions) -gt 0 ]; do
            echo "Waiting for $(count_running_sessions) session(s) to finish..."
            sleep 10
        done
        echo "All classification runs for subset ${subset_name} completed!"
    else
        echo "[DRY RUN] Would wait for all classification runs for subset ${subset_name} to finish..."
    fi
done
done

echo "=========================================="
echo "All experiments completed!"
echo "=========================================="
