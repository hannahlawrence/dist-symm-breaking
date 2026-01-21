#!/bin/bash

# List of molecule names to run
molecules=(
    "revised benzene"
    "revised uracil"
    "revised naphthalene"
    "revised aspirin"
    "revised salicylic acid"
    "revised malonaldehyde"
    "revised ethanol"
    "revised toluene"
    "revised paracetamol"
    "revised azobenzene"
)

# Path to your Python script
script_name="run_md17_rotation.py"

# Iterate over each molecule name
for molecule in "${molecules[@]}"; do
    echo "Running script for molecule: $molecule"
    python $script_name --dataset "$molecule"
    echo "Finished processing molecule: $molecule"
    echo "--------------------------------------"
done

echo "All molecules have been processed."
