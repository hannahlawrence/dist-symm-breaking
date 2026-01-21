# dsb - Distributional Symmetry Breaking

A library for measuring and analyzing distributional symmetry breaking in machine learning models.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Repository Structure

```
dist-symm-breaking/
├── src/dsb/              # Main Python package (pip installable)
│   ├── datasets.py       # Dataset classes and registry
│   ├── models.py         # Model architectures
│   ├── train.py          # Training and evaluation
│   ├── utils.py          # Utility functions
│   ├── baselines.py      # Baseline methods
│   └── configs/          # Hydra configuration files
├── scripts/              # Entry points for running experiments
│   ├── main.py           # Main CLI entry point
│   └── test_readme_commands.py  # Automated testing
├── analysis/             # Analysis and visualization scripts
├── notebooks/            # Jupyter notebooks for exploration
├── ridge_regression/     # Theoretical visualizations (see below)
└── crystal-text-llm/     # Modified LLM for crystal experiments (see below)
```

### Additional Directories

**`ridge_regression/`**: Contains scripts for visualizing the theoretical concepts from the paper. These are standalone visualizations of the ridge regression analysis and are not part of the core method.

**`crystal-text-llm/`**: A minimal modification of [facebook/crystal-text-llm](https://github.com/facebookresearch/crystal-text-llm) used for one specific experiment in the paper. This is not part of the main DSB method—it's included only to reproduce that particular experiment.

## Installation

```bash
# From the repository root directory
pip install -e .

# Or with uv
uv pip install -e .
```

This installs the `dsb` package, allowing you to import it from anywhere:

```python
from dsb import DATASET_REGISTRY, train_model
from dsb.datasets import MetaAugmentedDataset
from dsb.models import MoleculeNet
```

## Quick Start

### Prerequisites

Set the `DATA_DIR` environment variable to point to your data directory:

```bash
export DATA_DIR=/path/to/your/data
```

Datasets are expected in subdirectories named after the dataset (e.g., `$DATA_DIR/mnist/`). Wandb logging is enabled by default but can be disabled with `++training.use_wandb=False`.

### Running Experiments

After installation, run experiments from the `scripts/` directory:

```bash
cd scripts

# Basic vanilla command - MNIST classification with default settings
python main.py --config-name=mnist_classification ++training.use_wandb=False ++save_dir=test_run

# Swiss Roll classification
python main.py --config-name=swiss_roll_classification ++save_dir=test_run

# QM9 regression with e3nn model
python main.py --config-name=qm9_regression model=e3convnet ++save_dir=test_run
```

### More Examples

```bash
# MNIST digit classification (simplest example)
python main.py --config-name=mnist_classification ++training.epochs=10 ++training.use_wandb=False ++save_dir=mnist_test

# Swiss Roll binary classification
python main.py --config-name=swiss_roll_classification ++training.epochs=50 ++training.use_wandb=False ++save_dir=swissroll_test

# Detection metric on MNIST
python main.py --config-name=mnist_detection ++training.epochs=10 ++training.use_wandb=False ++save_dir=mnist_detect_test
```

## Configuration

We use [Hydra](https://hydra.cc/docs/tutorials/basic/your_first_app/simple_cli/) for configuration management. Configs are hierarchical and combined at runtime.

Key syntax:
- `++field=value` — Override an existing field or create if missing
- `+field=value` — Add a new field (errors if it exists)
- `model=e3convnet` — Select a config file from `configs/model/`

Example:
```bash
python main.py +save_dir='run_name' model=molnet ++training.epochs=20
```

## Testing

A test script automatically extracts and runs all `python main.py` commands from this README:

```bash
# Dry run - see what commands would be executed
python scripts/test_readme_commands.py --dry-run

# Run all tests (1 epoch each, wandb disabled)
python scripts/test_readme_commands.py

# Test specific datasets
python scripts/test_readme_commands.py --datasets mnist swiss_roll

# Stop on first failure (useful for debugging)
python scripts/test_readme_commands.py --stop-on-failure --keep-failed
```

**Cleanup options** (to avoid accumulating test outputs):
```bash
# Recommended: keep outputs only for failed tests (for debugging)
python scripts/test_readme_commands.py --keep-failed

# Keep only log files, remove model checkpoints
python scripts/test_readme_commands.py --keep-logs

# Remove all outputs after tests complete
python scripts/test_readme_commands.py --cleanup
```

## Adding a New Dataset

1. Define your dataset class in `datasets.py` with `__getitem__(self, idx)` returning `(datapoint, idx)`

2. Update `get_dataset` in `main.py` to handle your new dataset

3. Define these operators in `utils.py`:
   - `canonicalize_operator(data, idx)` → canonicalized data
   - `label_operator(datapoint)` → label
   - `transform_operator(datapoint)` → transformed data (for invariance/equivariance)

4. Add a model in `models.py` that can process your dataset

5. For task-dependent metrics, add:
   - A model that outputs canonicalization c(x)
   - A binary classifier for pairs (c(x), y)
   - A prediction model from c(x) to y

6. Create configs in `configs/` for dataset, model, and training

See `ToyCircleDataset` for a simple example.

---

# Reproducing Paper Experiments

## Swiss Roll

### Ordinary prediction task (binary classification)

Note that the train- and test-time augmentations can be toggled on or off, as shown below.

```python main.py --config-name=swiss_roll_classification ++dataset.prob=1.0 ++dataset.augment_args.do_augment=True ++dataset.augment_args.transform=1.0 ++dataset.augment_args.train=True ++dataset.augment_args.val=False ++dataset.augment_args.test=False ++save_dir=ignore```

### Task-Independent Detection Metric

```python main.py --config-name=swiss_roll_detection ++dataset.prob=1.0 ++dataset.augment_args.do_augment=False ++save_dir=ignore```

### Task-Dependent Detection Metric

```python main.py --config-name=swiss_roll_task_detection ++dataset.prob=1.0 ++dataset.augment_args.do_augment=False ++save_dir=ignore```

### Task-Dependent Prediction Metric

```python main.py --config-name=swiss_roll_task_direct ++dataset.prob=1.0 ++dataset.augment_args.do_augment=False ++dataset.task_dependent_args.c_args.learned=True ++save_dir=ignore```

## MNIST

### Ordinary prediction task (classification)
As before, one can turn augmentation on/off in the same way.
```python main.py --config-name=mnist_classification ++save_dir=ignore```

To run the group averaged model, use the config ```mnist_classification_c4_av```.

### Task-Independent Detection Metric

```python main.py --config-name=mnist_detection  ++dataset.augment_args.do_augment=False ++save_dir=ignore```

### Task-Dependent Detection Metric

```python main.py --config-name=mnist_task_detection ++dataset.augment_args.do_augment=False ++save_dir=ignore```

### Task-Dependent Prediction Metric

```python main.py --config-name=mnist_task_direct ++dataset.augment_args.do_augment=False ++dataset.task_dependent_args.c_args.learned=True ++save_dir=ignore```

## QM9

### Ordinary prediction task (regression)

Note that the model can be changed, as shown below. Using the qm9_atomic dataset, we are using the standard Anderson splits (i.e. from Cormorant, which were subsequently used by EDM and its follow-ups). The property to predict can be changed by setting dataset.target, as shown below.

```python main.py --config-name=qm9_regression model=e3convnet ++dataset.augment_args.do_augment=True ++dataset.augment_args.transform=1.0 ++dataset.augment_args.train=True ++dataset.augment_args.val=False ++dataset.augment_args.test=False ++dataset.name='qm9_atomic' ++dataset.split_args.split_type='anderson' ++dataset.target='U0' ++save_dir=ignore```

To run the e3nn model, add ```model=e3convnet```. To run the so3 group averaged model, change the config name to ```qm9_regression_so3_ave```.

### Task-Independent Detection Metric

```python main.py --config-name=qm9_detection model=transformer ++dataset.augment_args.do_augment=False ++save_dir=ignore```

### Task-Independent Canonicalization Metric: Predict g from gx

Note that we use the ordinary QM9 dataset from torch geometric for this experiment.
```python main.py --config-name=qm9_predict_g model=transformer ++dataset.augment_args.do_augment=False ++save_dir=ignore ++dataset.split_args.split_type=ignore```

### Task-Dependent Detection Metric

```python main.py --config-name=qm9_task_detection ++dataset.augment_args.do_augment=False ++save_dir=ignore```

### Task-Dependent Prediction Metric

```python main.py --config-name=qm9_task_direct ++dataset.augment_args.do_augment=False ++dataset.task_dependent_args.c_args.learned=True ++save_dir=ignore```

## Local QM9

### Task-Independent Detection Metric

```python main.py --config-name=local_qm9_detection model=transformer ++dataset.augment_args.do_augment=False ++save_dir=ignore```

### Task-Independent Canonicalization Metric: Predict g from gx

```python main.py --config-name=local_qm9_predict_g model=transformer ++dataset.augment_args.do_augment=False ++save_dir=ignore```

## QM7b Response Properties

Data is based on the QM7b dataset, taken from [this paper](https://www.nature.com/articles/s41597-019-0157-8) that calculated response properties at varying levels of DFT accuracy. Data can be downloaded from https://archive.materialscloud.org/record/2019.0002/v3 (CCSD_daDZ.tar.gz). Untar the resulting .xyz files into `$DATA_DIR/qm7/`.

### Regression
```python main.py --config-name=qm7_regression ++training.use_wandb=True model=graphormer ++training.epochs=500 +save_dir=ignore ```

Note: For e3convnet, use the config `model/e3convnet_qm7`. Change `irreps_out` depending on whether you're predicting a scalar or higher-order property. For the group averaged model, use `--config-name=qm7_regression_so3_ave` and set `model_args.output_is_vector: False` for scalar outputs.

### Task-Independent Detection Metric
```python main.py --config-name=qm7_detection ++save_dir=ignore```

### Task-Dependent Detection Metric
```python main.py --config-name=qm7_task_detection ++save_dir=ignore```

## ModelNet40

### Task-independent metric

<pre>
DATA_DIR=...  python main.py dataset=modelnet_detection model=transformer_for_modelnet training=modelnet_training ++training.epochs=30
</pre>

### Direct prediction task-dependent metric
<pre>
DATA_DIR=...  python main.py dataset=modelnet_task_direct model=mlp_for_rot_c training=modelnet_training ++training.epochs=300
</pre>

### Task-dependent detection metric
<pre>
DATA_DIR=...  python main.py dataset=modelnet_task_detection model=mlp_for_rot_c_y training=modelnet_training ++model.++training.epochs=1200
</pre>

### Classification Task
<pre>
#Augmentation setting can be changed at augment_args in dataset config.
DATA_DIR=...  python main.py dataset=modelnet_classification model=transformer_for_modelnet training=modelnet_training ++model.hidden_dim=256 ++model.num_heads=8  ++model.num_layers=6   ++training.epochs=300 ++training.batch_size=128
</pre>

## MD17

At the moment, we have only implemented the task-independent metric for this dataset. The molecule is specified with `dataset.mol_name`.

### Task-Independent Detection Metric
```python main.py --config-name=md17_detection ++save_dir=ignore```

## OC20

At the moment, we have only implemented the task-independent metric for this dataset. The catalyst or adsorbate can be filtered with `dataset.filter_mol`.

### Task-Independent Detection Metric
```python main.py --config-name=oc20_detection ++save_dir=ignore```
