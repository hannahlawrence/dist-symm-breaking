# What's in this repository
* configs: 
    * dataset
        * qm9_datset
    * model
        * mlp.yaml - not functional due to sizing for batch, do not use
        * molnet.yaml
        * transformer.yaml
    * training
        * default_training.yaml
    * config.yaml - specifies the default dataset, model, and training configs (yaml files) to use. these can be overriden from the command line, e.g. "model=molnet"
* datasets.py - code related to dataset classes
* models.py - contains model class definitions
* utils.py - contains utilities of all kinds
* training.py - contains train and eval scripts
* main.py - driver for processing configs, setting up datasets/model/optimizer, calling training code, and saving plots

# set up notes
You should set an environment variable DATA_DIR that points to the directory where your dataset is stored. It is assumed that it's stored in a folder given by the dataset's name (see code, this should be easy to tweak as needed, e.g. by adding a new field to the dataset configs). wandb logging is used by default, which will prompt logging in, but you can also turn it off via +training.use_wandb=False 

# Config notes
We will use config files to set up runs (see hydra documentation [here](https://hydra.cc/docs/tutorials/basic/your_first_app/simple_cli/)). 
The most important concepts are that there can be a hierarchical system of configs, which all get combined via hydra. For example, we will choose a different config for training, for the dataset, and for the model, which are all referenced in config.yaml. config.yaml describes the defaults, but they can be overridden from the command line. For example, consider changing the number of trianing epochs. Here, because this field already exists in the default, dataset.epochs=10. For something like save_dir that doesn't exist, you can use a plus sign: +save_dir='run_name'. If you want to do the fastest thing, use two pluses "++", which will make a new entry if it doesn't exist, or override it if it does: "++training.epochs=20"

# Example function calls

python main.py +save_dir='run_name' model=molnet ++training.epochs=20 ++training.use_print_every=5

python main.py +save_dir='run_name' ++dataset.task='regression'

# guide to adding a new dataset

There are several steps to adding a new dataset in the current repository's setup. You will first need to define your dataset class in datasets.py, and import it into main.py. It should have basic functionality: "__getitem__(self, idx)" should return a pair (datapoint, idx). Then, you need to update the function get_dataset in main.py, which will involve your new dataset class - but that's not all! You also need ot define the associated operators to canonicalize and label your data. The function "canonicalize_operator" takes as input data and idx, and outputs the canonicalized data. The function "label_operator" takes as input just a datapoint, and outputs its label. You can define these two functions in utils.py, and simply import them to main.py. As an example, you can look at ToyCircleDataset.

The next step is to add a model in models.py that can process your dataset. The class name of this model will be used in the config. 

Once this is implemented, you will need to make new configs for the dataset, the model, and potentially the training (all in the configs directory). 

** Todo: streamline the process for adding a new dataset so that it's not scattered across functions!


# Running Modelnet Experiment

## Task-independent metric

<pre>
DATA_DIR=...  python main.py dataset=modelnet_detection model=transformer_for_modelnet training=modelnet_training ++training.epochs=30 
</pre>

## Direct prediction task-dependent metric
<pre>
DATA_DIR=...  python main.py dataset=modelnet_task_direct model=mlp_for_rot_c training=modelnet_training ++training.epochs=300 
</pre>

## Task-dependent detection metric
<pre>
DATA_DIR=...  python main.py dataset=modelnet_task_detection model=mlp_for_rot_c_y training=modelnet_training ++model.++training.epochs=1200  
</pre>

## Classification Task
### Augmentation setting
<pre>
#Augmentation setting can be changed at augment_args in dataset config. 
DATA_DIR=...  python main.py dataset=modelnet_classification model=graphormer_modelnet training=modelnet_training ++training.epochs=300 ++training.batch_size=16
</pre>

### Equivariant setting 
<pre>
#Set augmentation of train, val and test to be False in dataset config. 
DATA_DIR=...  python main.py dataset=modelnetgraph_classification model=e3convnet_modelnet training=modelnet_training ++training.epochs=300 ++training.batch_size=16 ++training.learning_rate=1e-3
</pre>

### Group average setting 
<pre>
#Set augmentation of train, val and test to be False in dataset config. 
DATA_DIR=...  python main.py dataset=modelnet_classification model=graphormer_so3ave_modelnet training=modelnet_training ++training.epochs=300 ++training.batch_size=8 
</pre>

