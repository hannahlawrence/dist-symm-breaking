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
