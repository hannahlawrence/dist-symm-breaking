# dist-symm-breaking
Testing metrics for distributional symmetry-breaking and their correlation with the impact of equivariant models.

# guide to adding a new dataset

There are several steps to adding a new dataset in the current repository's setup. You will first need to define your dataset class in datasets.py, and import it into main.py. It should have basic functionality: "__getitem__(self, idx)" should return a pair (datapoint, idx). Then, you need to update the function get_dataset in main.py, which will involve your new dataset class - but that's not all! You also need ot define the associated operators to canonicalize and label your data. The function "canonicalize_operator" takes as input data and idx, and outputs the canonicalized data. The function "label_operator" takes as input just a datapoint, and outputs its label. You can define these two functions in utils.py, and simply import them to main.py. As an example, you can look at ToyCircleDataset.


** Todo: streamline the process for adding a new dataset so that it's not scattered across functions!