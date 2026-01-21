#!/usr/bin/sh

source /home/hanlaw/tmp/.venv/bin/activate

python main.py pvalue.compute_pvalue=True training.epochs=30 +save_dir="qm9_p_1000_10_classifier_e30" pvalue=pvalue_1000 pvalue.method='classifier'

python main.py pvalue.compute_pvalue=True training.epochs=30 +save_dir="qm9_p_10000_5_classifier_e30" pvalue=pvalue_10000 pvalue.method='classifier'

python main.py pvalue.compute_pvalue=True training.epochs=30 +save_dir="qm9_p_1000_10_chamfer" pvalue=pvalue_1000 pvalue.method='mmd_chamfer'

python main.py pvalue.compute_pvalue=True training.epochs=30 +save_dir="qm9_p_10000_5_chamfer" pvalue=pvalue_10000 pvalue.method='mmd_chamfer'
