METHODS CODE

GNN training and Filter-1 fitting code. It imports modules from the original
project workspace (validations.*) that are not part of this deposit, so it does
not run here. verify_models.py reproduces the deposited GNN predictions and
Filter-1 scores from the released model files.

gnn_training/Model_Building.py       GNN architecture, data loading and HEC5 training.
gnn_training/finetune_efa_gnn.py     HEC5-only fine-tuning; checkpoint chosen by HEC6 MAE.
filter1_basin/basin_method.py        Filter-1 helper functions (descriptor table, mixture fit, evidence bins).
filter1_basin/fit_8input_basin.py    Eight-input Filter-1 fit and candidate scoring.
