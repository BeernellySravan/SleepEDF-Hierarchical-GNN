#  Hierarchical Graph-Based GCN Model for Sleep Stage Classification
### A TensorFlow 1.x + GraphSAGE Implementation on Sleep-EDF EEG Data  



##  Project Overview

This repository contains an **ongoing research project** where Sleep-EDF EEG data is converted into **graph structures**, and a **Graph Neural Network (GNN)** is trained to classify sleep stages.

The model is based on:
- **GraphSAGE architecture**
- **Self-Attention–based hierarchical graph features**
- **GELU activation**
- **Tsallis entropy-based Mutual Information (MI)** for graph pruning
- **TensorFlow 1.x** (compat.v1 mode)

This work is being prepared for **CODS-COMAD 2024/2025** submission.



##  Features (Current & Upcoming)

###  Completed
- Custom TensorFlow 1.x GraphSAGE model (`layers.py`, `sage.py`)
- EEG → Graph conversion (`convert_sleepedf_to_graphs.py`)
- MI/Tsallis entropy based feature pruning
- Training loop with:
  - Early stopping  
  - Learning rate decay  
  - Checkpoint saving  
- One-fold training script (`one_fold.py`)
- Dataset split utilities (`create_folds.py`)
- Feature initializations (`inits.py`)
- Data loader for Sleep-EDF graphs (`load_data.py`)

###  In Progress
- Improving graph construction pipeline  
- Adding more hierarchical layers  
- Boosting accuracy to **80%+**  
- Hyperparameter tuning  
- Adding experiment logs & visualizations  
- Finalizing results for publication   


# SAGE
A tensorflow implementation of self attentive graph embedding (SAGE) in Semi-Supervised Graph Classification: A Hierarchical Graph Perspective (WWW 2019) 
<p align="center">
  <img width="800" src="sage.JPG">
</p>
<p align="justify">

Details can be found in the paper:
> Semi-Supervised Graph Classification: A Hierarchical Graph Perspective.
> Jia Li, Yu Rong, Hong Cheng, Helen Meng, Wenbing Huang, Junzhou Huang.
> WWW, 2019.
> [[Paper]](https://arxiv.org/pdf/1904.05003.pdf)

# Requirements
```
python            2.7.15
tensorflow        1.90
numpy             1.15.0
networkx          2.1
scipy             1.1.0
sklearn           0.19.1
```
# Dataset
proteins

# Model options
```
  --epochs                      INT     Number of epochs.                  Default is 17.
  --weight-decay                FLOAT   Weight decay of Adam.              Defatul is 5*10^-4.
  --gamma                       FLOAT   Regularization parameter.          Default is 0.19.
  --learning-rate               FLOAT   Adam learning rate.                Default is 0.01.
 ```

# Example
use pretrained model
```
python train.py
```
train from scratch

```
python train.py --train True
```
# Result
The average accuracy for the pretrained model is 0.80328 for proteins.
