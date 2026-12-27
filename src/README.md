# Weight Space Learning with Graph Neural Networks (Small CNN Zoo)

A PyTorch and PyTorch Geometric (PyG) implementation of a **Graph Metanetwork** that predicts the test accuracy of trained Convolutional Neural Networks directly from their raw weights and biases—without requiring access to the underlying image dataset.

## Overview

In **Weight Space Learning (WSL)**, neural network parameters are treated as a structured data modality. Because permuting neurons or convolutional filters within a hidden layer leaves a network's function unchanged, standard MLPs struggle with weight-space symmetries. 

This project converts each 3-layer CNN (4,970 parameters) from the **Google Research Small CNN Zoo (MNIST subset)** into a **59-node computational graph** and trains an Edge-Conditioned Graph Neural Network (`NNConv`) to predict test accuracy and rank unseen models.

---

## Project Structure

gnnaplied/
├── data/
│   └── mnist/
│       ├── weights.npy          # ~5.3 GB flattened CNN checkpoints (loaded via mmap)
│       ├── metrics.csv          # Ground-truth test accuracy & training step metadata
│       └── layout.csv           # Exact parameter slice indices and tensor shapes
├── src/
│   ├── __init__.py
│   ├── dataset.py               # Low-RAM mmap Dataset & Weight-to-Graph converter
│   ├── model.py                 # Edge-Conditioned GNN (NNConv) architecture
│   └── train.py                 # Training loop, MSE loss & Kendall's Tau evaluation
├── checkpoints/
│   └── best_gnn.pt              # Saved weights of the best-performing GNN model
└── README.md

---

## Graph Representation & Architecture

### 1. Weight-to-Graph Mapping (`src/dataset.py`)
Each CNN in the Small CNN Zoo follows a fixed 3-layer convolutional architecture (`1 -> 16 -> 16 -> 16 -> 10` logits). Using `layout.csv` to preserve exact spatial kernel ordering (`(3, 3, in_ch, out_ch)` transposed to `(in_ch, out_ch, 3, 3)`), each network is represented as:
* **Nodes (59 total):** `1` input channel + `16` Conv1 filters + `16` Conv2 filters + `16` Conv3 filters + `10` output logits.
  * **Node Features (`6D`):** `[neuron_bias (1D), layer_one_hot (5D)]`.
* **Edges (688 total):** Directed connections between consecutive layers.
  * **Edge Features (`9D`):** Flattened 3x3 convolutional filter weights (with dense layer weights zero-padded from `1D` to `9D`).
* **Leakage-Free Splitting:** Filtered strictly to final training checkpoints (`step == max_step`) so checkpoints from the same CNN never leak across the 80/20 train/validation split.

### 2. Model Architecture (`src/model.py`)
* **Node Encoder:** Linear projection from `6D` node features to `64D` hidden embeddings.
* **Message Passing:** 3 layers of `NNConv` (Edge-Conditioned Convolution), where small MLPs dynamically generate message transformation matrices from each edge's 3x3 filter weights.
* **Readout Head:** Concatenated `global_mean_pool` and `global_max_pool` (preserving permutation invariance across channels) followed by a 2-layer MLP with `Sigmoid` activation to predict bounded test accuracy `[0, 1]`.

---

## Hardware & Memory Optimization

Designed to run smoothly on consumer hardware (**6GB VRAM / 6GB free system RAM**):
* **Disk Memory Mapping (`np.load(..., mmap_mode='r')`):** Streams individual 20 KB weight vectors on demand instead of loading the entire 5.3 GB array into system RAM.
* **Single-Process DataLoader (`num_workers=0`):** Prevents memory-mapped page duplication on Windows.

---

## Setup & Usage

### 1. Environment Installation
    conda create -n wspgnn python=3.11 -y
    conda activate wspgnn

    # Install PyTorch with CUDA support
    pip install torch torchvision --index-url https://pytorch.org

    # Install PyTorch Geometric and scientific utilities
    pip install torch_geometric numpy pandas scipy scikit-learn

### 2. Dataset Preparation
1. Obtain the MNIST subset (`weights.npy`, `metrics.csv`, and `layout.csv`) from the Google Research `dnn_predict_accuracy` repository:
   https://github.com
2. Place all three files directly inside `data/mnist/`.

### 3. Training & Evaluation
Run the training script from the project root directory:

    python -m src.train

The model optimizes **Mean Squared Error (MSE)** on test accuracy and evaluates ranking quality on the validation set using **Kendall's Tau**, automatically saving the best checkpoint to `checkpoints/best_gnn.pt`.
