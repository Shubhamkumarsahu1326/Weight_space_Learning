import torch
if not hasattr(torch.jit, 'script'):
    torch.jit.script = lambda fn=None, *args, **kwargs: fn if fn is not None else (lambda f: f)

import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from torch_geometric.data import Data

class SmallCNNZooGraphDataset(Dataset):
    def __init__(self, weights_path, metrics_path, split='train', final_only=True, max_samples=None):
        # mmap_mode='r' keeps the ~5.3GB file on disk and streams batches safely
        self.weights = np.load(weights_path, mmap_mode='r')
        
        df = pd.read_csv(metrics_path, usecols=['test_accuracy', 'step'])
        
        # Filter to final trained step to avoid data leakage across checkpoints of the same CNN
        if final_only:
            max_step = df['step'].max()
            valid_idx = np.where(df['step'].values == max_step)[0]
        else:
            valid_idx = np.arange(len(df))
            
        if max_samples and len(valid_idx) > max_samples:
            valid_idx = valid_idx[:max_samples]
            
        # 80/20 Train/Val split across distinct models
        split_point = int(0.8 * len(valid_idx))
        self.indices = valid_idx[:split_point] if split == 'train' else valid_idx[split_point:]
        self.targets = df['test_accuracy'].values.astype(np.float32)
        
        # Precompute static graph topology (59 nodes total: 1 + 16 + 16 + 16 + 10)
        self.edge_index, self.layer_one_hot = self._build_static_topology()

    def _build_static_topology(self):
        src, dst = [], []
        # Layer 0 (1 node) -> Layer 1 (nodes 1..16)
        for j in range(1, 17):
            src.append(0); dst.append(j)
        # Layer 1 (1..16) -> Layer 2 (17..32)
        for i in range(1, 17):
            for j in range(17, 33):
                src.append(i); dst.append(j)
        # Layer 2 (17..32) -> Layer 3 (33..48)
        for i in range(17, 33):
            for j in range(33, 49):
                src.append(i); dst.append(j)
        # Layer 3 (33..48) -> Output Logits (49..58)
        for i in range(33, 49):
            for j in range(49, 59):
                src.append(i); dst.append(j)
                
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        
        # 5-dim one-hot encoding indicating which layer each node belongs to
        layer_ids = [0] + [1]*16 + [2]*16 + [3]*16 + [4]*10
        layer_one_hot = torch.nn.functional.one_hot(torch.tensor(layer_ids), num_classes=5).float()
        return edge_index, layer_one_hot

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        w = np.array(self.weights[real_idx], dtype=np.float32)

        # Exact slicing verified against layout.csv
        # 0: conv2d/bias (16,) | 1: conv2d/kernel (3, 3, 1, 16)
        b1 = w[0:16]
        w1 = w[16:160].reshape(3, 3, 1, 16).transpose(2, 3, 0, 1).reshape(1, 16, 9)

        # 2: conv2d_1/bias (16,) | 3: conv2d_1/kernel (3, 3, 16, 16)
        b2 = w[160:176]
        w2 = w[176:2480].reshape(3, 3, 16, 16).transpose(2, 3, 0, 1).reshape(16, 16, 9)

        # 4: conv2d_2/bias (16,) | 5: conv2d_2/kernel (3, 3, 16, 16)
        b3 = w[2480:2496]
        w3 = w[2496:4800].reshape(3, 3, 16, 16).transpose(2, 3, 0, 1).reshape(16, 16, 9)

        # 6: dense/bias (10,) | 7: dense/kernel (16, 10)
        b4 = w[4800:4810]
        w4 = w[4810:4970].reshape(16, 10, 1)

                # Node features: [bias (1D), layer_one_hot (5D)] -> shape [59, 6], strictly float32
        biases = np.concatenate([[0.0], b1, b2, b3, b4]).astype(np.float32)[:, None]
        x = torch.cat([torch.from_numpy(biases), self.layer_one_hot], dim=1).float()

        # Edge features: pad dense weights with zeros to match 9D conv kernels -> shape [688, 9], strictly float32
        w4_padded = np.pad(w4, ((0, 0), (0, 0), (0, 8)), mode='constant')
        edge_attr = np.concatenate([
            w1.reshape(-1, 9),
            w2.reshape(-1, 9),
            w3.reshape(-1, 9),
            w4_padded.reshape(-1, 9)
        ], axis=0).astype(np.float32)

        y = torch.tensor([self.targets[real_idx]], dtype=torch.float32)
        return Data(
            x=x,
            edge_index=self.edge_index,
            edge_attr=torch.from_numpy(edge_attr).float(),
            y=y
        )
