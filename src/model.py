import torch
if not hasattr(torch.jit, 'script'):
    torch.jit.script = lambda fn=None, *args, **kwargs: fn if fn is not None else (lambda f: f)

import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import NNConv, global_mean_pool, global_max_pool

class WeightSpaceGNN(nn.Module):
    def __init__(self, node_in=6, edge_in=9, hidden_dim=64):
        super().__init__()
        self.node_enc = nn.Linear(node_in, hidden_dim)
        
        # Edge networks map 9D kernel weights -> [hidden_dim x hidden_dim] transformation matrices
        edge_nn1 = nn.Sequential(nn.Linear(edge_in, 64), nn.ReLU(), nn.Linear(64, hidden_dim * hidden_dim))
        edge_nn2 = nn.Sequential(nn.Linear(edge_in, 64), nn.ReLU(), nn.Linear(64, hidden_dim * hidden_dim))
        edge_nn3 = nn.Sequential(nn.Linear(edge_in, 64), nn.ReLU(), nn.Linear(64, hidden_dim * hidden_dim))
        
        self.conv1 = NNConv(hidden_dim, hidden_dim, edge_nn1, aggr='mean')
        self.conv2 = NNConv(hidden_dim, hidden_dim, edge_nn2, aggr='mean')
        self.conv3 = NNConv(hidden_dim, hidden_dim, edge_nn3, aggr='mean')
        
        # Readout head (mean + max pooling preserves neuron permutation invariance)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid() # Test accuracy is bounded between 0 and 1
        )

    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        x = F.relu(self.node_enc(x))
        x = F.relu(self.conv1(x, edge_index, edge_attr))
        x = F.relu(self.conv2(x, edge_index, edge_attr))
        x = F.relu(self.conv3(x, edge_index, edge_attr))
        
        # Global pooling across all 59 nodes
        x_pool = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=1)
        return self.head(x_pool).squeeze(-1)
