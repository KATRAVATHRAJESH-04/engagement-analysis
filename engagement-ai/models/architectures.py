import torch
import torch.nn as nn

class DAiSEE_MLP(nn.Module):
    """
    Non-Temporal MLP for DAiSEE clip-level features.
    Input: [BATCH, 136]
    Output: [BATCH, 4] (Logits for Engagement classes 0, 1, 2, 3)
    """
    def __init__(self, input_dim=136, hidden_dims=[256, 128], dropout_rate=0.3):
        super().__init__()
        layers = []
        in_dim = input_dim
        
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            in_dim = h_dim
            
        layers.append(nn.Linear(in_dim, 4))
        self.net = nn.Sequential(*layers)
        
    def forward(self, x):
        # x shape: [BATCH, 136]
        return self.net(x)


class AMI_Auxiliary_MLP(nn.Module):
    """
    Multi-task Non-Temporal MLP for AMI representation learning.
    Input: [BATCH, 163]
    Outputs:
        - continuous_out: [BATCH, 4] (e.g., speaking_ratio, word_count, turn_count, da_count)
        - binary_out: [BATCH, 2] (e.g., is_taking_notes, has_hand_gesture)
    """
    def __init__(self, input_dim=163, shared_hidden_dims=[256, 128], dropout_rate=0.3):
        super().__init__()
        
        # Shared representations
        shared_layers = []
        in_dim = input_dim
        for h_dim in shared_hidden_dims:
            shared_layers.append(nn.Linear(in_dim, h_dim))
            shared_layers.append(nn.BatchNorm1d(h_dim))
            shared_layers.append(nn.ReLU())
            shared_layers.append(nn.Dropout(dropout_rate))
            in_dim = h_dim
        self.shared_net = nn.Sequential(*shared_layers)
        
        # Branch 1: Continuous auxiliary targets (MSE)
        self.continuous_head = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 4)
        )
        
        # Branch 2: Binary auxiliary targets (BCE with Logits)
        self.binary_head = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )
        
    def forward(self, x):
        # x shape: [BATCH, 163]
        shared_feat = self.shared_net(x)
        cont_out = self.continuous_head(shared_feat)
        bin_out = self.binary_head(shared_feat)
        
        return cont_out, bin_out
