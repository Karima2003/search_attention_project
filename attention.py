import torch
import torch.nn as nn
import torch.nn.functional as F

class CustomAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_d = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, Q, D):
       
        Q_proj = self.W_q(Q)
        D_proj = self.W_d(D)
        scores = torch.matmul(Q_proj, D_proj.transpose(-2, -1)) / (Q_proj.size(-1) ** 0.5)
        attn = torch.softmax(scores, dim=-1)
        weighted = torch.matmul(attn, D_proj)
        relevance = weighted.sum(dim=1)
        return relevance, attn
