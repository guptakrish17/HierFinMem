import torch
import torch.nn as nn
from torch.nn import MultiheadAttention
from typing import List

class CrossAttentionFusion(nn.Module):
    def __init__(self, hidden_dim: int = 128, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.attention = MultiheadAttention(hidden_dim, num_heads, dropout=dropout)
        self.fusion_layer = nn.Linear(hidden_dim * 3, hidden_dim)  # Concat 3 agents
        self.consensus_head = nn.Linear(hidden_dim, 1)

    def forward(self, agent_outputs: List[torch.Tensor], confidences: List[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        # agent_outputs: list of (batch, seq, feat) for 3 agents
        batch, seq, feat = agent_outputs[0].shape

        # Cross-attention: each agent attends to others
        fused = []
        for i, out_i in enumerate(agent_outputs):
            others = torch.cat([agent_outputs[j] for j in range(3) if j != i], dim=-1)
            attn_out, _ = self.attention(out_i, others, others)
            fused.append(attn_out)

        # Concat and fuse
        concat_fused = torch.cat(fused, dim=-1)
        fused_rep = torch.relu(self.fusion_layer(concat_fused))

        # Consensus: weighted by confidences
        conf_tensor = torch.stack(confidences).mean(dim=0).unsqueeze(-1)  # (batch, seq, 1)
        consensus = torch.sigmoid(self.consensus_head(fused_rep * conf_tensor)).squeeze(-1)

        return fused_rep, consensus