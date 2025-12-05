import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from typing import List  # Added for List type hint

class TemporalProcessor(nn.Module):
    def __init__(self, hidden_dim: int = 128, num_heads: int = 8, num_layers: int = 6,
                 kernels: List[int] = [3, 5, 7, 11], dropout: float = 0.1):
        super().__init__()
        self.cnn_layers = nn.ModuleList([
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=k, padding=k//2) for k in kernels
        ])
        encoder_layer = TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads, dropout=dropout)
        self.transformer = TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (batch, seq, feat)
        batch, seq, feat = x.shape
        x = x.transpose(1, 2)  # (batch, feat, seq) for Conv1d

        # Multi-scale CNN
        cnn_outs = []
        for conv in self.cnn_layers:
            cnn_out = torch.relu(conv(x))
            cnn_outs.append(cnn_out)
        cnn_combined = torch.mean(torch.stack(cnn_outs), dim=0)  # Average scales
        cnn_combined = cnn_combined.transpose(1, 2)  # Back to (batch, seq, feat)

        # Transformer
        transformer_out = self.transformer(cnn_combined)
        return self.norm(transformer_out)