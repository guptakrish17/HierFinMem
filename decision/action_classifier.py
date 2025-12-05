import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.nn import functional as F

class ActionClassifier(pl.LightningModule):
    def __init__(self, hidden_dim: int = 128, num_classes: int = 3):  # SELL=0, HOLD=1, BUY=2
        super().__init__()
        self.save_hyperparameters()
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x.mean(dim=1))  # Global average pool over seq

    def training_step(self, batch, batch_idx):
        x, y = batch['fused'], batch['action']
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        self.log('train_loss', loss)
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=0.001)