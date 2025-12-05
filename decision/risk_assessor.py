import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.nn import functional as F

class RiskAssessor(pl.LightningModule):
    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.save_hyperparameters()
        self.risk_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()  # 0 to 1 risk score
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.risk_net(x.mean(dim=1))

    def training_step(self, batch, batch_idx):
        x, y_risk = batch['fused'], batch['risk']
        risk_pred = self(x)
        loss = F.mse_loss(risk_pred.squeeze(), y_risk)
        self.log('train_loss', loss)
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=0.001)