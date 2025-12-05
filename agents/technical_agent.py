import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.nn import functional as F

class TechnicalAgent(pl.LightningModule):
    def __init__(self, input_dim: int = 28, hidden_dim: int = 128):
        super().__init__()
        self.save_hyperparameters()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),  # Positive for prices
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        self.confidence_head = nn.Linear(hidden_dim, 1)
        self.signal_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.network(x)
        signal = torch.tanh(self.signal_head(features))
        confidence = torch.sigmoid(self.confidence_head(features))
        return signal, confidence

    def training_step(self, batch, batch_idx):
        x, y_signal, y_conf = batch['technical_x'], batch['technical_y_signal'], batch['technical_y_conf']
        signal_pred, conf_pred = self(x)
        loss_signal = F.mse_loss(signal_pred.squeeze(), y_signal)
        loss_conf = F.mse_loss(conf_pred.squeeze(), y_conf)
        loss = loss_signal + 0.5 * loss_conf
        self.log('train_loss', loss)
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=0.001)