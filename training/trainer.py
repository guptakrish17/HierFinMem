import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from agents.onchain_agent import OnChainAgent
from agents.offchain_agent import OffChainAgent
from agents.technical_agent import TechnicalAgent
from models.temporal_processor import TemporalProcessor
from fusion.cross_attention_fusion import CrossAttentionFusion
from decision.action_classifier import ActionClassifier
from decision.risk_assessor import RiskAssessor
import torch.nn as nn
import torch

class HierFinMem(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.save_hyperparameters()
        model_config = config["model"]
        self.onchain_agent = OnChainAgent(model_config['onchain_dim'])
        self.offchain_agent = OffChainAgent(model_config['offchain_dim'])
        self.technical_agent = TechnicalAgent(model_config['technical_dim'])
        self.temporal_processor = TemporalProcessor(model_config['hidden_dim'])
        self.fusion = CrossAttentionFusion(model_config['hidden_dim'])
        self.action_classifier = ActionClassifier(model_config['hidden_dim'])
        self.risk_assessor = RiskAssessor(model_config['hidden_dim'])

    def forward(self, batch):
        # Agent forward
        onchain_out, onchain_conf = self.onchain_agent(batch['onchain_x'])
        offchain_out, offchain_conf = self.offchain_agent(batch['offchain_x'])
        technical_out, technical_conf = self.technical_agent(batch['technical_x'])

        # Temporal processing
        onchain_proc = self.temporal_processor(onchain_out)
        offchain_proc = self.temporal_processor(offchain_out)
        technical_proc = self.temporal_processor(technical_out)

        # Fusion
        fused, consensus = self.fusion([onchain_proc, offchain_proc, technical_proc],
                                       [onchain_conf, offchain_conf, technical_conf])

        # Decisions
        action_logits = self.action_classifier(fused)
        risk_score = self.risk_assessor(fused)

        return {
            'action_logits': action_logits,
            'risk_score': risk_score,
            'consensus': consensus,
            'agent_confidences': [onchain_conf.mean(), offchain_conf.mean(), technical_conf.mean()]
        }

    def training_step(self, batch, batch_idx):
        outputs = self(batch)
        action_loss = nn.functional.cross_entropy(outputs['action_logits'], batch['action'])
        risk_loss = nn.functional.mse_loss(outputs['risk_score'], batch['risk'])
        agreement_penalty = torch.std(torch.tensor(outputs['agent_confidences']))
        total_loss = action_loss + 0.1 * risk_loss + 0.01 * agreement_penalty
        self.log('train_loss', total_loss)
        return total_loss

    def validation_step(self, batch, batch_idx):
        outputs = self(batch)
        val_loss = nn.functional.cross_entropy(outputs['action_logits'], batch['action'])
        self.log('val_loss', val_loss)

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.hparams.model.learning_rate)

def setup_trainer(config):
    """Setup PyTorch Lightning Trainer."""
    early_stop = EarlyStopping(monitor='val_loss', patience=config['training']['patience'], min_delta=config['training']['min_delta'])
    checkpoint = ModelCheckpoint(monitor='val_loss', mode='min', save_top_k=1)
    logger = WandbLogger(project='hierfinmem', log_model=True)
    trainer = pl.Trainer(
        max_epochs=config['model']['num_epochs'],
        callbacks=[early_stop, checkpoint],
        logger=logger,
        accelerator='gpu' if torch.cuda.is_available() else 'cpu'
    )
    return trainer