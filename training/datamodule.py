import torch
from torch.utils.data import DataLoader, Dataset
from pytorch_lightning import LightningDataModule
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

class TradingDataset(Dataset):
    def __init__(self, df: pd.DataFrame, lookback: int = 30):
        self.lookback = lookback
        self.data = self._prepare_sequences(df)

    def _prepare_sequences(self, df: pd.DataFrame) -> np.ndarray:
        # Assume df has all features, labels (action, risk)
        features = df.drop(['action', 'risk'], axis=1).values
        labels_action = df['action'].values
        labels_risk = df['risk'].values
        seqs = []
        for i in range(self.lookback, len(features)):
            seqs.append({
                'onchain': features[i-self.lookback:i, :20],  # Example split
                'offchain': features[i-self.lookback:i, 20:35],
                'technical': features[i-self.lookback:i, 35:],
                'action': labels_action[i],
                'risk': labels_risk[i]
            })
        return seqs

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        return {
            'onchain_x': torch.tensor(item['onchain'], dtype=torch.float32),
            'offchain_x': torch.tensor(item['offchain'], dtype=torch.float32),
            'technical_x': torch.tensor(item['technical'], dtype=torch.float32),
            'action': torch.tensor(item['action'], dtype=torch.long),
            'risk': torch.tensor(item['risk'], dtype=torch.float32)
        }

class HierFinDataModule(LightningDataModule):
    def __init__(self, df: pd.DataFrame, batch_size: int = 32, val_split: float = 0.15, lookback: int = 30):
        super().__init__()
        self.df = df
        self.batch_size = batch_size
        self.val_split = val_split
        self.lookback = lookback

    def setup(self, stage=None):
        train_df, val_df = train_test_split(self.df, test_size=self.val_split, shuffle=False)  # Temporal split
        self.train_dataset = TradingDataset(train_df, self.lookback)
        self.val_dataset = TradingDataset(val_df, self.lookback)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size)