from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
import pandas as pd
import joblib
from typing import Dict, Tuple, List  # Added List for type hints

class ScalerManager:
    def __init__(self):
        self.scalers: Dict[str, Tuple[str, object]] = {}  # name: (type, scaler)

    def fit_scalers(self, df: pd.DataFrame, bounded_cols: List[str], unbounded_cols: List[str], robust_cols: List[str]):
        """Fit scalers based on feature types."""
        # Min-Max for bounded
        if bounded_cols:
            minmax = MinMaxScaler()
            self.scalers['minmax'] = ('minmax', minmax.fit(df[bounded_cols]))
        
        # Z-Score for unbounded
        if unbounded_cols:
            standard = StandardScaler()
            self.scalers['standard'] = ('standard', standard.fit(df[unbounded_cols]))
        
        # Robust for outlier-prone
        if robust_cols:
            robust = RobustScaler()
            self.scalers['robust'] = ('robust', robust.fit(df[robust_cols]))

    def transform(self, df: pd.DataFrame, bounded_cols: List[str], unbounded_cols: List[str], robust_cols: List[str]) -> pd.DataFrame:
        """Transform using fitted scalers."""
        df_scaled = df.copy()
        if bounded_cols and 'minmax' in self.scalers:
            df_scaled[bounded_cols] = self.scalers['minmax'][1].transform(df[bounded_cols])
        if unbounded_cols and 'standard' in self.scalers:
            df_scaled[unbounded_cols] = self.scalers['standard'][1].transform(df[unbounded_cols])
        if robust_cols and 'robust' in self.scalers:
            df_scaled[robust_cols] = self.scalers['robust'][1].transform(df[robust_cols])
        return df_scaled

    def save(self, path: str):
        """Save scalers."""
        joblib.dump(self.scalers, path)

    @classmethod
    def load(cls, path: str):
        """Load scalers."""
        scalers = joblib.load(path)
        manager = cls()
        manager.scalers = scalers
        return manager