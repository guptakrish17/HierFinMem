import pandas as pd
import numpy as np
from typing import List, Tuple  # Added for List and Tuple
from sklearn.ensemble import IsolationForest

def clean_dataframe(df: pd.DataFrame, columns: List[str] = None) -> pd.DataFrame:
    """Clean DataFrame: duplicates, missing values, outliers."""
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()

    # Remove duplicates
    df = df.drop_duplicates(subset=['timestamp'], keep='last')
    df = df.sort_values('timestamp').reset_index(drop=True)

    # Missing values: ffill/bfill (deprecation-safe)
    df = df.ffill().bfill()
    for col in columns:
        if df[col].isna().sum() > len(df) * 0.5:  # Drop if >50% missing
            df = df.drop(columns=[col])

    # Outliers using Isolation Forest, Z-Score, IQR
    for col in columns:
        # Isolation Forest
        iso = IsolationForest(contamination=0.1, random_state=42)
        outliers_iso = iso.fit_predict(df[[col]].values.reshape(-1, 1))
        df.loc[outliers_iso == -1, col] = np.nan

        # Z-Score
        z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
        df.loc[z_scores > 3, col] = np.nan

        # IQR
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df.loc[(df[col] < lower) | (df[col] > upper), col] = np.nan

    # Fill outliers with rolling median (deprecation-safe)
    df[columns] = df[columns].rolling(window=5, center=True).median().ffill().bfill()

    return df