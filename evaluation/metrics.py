from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import numpy as np
from typing import Dict

def compute_ml_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute ML metrics."""
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted')
    return {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1}

def compute_agent_metrics(agent_signals: Dict[str, np.ndarray], y_true: np.ndarray) -> Dict[str, float]:
    """Per-agent accuracy."""
    metrics = {}
    for agent, signals in agent_signals.items():
        pred = (signals > 0).astype(int)  # Binary for simplicity
        acc = accuracy_score(y_true, pred)
        metrics[f'{agent}_accuracy'] = acc
    agreement = np.mean([np.corrcoef(agent_signals['onchain'], agent_signals['offchain'])[0,1],
                         np.corrcoef(agent_signals['onchain'], agent_signals['technical'])[0,1],
                         np.corrcoef(agent_signals['offchain'], agent_signals['technical'])[0,1]])
    metrics['agreement_rate'] = agreement
    return metrics