import numpy as np
from utils.memory_buffer import MemoryBuffer
from utils.similarity_search import cosine_similarity
from typing import List, Dict

class ReflectiveLoop:
    def __init__(self, config):
        self.memory_buffer = MemoryBuffer(config['reflective']['max_memory_size'], config['reflective']['decay_rate'])
        self.review_period = config['reflective']['review_period_days']
        self.threshold = config['reflective']['similarity_threshold']
        self.boost = config['reflective']['boost_factor']
        self.decay = config['reflective']['decay_factor']

    def log_trade(self, timestamp: str, state: np.ndarray, action: int, outcome: float,
                  agent_confidences: List[float], tags: List[str]):
        """Log a trade to memory."""
        from datetime import datetime
        self.memory_buffer.add_memory(
            datetime.fromisoformat(timestamp),
            state,
            action,
            outcome,
            agent_confidences,
            tags
        )

    def reflect(self, current_market_state: np.ndarray, trades: List[Dict]):
        """Weekly reflection: update weights, generate report."""
        # Update from recent trades
        all_returns = [t['return'] for t in trades]
        sharpe = np.mean(all_returns) / np.std(all_returns) * np.sqrt(252) if np.std(all_returns) > 0 else 0
        wins = sum(1 for r in all_returns if r > 0)
        win_rate = wins / len(all_returns)
        cum_returns = np.cumsum(all_returns)
        peak = np.maximum.accumulate(cum_returns)
        drawdown = (cum_returns - peak) / peak
        max_dd = np.min(drawdown) if len(drawdown) > 0 else 0

        # Update memory
        self.memory_buffer.update_importance(current_market_state, self.threshold, self.boost, self.decay)

        # Successful patterns
        successful = [t for t in trades if t['return'] > 0.02]
        if successful:
            typical_vol = np.median([t['volatility'] for t in successful])
            typical_sent = np.mean([t['sentiment'] for t in successful])
            typical_agree = np.mean([t['consensus'] for t in successful])

        report = f"""
        WEEKLY REFLECTION
        Sharpe: {sharpe:.2f}, Win Rate: {win_rate:.1%}, Max DD: {max_dd:.1%}
        Typical Success: Vol {typical_vol:.4f}, Sent {typical_sent:.2f}, Agree {typical_agree:.2f}
        """
        print(report)
        return report