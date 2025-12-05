import pandas as pd
import numpy as np
from typing import Dict

def run_backtest(predictions: pd.DataFrame, prices: pd.DataFrame, initial_capital: float = 10000,
                 fee_rate: float = 0.001, slippage: float = 0.0005) -> Dict[str, float]:
    """Run backtest with realistic costs."""
    portfolio = initial_capital
    position = 0
    trades = []
    equity_curve = [initial_capital]

    for idx, row in predictions.iterrows():
        price = prices.loc[idx, 'close']
        action = row['action']
        signal = row['signal']

        if action == 2 and position == 0:  # BUY
            size = portfolio * signal * (1 - fee_rate - slippage)
            position = size / price
            portfolio -= size
            trades.append({'type': 'buy', 'price': price, 'shares': position})
        elif action == 0 and position > 0:  # SELL
            proceeds = position * price * (1 - fee_rate - slippage)
            portfolio += proceeds
            position = 0
            trades.append({'type': 'sell', 'price': price, 'shares': position})

        current_value = portfolio + position * price
        equity_curve.append(current_value)

    total_return = (equity_curve[-1] - initial_capital) / initial_capital
    returns = pd.Series(equity_curve).pct_change().dropna()
    sharpe = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0

    cum_returns = pd.Series(equity_curve).pct_change().fillna(0).cumsum()
    peak = cum_returns.expanding().max()
    drawdown = (cum_returns - peak) / peak
    max_dd = drawdown.min()

    wins = sum(1 for t in trades[1::2] if t['price'] > trades[trades.index(t)-1]['price'])  # Simplified
    win_rate = wins / (len(trades) // 2) if trades else 0

    profit_factor = sum([t['price'] * t['shares'] for t in trades[1::2]]) / abs(sum([t['price'] * t['shares'] for t in trades[::2]])) if trades else 0

    return {
        'total_return': total_return,
        'sharpe_ratio': sharpe,
        'max_drawdown': max_dd,
        'win_rate': win_rate,
        'profit_factor': profit_factor
    }