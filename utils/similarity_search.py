import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def cosine_similarity(state1: np.ndarray, state2: np.ndarray) -> float:
    """Compute cosine similarity between two states."""
    return cosine_similarity([state1.flatten()], [state2.flatten()])[0][0]