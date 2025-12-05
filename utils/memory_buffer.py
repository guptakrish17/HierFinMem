from typing import List, Dict, Any
from datetime import datetime
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class MemoryBuffer:
    def __init__(self, max_size: int = 1000, decay_rate: float = 0.95):
        self.buffer: List[Dict[str, Any]] = []
        self.max_size = max_size
        self.decay_rate = decay_rate

    def add_memory(self, timestamp: datetime, state: np.ndarray, action: int, outcome: float,
                   agent_confidences: List[float], tags: List[str]):
        """Add a new memory to the buffer."""
        memory = {
            'timestamp': timestamp,
            'state': state,
            'action': action,
            'outcome': outcome,
            'agent_confidences': agent_confidences,
            'importance': 1.0,
            'tags': tags
        }
        self.buffer.append(memory)
        if len(self.buffer) > self.max_size:
            # Remove oldest, lowest importance
            self.buffer.sort(key=lambda x: (x['timestamp'], -x['importance']))
            self.buffer = self.buffer[:self.max_size]

    def update_importance(self, current_state: np.ndarray, similarity_threshold: float = 0.8,
                          boost_factor: float = 1.2, decay_factor: float = 0.8):
        """Update importance based on similarity and outcome."""
        for memory in self.buffer:
            similarity = cosine_similarity([current_state], [memory['state']])[0][0]
            if similarity > similarity_threshold:
                if memory['outcome'] > 0:
                    memory['importance'] *= boost_factor
                else:
                    memory['importance'] *= decay_factor
            # Exponential decay based on age
            age_days = (datetime.now() - memory['timestamp']).days
            memory['importance'] *= self.decay_rate ** age_days

    def get_similar_memories(self, current_state: np.ndarray, threshold: float = 0.8) -> List[Dict[str, Any]]:
        """Retrieve similar memories."""
        similar = []
        for memory in self.buffer:
            sim = cosine_similarity([current_state], [memory['state']])[0][0]
            if sim > threshold:
                similar.append(memory)
        return similar