import numpy as np
from numpy.typing import NDArray


class Solution:
    def lookup(self, embeddings: NDArray[np.float64], token_ids: NDArray[np.int64]) -> NDArray[np.float64]:
        # embeddings: (vocab_size, embed_dim) matrix
        # token_ids: 1D array of integer token IDs
        # Return the embedding vectors for the given token IDs
        vocab_size, embed_dim = embeddings.shape
        # return np.round(your_answer, 5)
        arr = np.zeros((len(token_ids), embed_dim))

        arr = embeddings[token_ids]

        return np.round(arr, 5)
