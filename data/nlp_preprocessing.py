import torch
import torch.nn as nn
from torchtyping import TensorType
from typing import List

class Solution:
    def get_dataset(self, positive: List[str], negative: List[str]) -> TensorType[float]:
        # 1. Build vocabulary: collect all unique words, sort them, assign integer IDs starting at 1
        combined = positive + negative
        sorted_words = sorted({
            word 
            for sentence in combined
            for word in sentence.split() 
        })
        word_dict = {word: i + 1 for i, word in enumerate(sorted_words)}

        # 2. Encode each sentence by replacing words with their IDs
        positive_encoded = [[word_dict[word] for word in sentence.split()] for sentence in positive]
        negative_encoded = [[word_dict[word] for word in sentence.split()] for sentence in negative]
        # 3. Combine positive + negative into one list of tensors
        encoded = positive_encoded + negative_encoded
        tensors = [torch.tensor(row) for row in encoded]
        # 4. Pad shorter sequences with 0s using nn.utils.rnn.pad_sequence(tensors, batch_first=True)
        result = nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=0)
        return result
