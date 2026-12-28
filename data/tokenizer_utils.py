from typing import List, Dict

class Solution:

    def _tokenize(self, s: str, vocab: Dict[str, int]) -> List[str]:
        n = len(s)
        i = 0
        tokens = []
        while i < n:
            matched = False
            for j in range(n, i, -1):
                sub = s[i:j]
                if sub in vocab:
                    tokens.append(sub)
                    i = j
                    matched = True
                    break
            if not matched:
                tokens.append(s[i])
                i += 1
        return tokens
    def tokenize_numbers(self, numbers: List[int], vocab: Dict[str, int]) -> List[List[str]]:
        # Tokenize each number using greedy left-to-right longest match.
        # Return a list of token lists showing how each number gets split.
        nums = [self._tokenize(str(n), vocab) for n in numbers]
        return nums

    def count_tokens(self, text: str, vocab: Dict[str, int]) -> int:
        # Count how many tokens the text uses with greedy tokenization.
        # Use greedy left-to-right longest match.
        count = len(self._tokenize(text, vocab))
        return count

    def fertility_score(self, text: str, vocab: Dict[str, int]) -> float:
        # Compute tokens-per-word ratio (fertility).
        # Higher = more expensive and less efficient.
        # Round to 4 decimal places.
        fer_score = self.count_tokens(text, vocab) / len(text.split())
        return round(fer_score,4)
