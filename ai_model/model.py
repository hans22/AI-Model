"""A small Naive Bayes text classifier."""
import math
import re
from collections import Counter, defaultdict

def tokenize(text):
    return re.findall(r"[a-z']+", text.lower())

class NaiveBayes:
    def __init__(self):
        self.words = defaultdict(Counter)
        self.labels = Counter()
        self.vocab = set()

    def train(self, examples):
        for text, label in examples:
            tokens = tokenize(text)
            self.labels[label] += 1
            self.words[label].update(tokens)
            self.vocab.update(tokens)

    def predict(self, text):
        if not self.labels:
            raise ValueError("train the model first")
        return max(self.labels, key=lambda label: self._score(text, label))

    def _score(self, text, label):
        total = sum(self.words[label].values()) + len(self.vocab)
        score = math.log(self.labels[label] / sum(self.labels.values()))
        for token in tokenize(text):
            score += math.log((self.words[label][token] + 1) / total)
        return score
