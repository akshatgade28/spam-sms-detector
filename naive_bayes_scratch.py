"""Multinomial Naive Bayes for spam detection — written from scratch.

Pure Python, no libraries. This file also holds the data loading and the
train/test split, so that `main.py` (the scikit-learn version) can import
them and both models are judged on exactly the same messages.

The idea
--------
For each class (ham, spam) count how often every word appears in the
training messages. To classify a new message, start from how common the
class is (the prior) and, for every word in the message, multiply by how
likely that word is in the class. The class with the bigger result wins.

Two details make it work in practice:
- Laplace smoothing: add 1 to every word count, so a word never seen in
  spam does not make the whole spam probability zero.
- Log probabilities: multiplying hundreds of tiny numbers underflows to
  0.0, so we add their logarithms instead.

Run it:
    python3 naive_bayes_scratch.py
"""

import math
import random
import re
from collections import Counter

DATA_FILE = "data/SMSSpamCollection.tsv"
SEED = 42          # fixed, so the split is the same on every run
TEST_SHARE = 0.2   # 80% train, 20% test
ALPHA = 1.0        # Laplace smoothing

# Same rule scikit-learn's CountVectorizer uses by default: lowercase,
# then keep runs of 2+ letters/digits. Using the same tokens means the
# two models can be compared fairly.
TOKEN = re.compile(r"\b\w\w+\b")


def tokenize(text):
    return TOKEN.findall(text.lower())


def load_data(path=DATA_FILE):
    """Read the file into a list of (label, text) pairs.

    Each line is `label<TAB>text`. I split on the first tab by hand
    instead of using the csv module, because some messages contain quote
    characters that would confuse a CSV reader.
    """
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            label, text = line.split("\t", 1)
            rows.append((label, text))
    return rows


def stratified_split(rows, test_share=TEST_SHARE, seed=SEED):
    """Shuffle and split each class separately.

    Only about 13% of the messages are spam. Splitting class by class
    keeps that ratio the same in the training and the test set.
    """
    rng = random.Random(seed)
    train, test = [], []
    for label in sorted({label for label, _ in rows}):
        group = [row for row in rows if row[0] == label]
        rng.shuffle(group)
        cut = round(len(group) * test_share)
        test.extend(group[:cut])
        train.extend(group[cut:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


class NaiveBayes:
    def fit(self, rows):
        self.classes = sorted({label for label, _ in rows})
        self.word_counts = {c: Counter() for c in self.classes}
        messages = Counter()
        for label, text in rows:
            messages[label] += 1
            self.word_counts[label].update(tokenize(text))

        self.vocab = set()
        for counts in self.word_counts.values():
            self.vocab.update(counts)

        # log P(class) — how common each class is in the training data
        self.log_prior = {c: math.log(messages[c] / len(rows))
                          for c in self.classes}
        # the denominator of P(word | class), with smoothing
        self.total = {c: sum(self.word_counts[c].values())
                      + ALPHA * len(self.vocab) for c in self.classes}
        return self

    def log_likelihood(self, word, label):
        """log P(word | class) with Laplace smoothing."""
        return math.log((self.word_counts[label][word] + ALPHA)
                        / self.total[label])

    def scores(self, text):
        """Unnormalised log probability of each class for one message."""
        result = dict(self.log_prior)
        for word in tokenize(text):
            if word not in self.vocab:
                continue  # never seen in training: tells us nothing
            for c in self.classes:
                result[c] += self.log_likelihood(word, c)
        return result

    def predict(self, text):
        scores = self.scores(text)
        return max(self.classes, key=lambda c: scores[c])


def evaluate(actual, predicted, positive="spam"):
    """Accuracy, plus precision / recall / F1 for the spam class."""
    pairs = list(zip(actual, predicted))
    tp = sum(1 for a, p in pairs if a == positive and p == positive)
    fp = sum(1 for a, p in pairs if a != positive and p == positive)
    fn = sum(1 for a, p in pairs if a == positive and p != positive)
    tn = sum(1 for a, p in pairs if a != positive and p != positive)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {"accuracy": (tp + tn) / len(pairs), "precision": precision,
            "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def print_report(name, m):
    print(name)
    print(f"  Accuracy : {m['accuracy']:.4f}")
    print(f"  Precision: {m['precision']:.4f}  (spam)")
    print(f"  Recall   : {m['recall']:.4f}  (spam)")
    print(f"  F1       : {m['f1']:.4f}  (spam)")
    print("  Confusion matrix (rows = actual, columns = predicted):")
    print("                 ham   spam")
    print(f"    actual ham  {m['tn']:4d}   {m['fp']:4d}")
    print(f"    actual spam {m['fn']:4d}   {m['tp']:4d}")


def main():
    rows = load_data()
    train, test = stratified_split(rows)
    print(f"Loaded {len(rows)} messages "
          f"({sum(1 for label, _ in rows if label == 'spam')} spam).")
    print(f"Train: {len(train)}   Test: {len(test)}   (seed {SEED})")
    print()

    model = NaiveBayes().fit(train)
    predicted = [model.predict(text) for _, text in test]
    actual = [label for label, _ in test]
    print_report("Naive Bayes from scratch (pure Python)",
                 evaluate(actual, predicted))
    print(f"  Vocabulary: {len(model.vocab)} words")


if __name__ == "__main__":
    main()
