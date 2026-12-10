"""Spam SMS detector — Multinomial Naive Bayes with scikit-learn.

What it does
------------
1. Loads 5,574 labelled text messages from `data/SMSSpamCollection.tsv`.
2. Makes a stratified 80/20 train/test split with a fixed seed.
3. Turns each message into word counts (bag of words) and trains
   Multinomial Naive Bayes on them.
4. Prints accuracy, precision, recall and F1 for spam, the confusion
   matrix, the words that point most strongly to spam, and a few
   example predictions.

Run it:
    python3 main.py                      # full report
    python3 main.py "your message here"  # classify one message
"""

import sys

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# The loader, the split and the metrics live in the from-scratch file, so
# both versions are measured on exactly the same test messages.
from naive_bayes_scratch import (SEED, NaiveBayes, evaluate, load_data,
                                 print_report, stratified_split)

EXAMPLES = [
    "Congratulations! You have won a free prize. Call now to claim your cash reward",
    "URGENT! Your mobile number has been awarded a 2000 pound bonus. Txt WIN to 80086",
    "Hey, are we still meeting for lunch tomorrow?",
    "Can you send me the notes from today's lecture?",
    "Running late, will call you when I reach home",
]


def train(train_rows, vectorizer):
    """Fit the vectorizer and the classifier on the training messages."""
    texts = [text for _, text in train_rows]
    labels = [label for label, _ in train_rows]
    model = MultinomialNB(alpha=1.0)  # alpha=1 is Laplace smoothing
    model.fit(vectorizer.fit_transform(texts), labels)
    return model


def classify(model, vectorizer, message):
    """Return (label, probability that the message is spam)."""
    features = vectorizer.transform([message])
    spam_column = list(model.classes_).index("spam")
    return (model.predict(features)[0],
            model.predict_proba(features)[0][spam_column])


def spam_words(model, vectorizer, top=15):
    """Words whose probability is much higher in spam than in ham.

    feature_log_prob_ holds log P(word | class), so the difference
    between the spam row and the ham row is a log ratio: the bigger it
    is, the more the word pushes a message towards spam.
    """
    classes = list(model.classes_)
    spam = model.feature_log_prob_[classes.index("spam")]
    ham = model.feature_log_prob_[classes.index("ham")]
    words = vectorizer.get_feature_names_out()
    ranked = sorted(zip(spam - ham, words), reverse=True)
    return [(word, score) for score, word in ranked[:top]]


def main():
    rows = load_data()
    train_rows, test_rows = stratified_split(rows)
    vectorizer = CountVectorizer()  # lowercase bag of words
    model = train(train_rows, vectorizer)

    # One message on the command line: classify it and stop.
    if len(sys.argv) > 1:
        message = " ".join(sys.argv[1:])
        label, p_spam = classify(model, vectorizer, message)
        print(f"Message: {message}")
        print(f"Verdict: {label.upper()}  (spam probability {p_spam:.3f})")
        return

    n_spam = sum(1 for label, _ in rows if label == "spam")
    print(f"Loaded {len(rows)} messages "
          f"({len(rows) - n_spam} ham, {n_spam} spam).")
    print(f"Train: {len(train_rows)}   Test: {len(test_rows)}   "
          f"(stratified, seed {SEED})")
    print()

    test_texts = [text for _, text in test_rows]
    actual = [label for label, _ in test_rows]

    predicted = list(model.predict(vectorizer.transform(test_texts)))
    print_report("scikit-learn MultinomialNB, word counts",
                 evaluate(actual, predicted))
    print()

    # Same model on TF-IDF features, to see what the weighting changes.
    tfidf = TfidfVectorizer()
    tfidf_model = train(train_rows, tfidf)
    tfidf_predicted = list(tfidf_model.predict(tfidf.transform(test_texts)))
    print_report("scikit-learn MultinomialNB, TF-IDF",
                 evaluate(actual, tfidf_predicted))
    print()

    # My own implementation, same split and same tokens.
    scratch = NaiveBayes().fit(train_rows)
    scratch_predicted = [scratch.predict(text) for text in test_texts]
    print_report("Naive Bayes from scratch (pure Python)",
                 evaluate(actual, scratch_predicted))
    same = sum(1 for a, b in zip(predicted, scratch_predicted) if a == b)
    print(f"  Agrees with scikit-learn (word counts) on "
          f"{same}/{len(test_rows)} test messages")
    print()

    print("Most spam-indicative words (log of P(word|spam) / P(word|ham)):")
    for word, score in spam_words(model, vectorizer):
        print(f"  {word:<12} {score:5.2f}")
    print()

    print("Example messages:")
    for message in EXAMPLES:
        label, p_spam = classify(model, vectorizer, message)
        print(f"  [{label:<4}] p(spam)={p_spam:.3f}  {message}")


if __name__ == "__main__":
    main()
