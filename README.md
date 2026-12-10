# Spam SMS Detector

A small machine learning project that decides whether a text message is
spam or a normal message ("ham"). I trained Multinomial Naive Bayes with
scikit-learn, and also wrote the same algorithm from scratch in pure
Python to check that I actually understand what the library is doing.

## What it does

- Loads 5,574 labelled SMS messages (4,827 ham, 747 spam)
- Makes a stratified 80/20 train/test split with a fixed seed (42)
- Trains Multinomial Naive Bayes on word counts (bag of words)
- Prints accuracy, precision, recall and F1 for spam, plus the confusion matrix
- Repeats the test with TF-IDF features and with my from-scratch version
- Shows the words that point most strongly to spam
- Classifies any message you pass on the command line

## Run it

```bash
pip install -r requirements.txt
python3 main.py                                   # full report
python3 main.py "Free entry! Win a brand new phone, text YES to 80012 now"
python3 naive_bayes_scratch.py                    # from-scratch version only, needs no libraries
```

Output of `python3 main.py` on my machine:

```
Loaded 5574 messages (4827 ham, 747 spam).
Train: 4460   Test: 1114   (stratified, seed 42)

scikit-learn MultinomialNB, word counts
  Accuracy : 0.9865
  Precision: 0.9855  (spam)
  Recall   : 0.9128  (spam)
  F1       : 0.9477  (spam)
  Confusion matrix (rows = actual, columns = predicted):
                 ham   spam
    actual ham   963      2
    actual spam   13    136

scikit-learn MultinomialNB, TF-IDF
  Accuracy : 0.9569
  Precision: 1.0000  (spam)
  Recall   : 0.6779  (spam)
  F1       : 0.8080  (spam)
  Confusion matrix (rows = actual, columns = predicted):
                 ham   spam
    actual ham   965      0
    actual spam   48    101

Naive Bayes from scratch (pure Python)
  Accuracy : 0.9865
  Precision: 0.9855  (spam)
  Recall   : 0.9128  (spam)
  F1       : 0.9477  (spam)
  Confusion matrix (rows = actual, columns = predicted):
                 ham   spam
    actual ham   963      2
    actual spam   13    136
  Agrees with scikit-learn (word counts) on 1114/1114 test messages

Most spam-indicative words (log of P(word|spam) / P(word|ham)):
  claim         5.50
  prize         5.33
  150p          4.99
  tone          4.89
  18            4.77
  guaranteed    4.70
  www           4.67
  500           4.65
  cs            4.51
  1000          4.51
  uk            4.40
  awarded       4.38
  nokia         4.33
  150ppm        4.31
  000           4.31

Example messages:
  [spam] p(spam)=1.000  Congratulations! You have won a free prize. Call now to claim your cash reward
  [spam] p(spam)=1.000  URGENT! Your mobile number has been awarded a 2000 pound bonus. Txt WIN to 80086
  [ham ] p(spam)=0.000  Hey, are we still meeting for lunch tomorrow?
  [ham ] p(spam)=0.000  Can you send me the notes from today's lecture?
  [ham ] p(spam)=0.000  Running late, will call you when I reach home
```

And a single message:

```
$ python3 main.py "Free entry! Win a brand new phone, text YES to 80012 now"
Message: Free entry! Win a brand new phone, text YES to 80012 now
Verdict: SPAM  (spam probability 1.000)

$ python3 main.py "ok see you at 5 near the station"
Message: ok see you at 5 near the station
Verdict: HAM  (spam probability 0.000)
```

## What the numbers say

| Model (same 1,114 test messages)        | Accuracy | Precision | Recall | F1     |
|-----------------------------------------|----------|-----------|--------|--------|
| scikit-learn, word counts               | 0.9865   | 0.9855    | 0.9128 | 0.9477 |
| scikit-learn, TF-IDF                    | 0.9569   | 1.0000    | 0.6779 | 0.8080 |
| From scratch, word counts (pure Python) | 0.9865   | 0.9855    | 0.9128 | 0.9477 |

- Accuracy alone is misleading here: about 87% of the messages are ham,
  so a model that always says "ham" would already score about 87%.
  Recall for spam is the more honest number, and the model still misses
  13 of the 149 spam messages in the test set.
- TF-IDF did worse than plain counts with this model. It never flagged a
  normal message as spam, but it let 48 spam messages through.
- My from-scratch version gives exactly the same predictions as
  scikit-learn on all 1,114 test messages. That is expected, not lucky:
  I used the same tokens, the same smoothing and the same split, so it is
  the same maths. It was a good way to confirm my code is right.
- These are results from one split with one seed. A different seed will
  move the numbers a little.

## How it works

Naive Bayes counts how often each word appears in spam and in ham. For
a new message it starts from how common each class is and, for every
word, multiplies in how likely that word is in that class. The bigger
result wins. It is "naive" because it treats every word as independent,
which is not true but works well for this job.

Two details from `naive_bayes_scratch.py`:

- **Laplace smoothing**: add 1 to every word count, so a word that never
  appeared in spam does not make the spam probability zero.
- **Log probabilities**: multiplying many tiny numbers underflows to 0,
  so the code adds logarithms instead.

`main.py` imports the data loader, the split and the metric code from
`naive_bayes_scratch.py`, so both models are tested on exactly the same
messages.

## The data

`data/SMSSpamCollection.tsv` — one message per line, `label<TAB>text`,
where the label is `ham` or `spam`.

SMS Spam Collection by Tiago A. Almeida and José María Gómez Hidalgo, from the UCI Machine Learning Repository (https://archive.ics.uci.edu/dataset/228/sms+spam+collection), licensed CC BY 4.0.

Citation: Almeida, T.A., Gómez Hidalgo, J.M., Yamakami, A. "Contributions
to the Study of SMS Spam Filtering: New Collection and Results", ACM
DocEng 2011.

The messages are mostly from the UK and Singapore and were collected
years ago, so the spam looks dated (ringtones, premium-rate numbers). A
model trained on it will not be good at modern spam.

## Try next

- Use k-fold cross-validation instead of a single split
- Try word pairs (bigrams) and see if recall for spam improves
- Move the decision threshold and plot precision against recall
- Test it on newer messages to see how badly the old data holds up

## Learning

Built while learning Python and machine learning — AI student at Shah & Anchor Kutchhi Engineering College (SAKEC), Mumbai.
