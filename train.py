"""Train and evaluate SMS scam classifiers. Run: python train.py"""
import csv, random, pickle, os
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, confusion_matrix

SEED = 42
SUB = {"a": "@", "e": "3", "i": "1", "o": "0", "s": "$"}

def word(): return TfidfVectorizer(ngram_range=(1, 2))
def char(): return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))
MODELS = {
    "NB (word)": lambda: make_pipeline(word(), MultinomialNB()),
    "LR (word)": lambda: make_pipeline(word(), LogisticRegression(max_iter=2000)),
    "SVM (word)": lambda: make_pipeline(word(), LinearSVC()),
    "SVM (char)": lambda: make_pipeline(char(), LinearSVC()),
}

def obfuscate(text, rate, rng):
    return "".join(SUB[c.lower()] if c.lower() in SUB and rng.random() < rate else c for c in text)

def scores(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p).ravel()
    return dict(accuracy=accuracy_score(y, p), precision=precision_score(y, p, zero_division=0),
                recall=recall_score(y, p), f1=f1_score(y, p), tp=tp, fp=fp, fn=fn, tn=tn)

df = pd.read_csv("data/sms.tsv", sep="\t", names=["label", "text"], quoting=csv.QUOTE_NONE)
df["y"] = (df.label == "spam").astype(int)
unique = df.drop_duplicates("text")
print("messages:", len(df), "unique:", len(unique), "spam in unique:", unique.y.sum())
os.makedirs("results", exist_ok=True)

def split(d):
    return train_test_split(d.text, d.y, test_size=0.2, stratify=d.y, random_state=SEED)

Xtr, Xte, ytr, yte = split(unique)
print("train:", len(Xtr), "test:", len(Xte), "test spam:", yte.sum())
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
cvrows, rows, fitted = [], [], {}
for name, make in MODELS.items():
    c = cross_validate(make(), Xtr, ytr, cv=cv, scoring=["precision", "recall", "f1"])
    cvrows.append(dict(model=name, precision=c["test_precision"].mean(), recall=c["test_recall"].mean(),
                       f1=c["test_f1"].mean(), f1_std=c["test_f1"].std()))
    fitted[name] = make().fit(Xtr, ytr)
    rows.append(dict(model=name, **scores(yte, fitted[name].predict(Xte))))

# Effect of keeping duplicate messages
a, b, c_, d_ = split(df)
leak = b.isin(set(a)).sum()
dup = [dict(model=n, with_dup=f1_score(d_, m().fit(a, c_).predict(b)),
            without_dup=rows[i]["f1"]) for i, (n, m) in enumerate(MODELS.items())]
print("test messages also present in training (duplicates kept):", leak, "of", len(b))

# Robustness: obfuscate only the spam messages in the test set
rob = []
for rate in [0, 0.25, 0.5, 0.75, 1.0]:
    rng = random.Random(SEED)
    Xo = [obfuscate(t, rate, rng) if y else t for t, y in zip(Xte, yte)]
    rob.append(dict(rate=rate, **{n: recall_score(yte, m.predict(Xo)) for n, m in fitted.items()}))

for fname, data in [("cv", cvrows), ("test", rows), ("duplicates", dup), ("robustness", rob)]:
    t = pd.DataFrame(data); t.to_csv(f"results/{fname}.csv", index=False)
    print("\n==", fname, "==\n", t.round(4).to_string(index=False))

t = pd.DataFrame(rows).set_index("model")[["precision", "recall", "f1"]]
t.plot.bar(rot=0, figsize=(7, 4)); plt.ylim(0.5, 1.02); plt.xlabel(""); plt.ylabel("Score (axis starts at 0.5)")
plt.legend(loc="lower right"); plt.tight_layout(); plt.savefig("results/fig_scores.png", dpi=200); plt.close()
plt.figure(figsize=(7, 4))
for n, mk in zip(MODELS, "os^D"):
    plt.plot([r["rate"] * 100 for r in rob], [r[n] for r in rob], marker=mk, label=n)
plt.xlabel("Target letters substituted (%)"); plt.ylabel("Spam recall"); plt.ylim(0, 1.02)
plt.legend(); plt.tight_layout(); plt.savefig("results/fig_robust.png", dpi=200); plt.close()

# Demo model: chosen by cross-validation F1 on training data only
best = max(cvrows, key=lambda r: r["f1"])["model"]
pickle.dump((best, fitted[best]), open("model.pkl", "wb"))
print("\nSaved demo model:", best)
