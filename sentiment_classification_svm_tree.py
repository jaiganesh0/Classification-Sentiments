"""Day 3 - Task 2: Classification Sentiments"""

# %% [markdown]
# # Day 3 - Task 2: Classification Sentiments
# **Goal:** implement Support Vector Machines (SVM) and Decision Trees to classify text sentiment.
#
# Pipeline: raw text -> **TF-IDF** features (unigrams + bigrams) -> classifier -> evaluation.
# The dataset has 600 reviews (120 hand-written + 480 template-generated) stored in `data/sentiments.csv`, so everything runs offline.

# %%
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

os.makedirs("data", exist_ok=True)
os.makedirs("charts", exist_ok=True)

# %% [markdown]
# ## Step 0 - Build the labelled dataset (1 = positive, 0 = negative)
# Part A: 120 hand-written reviews (60 positive, 60 negative).

# %%
positive = [
    'I absolutely loved this movie, the acting was brilliant',
    'The food was delicious and the service was excellent',
    'Great phone, the battery lasts all day and the camera is amazing',
    'What a wonderful experience, I would happily come back',
    'This book is inspiring and beautifully written',
    'Fantastic quality for the price, totally worth it',
    'The staff were friendly and very helpful',
    'Amazing product, it works perfectly and looks great',
    'I am very happy with my purchase',
    'Best pizza I have ever had, highly recommended',
    'The story was gripping and the ending was perfect',
    'Superb sound quality and comfortable to wear',
    'Delivery was fast and the packaging was neat',
    'A delightful hotel with clean rooms and a lovely view',
    'The course was clear, engaging and easy to follow',
    'Smooth performance and a gorgeous display',
    'I enjoyed every minute of the concert',
    'Excellent customer support, they solved my issue quickly',
    'This laptop is fast, light and reliable',
    'The concert was awesome and the crowd was fantastic',
    'Lovely soundtrack and stunning visuals',
    'Really impressed by how simple the app is to use',
    'The dessert was heavenly, I loved it',
    'Wonderful teacher who explains everything patiently',
    'Pleasantly surprised, the quality is far better than expected',
    'Super comfortable shoes, perfect for long walks',
    'The park was clean, peaceful and beautiful',
    'Brilliant performance by the entire cast',
    'Not bad at all, actually I really enjoyed it',
    'The update made everything faster and better',
    'Cheerful atmosphere and tasty coffee',
    'I would definitely recommend this to my friends',
    'Great value, sturdy build and stylish design',
    'The tutorial was helpful and well organised',
    "Such a fun game, I can't stop playing",
    'Perfect fit and the fabric feels soft',
    'Excellent trip, the guide was knowledgeable and kind',
    'Terrific battery life and a very bright screen',
    'The movie was funny, heartwarming and entertaining',
    'Top notch service, five stars',
    'I am thrilled with the results',
    'Easy to install and works like a charm',
    'The hotel breakfast was fresh and plentiful',
    'A masterpiece, I was moved to tears in the best way',
    'Reliable, affordable and very well made',
    'The seats were comfortable and the show was great',
    'Fresh ingredients and a warm welcome',
    'Loved the design, it feels premium',
    'Quick refund and polite staff, very satisfied',
    'The new episode was fantastic and full of surprises',
    'Really good camera and smooth gameplay',
    'The workshop was useful and inspiring',
    'It exceeded my expectations in every way',
    'A charming little cafe with excellent pastries',
    'The interface is clean and intuitive, I love it',
    'Great sound, great battery, great price',
    'Friendly neighbours and a safe, lovely area',
    'The film was thrilling and beautifully shot',
    'Wonderful gift, my mother was delighted',
    'Happy with the speed and the quality of the print',
]
negative = [
    'I hated this movie, the plot was boring and slow',
    'The food was cold and the service was terrible',
    'Awful phone, the battery dies in a few hours',
    'What a disappointing experience, I will never come back',
    'This book is dull and badly written',
    'Poor quality for the price, a complete waste of money',
    'The staff were rude and unhelpful',
    'Terrible product, it stopped working after two days',
    'I am very unhappy with my purchase',
    'Worst pizza I have ever had, avoid this place',
    'The story was confusing and the ending was disappointing',
    'Horrible sound quality and uncomfortable to wear',
    'Delivery was late and the box was damaged',
    'A dirty hotel with noisy rooms and a broken shower',
    'The course was confusing, boring and badly explained',
    'Laggy performance and a dim display',
    'I regret going to the concert',
    'Useless customer support, nobody answered my emails',
    'This laptop is slow, heavy and keeps crashing',
    'The show was awful and the crowd was rude',
    'Ugly design and a cheap feel',
    'Frustrating app, it is complicated and full of bugs',
    'The dessert was stale, I did not enjoy it',
    'Impatient teacher who rushes through everything',
    'Very disappointed, the quality is much worse than advertised',
    'Uncomfortable shoes that hurt my feet after an hour',
    'The park was dirty, crowded and smelly',
    'Weak performance by the whole cast',
    'Not good at all, I was bored from the start',
    'The update made everything slower and worse',
    'Gloomy atmosphere and bitter coffee',
    'I would never recommend this to anyone',
    'Overpriced, flimsy build and ugly design',
    'The tutorial was useless and badly organised',
    'Such a boring game, I stopped playing after ten minutes',
    'Wrong size and the fabric feels rough',
    'Terrible trip, the guide was late and rude',
    'Poor battery life and a very dull screen',
    'The movie was predictable, dull and too long',
    'Bad service, one star',
    'I am furious about the results',
    'Hard to install and does not work properly',
    'The hotel breakfast was cold and tiny',
    'A total mess, I wanted my money back',
    'Unreliable, expensive and poorly made',
    'The seats were cramped and the show was dreadful',
    'Stale ingredients and a cold welcome',
    'Hated the design, it feels cheap',
    'Slow refund and impolite staff, very dissatisfied',
    'The new episode was dull and full of mistakes',
    'Really bad camera and choppy gameplay',
    'The workshop was a waste of time',
    'It failed to meet my expectations in every way',
    'A noisy little cafe with terrible pastries',
    'The interface is cluttered and confusing, I hate it',
    'Bad sound, bad battery, bad price',
    'Rude neighbours and an unsafe, dirty area',
    'The film was tedious and badly shot',
    'Awful gift, my mother was disappointed',
    'Unhappy with the speed and the quality of the print',
]

hand = pd.DataFrame({"text": positive + negative, "label": [1] * len(positive) + [0] * len(negative),
                     "source": "handwritten"})
print("Hand-written reviews:", len(hand))

# %% [markdown]
# Part B: 480 extra reviews generated from templates and a vocabulary of positive / negative adjectives (seeded).

# %%
rng = np.random.default_rng(42)
nouns = ["movie", "food", "service", "phone", "hotel", "book", "game", "app", "laptop", "concert",
         "restaurant", "teacher", "course", "delivery", "camera", "show", "coffee", "room", "story", "product"]
pos_adj = ["excellent", "wonderful", "fantastic", "amazing", "great", "delightful", "brilliant", "superb",
           "lovely", "outstanding", "impressive", "perfect", "enjoyable", "fabulous", "terrific", "pleasant",
           "comfortable", "friendly", "helpful", "tasty", "fresh", "clean", "beautiful", "smooth",
           "reliable", "delicious", "inspiring", "stylish"]
neg_adj = ["terrible", "awful", "horrible", "disappointing", "boring", "poor", "dreadful", "useless",
           "annoying", "unpleasant", "frustrating", "disgusting", "dull", "worthless", "bad", "mediocre",
           "rude", "dirty", "slow", "cold", "stale", "noisy", "cheap", "uncomfortable",
           "unreliable", "confusing", "ugly", "overpriced"]
pos_templates = ["The {n} was {a}", "What a {a} {n}", "{A} {n}, I would recommend it",
                 "I really enjoyed the {n}, it was {a}", "The {n} was {a} and {b}"]
neg_templates = ["The {n} was {a}", "What a {a} {n}", "{A} {n}, I would not recommend it",
                 "I really disliked the {n}, it was {a}", "The {n} was {a} and {b}"]

def make_reviews(label, count):
    templates = pos_templates if label == 1 else neg_templates
    words = pos_adj if label == 1 else neg_adj
    seen, rows = set(), []
    while len(rows) < count:
        a, b = rng.choice(words, 2, replace=False)
        text = templates[rng.integers(len(templates))].format(
            n=rng.choice(nouns), a=a, b=b, A=str(a).capitalize())
        if text not in seen:
            seen.add(text)
            rows.append(text)
    return rows

gen = pd.DataFrame({"text": make_reviews(1, 240) + make_reviews(0, 240), "label": [1] * 240 + [0] * 240,
                    "source": "generated"})
print(gen.sample(6, random_state=1).to_string(index=False))

# %%
df = pd.concat([hand, gen], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("data/sentiments.csv", index=False)
print("Dataset shape:", df.shape)
print(df.groupby(["source", "label"]).size().rename("reviews").to_string())
df.head(5)

# %% [markdown]
# ## Step 1 - Train / test split (75 / 25, stratified)

# %%
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.25, stratify=df["label"], random_state=42)
print("Training reviews:", len(X_train), "| Test reviews:", len(X_test))

# %% [markdown]
# ## Step 2 - TF-IDF + SVM  and  TF-IDF + Decision Tree

# %%
svm_model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
    ("clf", LinearSVC(C=1.0, random_state=42)),
])
tree_model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
    ("clf", DecisionTreeClassifier(max_depth=None, min_samples_leaf=1, random_state=42)),
])

svm_model.fit(X_train, y_train)
tree_model.fit(X_train, y_train)

acc_svm = accuracy_score(y_test, svm_model.predict(X_test))
acc_tree = accuracy_score(y_test, tree_model.predict(X_test))
print(f"SVM (LinearSVC)  test accuracy: {acc_svm:.3f}")
print(f"Decision Tree    test accuracy: {acc_tree:.3f}")

# accuracy on the harder, hand-written reviews only
hand_test = df.loc[X_test.index, "source"] == "handwritten"
hand_svm = accuracy_score(y_test[hand_test], svm_model.predict(X_test[hand_test]))
hand_tree = accuracy_score(y_test[hand_test], tree_model.predict(X_test[hand_test]))
print(f"\nOn the {int(hand_test.sum())} hand-written test reviews only -> SVM: {hand_svm:.3f} | Tree: {hand_tree:.3f}")

# %% [markdown]
# ## Step 3 - Detailed evaluation

# %%
names = ["negative", "positive"]
print("=== SVM ===")
print(classification_report(y_test, svm_model.predict(X_test), target_names=names, digits=3))
print("=== Decision Tree ===")
print(classification_report(y_test, tree_model.predict(X_test), target_names=names, digits=3))

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (title, mdl) in zip(axes, [("SVM", svm_model), ("Decision Tree", tree_model)]):
    ConfusionMatrixDisplay.from_estimator(mdl, X_test, y_test, display_labels=names,
                                          cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(f"{title} - confusion matrix")
plt.tight_layout()
plt.savefig("charts/confusion_matrices.png", dpi=150)
plt.show()

# %% [markdown]
# ## Step 4 - 5-fold cross-validation (more reliable than one split)

# %%
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_svm = cross_val_score(svm_model, df["text"], df["label"], cv=cv, scoring="accuracy")
cv_tree = cross_val_score(tree_model, df["text"], df["label"], cv=cv, scoring="accuracy")
print(f"SVM           CV accuracy: {cv_svm.mean():.3f} +/- {cv_svm.std():.3f}")
print(f"Decision Tree CV accuracy: {cv_tree.mean():.3f} +/- {cv_tree.std():.3f}")

# %% [markdown]
# ## Step 5 - Which words drive the SVM decision?

# %%
vec = svm_model.named_steps["tfidf"]
weights = svm_model.named_steps["clf"].coef_[0]
words = np.array(vec.get_feature_names_out())
order = np.argsort(weights)
print("Most NEGATIVE words:", ", ".join(words[order[:10]]))
print("Most POSITIVE words:", ", ".join(words[order[-10:][::-1]]))

top = np.concatenate([order[:8], order[-8:]])
plt.figure(figsize=(7, 5))
plt.barh(words[top], weights[top], color=["tab:red"] * 8 + ["tab:green"] * 8)
plt.title("Top words learned by the SVM")
plt.tight_layout()
plt.savefig("charts/top_words.png", dpi=150)
plt.show()

# %% [markdown]
# ## Step 6 - Predict the sentiment of new sentences

# %%
samples = [
    "The movie was wonderful and I loved the music",
    "Terrible service, I want a refund",
    "Not worth the money, very disappointing",
    "Friendly staff and a lovely room",
    "The phone is slow and the battery is awful",
]
svm_pred, tree_pred = svm_model.predict(samples), tree_model.predict(samples)
label = {1: "positive", 0: "negative"}
for s, a, b in zip(samples, svm_pred, tree_pred):
    print(f"{s!r:55s} SVM: {label[a]:8s} | Tree: {label[b]}")

# %% [markdown]
# ## Summary
# Both classifiers learn sentiment from TF-IDF features. The SVM (linear, high-dimensional text) is the stronger and more stable model, while the decision tree is easier to explain but less accurate. The dataset is small and partly template-generated, so the overall scores are optimistic (the hand-written subset is the fairer test); for real projects use a larger dataset such as IMDB reviews.
