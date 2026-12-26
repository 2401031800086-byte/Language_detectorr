import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv("dataset.csv")

def build():
    return make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3)),
                         MultinomialNB(alpha=0.1))

def accuracy():
    a, b, c, d = train_test_split(df.text, df.language, test_size=0.2,
                                  stratify=df.language, random_state=42)
    return accuracy_score(d, build().fit(a, c).predict(b))

if __name__ == "__main__":
    print(f"Test accuracy: {accuracy():.0%}")
