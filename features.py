import string
import pandas as pd

NUMERIC = ["publish_hour", "is_weekend", "title_length", "title_word_count",
           "uppercase_ratio", "punctuation_count", "tag_count", "description_length"]
CATEGORICAL = ["category_name", "publish_day"]
FEATURES = NUMERIC + CATEGORICAL + ["title", "tags_text"]

def make_features(df):
    """Same feature steps for Colab training and the Streamlit app."""
    df = df.copy()  # work on a copy
    df["title"] = df["title"].fillna("").astype(str)
    df["description"] = df["description"].fillna("").astype(str)
    tags = df["tags"].fillna("").astype(str).replace("[None]", "")
    df["tags_text"] = tags.str.replace("|", " ", regex=False)  # tags as plain text
    df["tag_count"] = tags.apply(lambda t: len([x for x in t.split("|") if x.strip()]))  # number of tags
    df["title_length"] = df["title"].str.len()
    df["title_word_count"] = df["title"].str.split().str.len()
    df["uppercase_ratio"] = df["title"].apply(lambda t: sum(c.isupper() for c in t) / max(len(t), 1))  # share of capital letters
    df["punctuation_count"] = df["title"].apply(lambda t: sum(c in string.punctuation for c in t))
    df["description_length"] = df["description"].str.len()
    df["is_weekend"] = df["publish_day"].isin(["Saturday", "Sunday"]).astype(int)  # 1 for Saturday or Sunday
    return df
