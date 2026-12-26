"""Mốc so sánh: TF-IDF + hồi quy logistic, chạy nhanh trên CPU."""

import argparse
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from cau_hinh import NHAN, thu_muc_du_lieu

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--so_nhan", type=int, choices=(2, 3), default=2)
    so_nhan = p.parse_args().so_nhan

    bang = {t: pd.read_csv(thu_muc_du_lieu(so_nhan) / f"{t}.csv", encoding="utf-8-sig") for t in ("train", "test", "test_tgdd")}
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
    model = LogisticRegression(max_iter=500, alpha=1 / 3, class_weight="balanced")
    model.fit(tfidf.fit_transform(bang["train"]["text"]), bang["train"]["label"])
    for ten in ("test", "test_tgdd"):
        that = bang[ten]["label"]
        doan = model.predict(tfidf.transform(bang[ten]["text"]))
        tung_nhan = dict(zip(NHAN[so_nhan].values(), f1_score(that, doan, average=None).round(3).tolist()))
        print(f"{ten:10} accuracy {accuracy_score(that, doan):.4f} | macro-F1 {f1_score(that, doan, average='macro'):.4f} | {tung_nhan}")
