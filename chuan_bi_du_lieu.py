"""Tải đánh giá sản phẩm, gán nhãn khen/chê theo số sao và chia tập dữ liệu.

- Bản 2 nhãn (mặc định): 1-2 sao -> chê, 4-5 sao -> khen, bỏ 3 sao. Ghi vào du_lieu/.
- Bản 3 nhãn (--so_nhan 3): thêm 3 sao -> trung tính. Ghi vào du_lieu_3_nhan/.
- Mỗi nội dung chỉ xuất hiện một lần, và chỉ trong một tập.
- Thế Giới Di Động được giữ riêng để thử mô hình trên một nguồn chưa từng học.
"""

import argparse
import sys

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

from cau_hinh import NHAN, thu_muc_du_lieu
from tach_tu import chuan_hoa

BO_DU_LIEU = "p-storm/vietnamese-electronics-product-reviews"
NGUON_HUAN_LUYEN = ["dienmayxanh", "tiki", "shopee"]
NGUON_KIEM_TRA_RIENG = "thegioididong"
SEED = 42


def gan_nhan(sao: int, so_nhan: int) -> int:
    if so_nhan == 2:
        return int(sao >= 4)
    return 0 if sao <= 2 else 1 if sao == 3 else 2


def tai(nguon: str, split: str, so_nhan: int) -> pd.DataFrame:
    df = load_dataset(BO_DU_LIEU, nguon, split=split).to_pandas()[["text", "rating", "source"]]
    df["text"] = df["text"].map(chuan_hoa)
    df["khoa"] = df["text"].str.lower()
    df = df[df["text"] != ""]
    if so_nhan == 2:
        df = df[df["rating"] != 3]
    df = df.copy()
    df["label"] = df["rating"].map(lambda sao: gan_nhan(sao, so_nhan))
    return df


def bo_trung(df: pd.DataFrame) -> pd.DataFrame:
    """Bỏ câu bị gán các nhãn khác nhau, rồi giữ một bản của mỗi câu."""
    mau_thuan = df.groupby("khoa")["label"].transform("nunique") > 1
    return df[~mau_thuan].drop_duplicates("khoa")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--so_nhan", type=int, choices=(2, 3), default=2)
    so_nhan = p.parse_args().so_nhan

    rieng = bo_trung(tai(NGUON_KIEM_TRA_RIENG, "eval", so_nhan))
    chung = bo_trung(pd.concat([tai(n, "train", so_nhan) for n in NGUON_HUAN_LUYEN], ignore_index=True))

    # Câu đã nằm trong tập Thế Giới Di Động thì không được dùng để học.
    chung = chung[~chung["khoa"].isin(set(rieng["khoa"]))]

    nhom = chung["source"] + chung["label"].astype(str)
    train, con_lai = train_test_split(chung, test_size=0.2, random_state=SEED, stratify=nhom)
    val, test = train_test_split(con_lai, test_size=0.5, random_state=SEED, stratify=nhom[con_lai.index])

    thu_muc = thu_muc_du_lieu(so_nhan)
    thu_muc.mkdir(exist_ok=True)
    for ten, df in {"train": train, "val": val, "test": test, "test_tgdd": rieng}.items():
        df[["text", "label", "rating", "source"]].to_csv(thu_muc / f"{ten}.csv", index=False, encoding="utf-8-sig")
        dem = " | ".join(f"{NHAN[so_nhan][i]} {(df.label == i).sum():6}" for i in range(so_nhan))
        print(f"{ten:10} {len(df):6} câu | {dem}")


if __name__ == "__main__":
    main()
