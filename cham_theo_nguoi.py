"""Chấm số sao và hai mô hình theo nhãn người gán. Chạy được cả khi mới gán một phần."""

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from transformers import pipeline

from cau_hinh import NHAN, thu_muc_loc, thu_muc_mo_hinh
from chon_cau import TEP
from tach_tu import chuan_hoa


def du_doan(mo_hinh: Path, cau: list[str]) -> list[str]:
    phan_loai = pipeline("text-classification", model=str(mo_hinh), device=0 if torch.cuda.is_available() else -1)
    return [k["label"] for k in phan_loai([chuan_hoa(c) for c in cau], truncation=True, batch_size=32)]


def in_diem(ten: str, df: pd.DataFrame, cot: str, nhan: list[str]) -> None:
    that, doan, ts = df["nhan_nguoi"], df[cot], df["trong_so"]
    tung_nhan = f1_score(that, doan, labels=nhan, average=None, sample_weight=ts, zero_division=0)
    print(f"\n{ten} ({len(df)} câu)")
    print(f"  accuracy {accuracy_score(that, doan, sample_weight=ts):.1%} | macro-F1 {tung_nhan.mean():.1%}")
    print("  F1 từng nhãn: " + ", ".join(f"{n} {f:.1%}" for n, f in zip(nhan, tung_nhan)))
    print("  Số câu (hàng: người gán, cột: dự đoán)")
    print(pd.DataFrame(confusion_matrix(that, doan, labels=nhan), nhan, nhan).to_string())


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--tep", type=Path, default=TEP)
    tep = p.parse_args().tep

    ba_nhan, hai_nhan = list(NHAN[3].values()), list(NHAN[2].values())
    df = pd.read_csv(tep, encoding="utf-8-sig", keep_default_na=False)
    tong = len(df)
    df = df[df["nhan_nguoi"].isin(ba_nhan)].copy()
    print(f"Dùng {len(df)}/{tong} câu đã gán (không tính câu bỏ qua). Điểm có trọng số theo tỉ lệ thật của dữ liệu.")
    if df.empty:
        raise SystemExit("Chưa có câu nào được gán. Hãy chạy: python gan_nhan.py")
    if len(df) < 200:
        print("Lưu ý: còn ít câu, điểm có thể dao động mạnh.")

    df["theo_sao"] = df["nhan_theo_sao"].map(NHAN[3])
    df["ban_3_nhan"] = du_doan(thu_muc_mo_hinh(3), df["text"].tolist())
    df["ban_2_nhan"] = du_doan(thu_muc_mo_hinh(2), df["text"].tolist())

    in_diem("Nhãn suy từ số sao", df, "theo_sao", ba_nhan)
    in_diem("Mô hình 3 nhãn", df, "ban_3_nhan", ba_nhan)
    if (thu_muc_loc("mo_hinh") / "config.json").exists():
        df["ban_loc"] = du_doan(thu_muc_loc("mo_hinh"), df["text"].tolist())
        in_diem("Mô hình 3 nhãn, đã lọc nhiễu", df, "ban_loc", ba_nhan)
    ro_y = df[df["nhan_nguoi"].isin(hai_nhan)]
    if not ro_y.empty:
        in_diem("Mô hình 2 nhãn, chỉ tính câu người gán là khen hoặc chê", ro_y, "ban_2_nhan", hai_nhan)


if __name__ == "__main__":
    main()
