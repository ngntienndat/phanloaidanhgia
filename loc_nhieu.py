"""Lọc nhãn nhiễu trong các câu 3 sao, ghi vào du_lieu_3_nhan_loc/.

Bản 2 nhãn chưa từng học câu 3 sao nào, nên dùng nó để soi nhóm này:
- gần như chắc chắn là chê  -> đổi nhãn thành chê;
- gần như chắc chắn là khen -> bỏ ra, vì đọc thử thấy nhóm này còn lẫn câu hỏi và góp ý.
Chỉ sửa tập train và val. Các tập kiểm tra được giữ nguyên.
"""

import shutil
import sys

import pandas as pd
import torch
from transformers import pipeline

from cau_hinh import NHAN, thu_muc_du_lieu, thu_muc_loc, thu_muc_mo_hinh

CHE_KHI_DUOI = 0.05
BO_KHI_TREN = 0.99


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    phan_loai = pipeline(
        "text-classification", model=str(thu_muc_mo_hinh(2)), device=0 if torch.cuda.is_available() else -1
    )
    dich = thu_muc_loc("du_lieu")
    dich.mkdir(exist_ok=True)
    for ten in ("train", "val"):
        df = pd.read_csv(thu_muc_du_lieu(3) / f"{ten}.csv", encoding="utf-8-sig")
        ba_sao = df[df["label"] == 1]
        # Xếp theo độ dài để các câu trong cùng một lượt ít phải đệm.
        ba_sao = ba_sao.iloc[ba_sao["text"].str.len().argsort()]
        kq = phan_loai(ba_sao["text"].tolist(), top_k=None, truncation=True, batch_size=128)
        khen = pd.Series([next(x["score"] for x in k if x["label"] == "Khen") for k in kq], index=ba_sao.index)

        la_che, bo = khen.index[khen < CHE_KHI_DUOI], khen.index[khen > BO_KHI_TREN]
        df.loc[la_che, "label"] = 0
        df = df.drop(index=bo)
        df.to_csv(dich / f"{ten}.csv", index=False, encoding="utf-8-sig")
        dem = " | ".join(f"{NHAN[3][i]} {(df.label == i).sum()}" for i in range(3))
        print(f"{ten}: {len(ba_sao)} câu 3 sao, đổi thành chê {len(la_che)}, bỏ {len(bo)} -> {dem}")
    for ten in ("test", "test_tgdd"):
        shutil.copy(thu_muc_du_lieu(3) / f"{ten}.csv", dich / f"{ten}.csv")


if __name__ == "__main__":
    main()
