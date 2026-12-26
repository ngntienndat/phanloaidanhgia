"""Chọn 300 câu để người gán nhãn lại theo nội dung, ghi vào nhan_nguoi/cau.csv.

- Chỉ lấy câu mà cả bản 2 nhãn và bản 3 nhãn chưa từng thấy khi huấn luyện.
- Một nửa là câu 3 sao vì đây là nhóm khó nhất; cột trong_so bù lại việc lấy lệch này khi chấm điểm.
"""

import sys

import pandas as pd

from cau_hinh import GOC, thu_muc_du_lieu

TEP = GOC / "nhan_nguoi" / "cau.csv"
SO_CAU = {0: 75, 1: 150, 2: 75}  # chê, trung tính, khen (tính theo số sao)
SEED = 42


def doc(so_nhan: int, ten: str) -> pd.DataFrame:
    df = pd.read_csv(thu_muc_du_lieu(so_nhan) / f"{ten}.csv", encoding="utf-8-sig")
    return df.assign(khoa=df["text"].str.lower())


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if TEP.exists():
        raise SystemExit(f"{TEP} đã có. Mình không ghi đè để tránh mất nhãn bạn đã gán.")

    da_hoc = {k for n in (2, 3) for t in ("train", "val") for k in doc(n, t)["khoa"]}
    ung_vien = pd.concat([doc(3, "test"), doc(3, "test_tgdd")], ignore_index=True)
    ung_vien = ung_vien[~ung_vien["khoa"].isin(da_hoc)]

    phan = []
    for nhan, n in SO_CAU.items():
        nhom = ung_vien[ung_vien["label"] == nhan]
        phan.append(nhom.sample(n, random_state=SEED).assign(trong_so=len(nhom) / n))
    cau = pd.concat(phan).sample(frac=1, random_state=SEED).rename(columns={"label": "nhan_theo_sao"})
    cau["nhan_nguoi"] = ""

    TEP.parent.mkdir(exist_ok=True)
    cau[["text", "rating", "source", "nhan_theo_sao", "trong_so", "nhan_nguoi"]].to_csv(
        TEP, index=False, encoding="utf-8-sig"
    )
    print(f"Đã ghi {len(cau)} câu vào {TEP} (chọn từ {len(ung_vien)} câu chưa từng học)")


if __name__ == "__main__":
    main()
