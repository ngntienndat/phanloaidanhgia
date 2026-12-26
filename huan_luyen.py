"""Huấn luyện ViSoBERT phân loại đánh giá sản phẩm, rồi chấm điểm trên hai tập kiểm tra.

Chạy thử nhanh:  python huan_luyen.py --so_mau 500 --thu_muc mo_hinh_thu
Bản 2 nhãn:      python huan_luyen.py
Bản 3 nhãn:      python huan_luyen.py --so_nhan 3 --can_bang
Bản lọc nhiễu:   python huan_luyen.py --loc_nhieu
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from cau_hinh import NHAN, thu_muc_du_lieu, thu_muc_loc, thu_muc_mo_hinh
from tach_tu import MO_HINH_GOC, tao_tokenizer


def tinh_diem(ket_qua) -> dict:
    logits, nhan = ket_qua
    du_doan = np.argmax(logits, axis=-1)
    so_nhan = logits.shape[-1]
    tung_nhan = f1_score(nhan, du_doan, average=None, labels=range(so_nhan))
    ten = ["che", "khen"] if so_nhan == 2 else ["che", "trung_tinh", "khen"]
    return {
        "accuracy": accuracy_score(nhan, du_doan),
        "f1_macro": f1_score(nhan, du_doan, average="macro"),
        **{f"f1_{t}": float(f) for t, f in zip(ten, tung_nhan)},
    }


def tao_ham_loi(nhan: np.ndarray, so_nhan: int):
    """Nhãn càng ít câu thì lỗi càng nặng, để mô hình không bỏ qua nhãn hiếm."""
    dem = np.bincount(nhan, minlength=so_nhan)
    trong_so = torch.tensor(len(nhan) / (so_nhan * dem), dtype=torch.float32)

    def ham_loi(outputs, labels, num_items_in_batch=None):
        logits = outputs["logits"].float()
        return torch.nn.functional.cross_entropy(logits, labels, weight=trong_so.to(logits.device))

    return ham_loi


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--so_nhan", type=int, choices=(2, 3), default=2)
    p.add_argument("--can_bang", action="store_true", help="tăng trọng số cho nhãn ít câu")
    p.add_argument("--loc_nhieu", action="store_true", help="bản 3 nhãn, có tăng trọng số, học từ dữ liệu đã lọc")
    p.add_argument("--so_mau", type=int, help="chỉ dùng ngần này câu mỗi tập, để chạy thử")
    p.add_argument("--so_epoch", type=float, default=2)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--thu_muc", type=Path, help="nơi lưu mô hình")
    a = p.parse_args()
    if a.loc_nhieu:
        a.so_nhan, a.can_bang = 3, True
    du_lieu = thu_muc_loc("du_lieu") if a.loc_nhieu else thu_muc_du_lieu(a.so_nhan)
    a.thu_muc = a.thu_muc or (thu_muc_loc("mo_hinh") if a.loc_nhieu else thu_muc_mo_hinh(a.so_nhan))
    nhan = NHAN[a.so_nhan]

    set_seed(42)
    tokenizer = tao_tokenizer()

    bang, tap = {}, {}
    for ten in ("train", "val", "test", "test_tgdd"):
        df = pd.read_csv(du_lieu / f"{ten}.csv", encoding="utf-8-sig")
        if a.so_mau:
            df = df.sample(min(a.so_mau, len(df)), random_state=42).reset_index(drop=True)
        bang[ten] = df
        tap[ten] = Dataset.from_pandas(df[["text", "label"]]).map(
            lambda x: tokenizer(x["text"], truncation=True), batched=True, remove_columns=["text"]
        )

    model = AutoModelForSequenceClassification.from_pretrained(
        MO_HINH_GOC, num_labels=a.so_nhan, id2label=nhan, label2id={v: k for k, v in nhan.items()}
    )

    co_gpu = torch.cuda.is_available()
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(a.thu_muc / "checkpoints"),
            num_train_epochs=a.so_epoch,
            learning_rate=a.lr,
            per_device_train_batch_size=a.batch,
            per_device_eval_batch_size=128,
            weight_decay=0.01,
            warmup_steps=0.1,
            bf16=co_gpu and torch.cuda.is_bf16_supported(),
            train_sampling_strategy="group_by_length",
            eval_strategy="epoch",
            save_strategy="epoch",
            save_only_model=True,
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="f1_macro",
            logging_steps=100,
            report_to="none",
            seed=42,
        ),
        train_dataset=tap["train"],
        eval_dataset=tap["val"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=tinh_diem,
        compute_loss_func=tao_ham_loi(bang["train"]["label"].to_numpy(), a.so_nhan) if a.can_bang else None,
    )
    trainer.train()

    trainer.save_model(str(a.thu_muc))
    tokenizer.save_pretrained(str(a.thu_muc))

    # "group_by_length" cũng xáo thứ tự khi dự đoán, nên phải tắt để dự đoán khớp từng dòng.
    trainer.args.train_sampling_strategy = "random"
    tong_ket = {}
    for ten in ("val", "test", "test_tgdd"):
        kq = trainer.predict(tap[ten])
        if not np.array_equal(kq.label_ids, bang[ten]["label"].to_numpy()):
            raise RuntimeError("Thứ tự dự đoán không khớp với dữ liệu, điểm số sẽ sai.")
        xac_suat = torch.softmax(torch.tensor(kq.predictions).float(), -1).numpy()
        du_doan = xac_suat.argmax(-1)
        df = bang[ten]
        diem = tinh_diem((kq.predictions, df["label"].to_numpy()))
        diem["ma_tran_nham_lan"] = confusion_matrix(df["label"], du_doan).tolist()
        tong_ket[ten] = diem

        df = df.assign(du_doan=du_doan, do_tin_cay=xac_suat.max(-1).round(4))
        sai = df[df["label"] != df["du_doan"]].sort_values("do_tin_cay", ascending=False)
        sai.to_csv(a.thu_muc / f"cau_sai_{ten}.csv", index=False, encoding="utf-8-sig")

    (a.thu_muc / "ket_qua.json").write_text(json.dumps(tong_ket, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(tong_ket, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
