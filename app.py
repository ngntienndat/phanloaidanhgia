"""Trang web demo: nhập đánh giá sản phẩm, xem mô hình đoán khen, chê hay trung tính.

Bản 3 nhãn:  python app.py
Bản 2 nhãn:  python app.py --so_nhan 2
"""

import argparse
from collections import Counter
from pathlib import Path

import gradio as gr
import pandas as pd
import torch
from transformers import pipeline

from cau_hinh import NHAN, thu_muc_mo_hinh
from tach_tu import chuan_hoa

NGUONG_CHAC_CHAN = 0.8
VI_DU = [
    "Sản phẩm rất tốt, giao hàng nhanh, đóng gói cẩn thận",
    "máy ko xài dc, thất vọng quá, đừng mua",
    "Dùng 2 tuần là pin chai, gọi bảo hành thì không ai nghe máy",
    "Hơi ồn một chút nhưng hút rất mạnh, đáng tiền",
    "Dùng tạm được, tiền nào của nấy",
]


def tao_giao_dien(thu_muc: Path) -> gr.Blocks:
    """Số nhãn được đọc từ chính mô hình, nên giao diện luôn khớp với mô hình."""
    phan_loai = pipeline("text-classification", model=str(thu_muc), device=0 if torch.cuda.is_available() else -1)

    cac_nhan = [phan_loai.model.config.id2label[i] for i in range(phan_loai.model.config.num_labels)]

    def du_doan(cau: list[str]) -> list[dict[str, float]]:
        kq = phan_loai([chuan_hoa(c) for c in cau], top_k=None, truncation=True, batch_size=32)
        return [{x["label"]: x["score"] for x in k} for k in kq]

    def mot_cau(text: str):
        if not text or not text.strip():
            return None, "Bạn hãy nhập một đánh giá."
        diem = du_doan([text])[0]
        chac = max(diem.values()) >= NGUONG_CHAC_CHAN
        return diem, "" if chac else "Mô hình chưa chắc chắn về câu này, bạn nên tự đọc lại."

    def nhieu_cau(text: str):
        cau = [c.strip() for c in (text or "").splitlines() if c.strip()]
        if not cau:
            return "Bạn hãy dán ít nhất một đánh giá.", None
        diem = du_doan(cau)
        nhan = [max(d, key=d.get) for d in diem]
        bang = pd.DataFrame(
            {"Đánh giá": cau, "Kết quả": nhan, "Độ tin cậy": [f"{max(d.values()):.0%}" for d in diem]}
        )
        dem = Counter(nhan)
        tom_tat = ", ".join(f"{dem[t]} {t.lower()}" for t in cac_nhan)
        return f"**{tom_tat}** trên tổng số {len(cau)} đánh giá.", bang

    with gr.Blocks(title="Phân loại đánh giá sản phẩm", analytics_enabled=False) as demo:
        gr.Markdown("# Phân loại đánh giá sản phẩm\nCác mức: " + ", ".join(cac_nhan) + ".")
        with gr.Tab("Một đánh giá"):
            o_nhap = gr.Textbox(label="Đánh giá sản phẩm", lines=3, placeholder="Ví dụ: hàng đẹp, dùng ổn")
            nut = gr.Button("Phân loại", variant="primary")
            ket_qua = gr.Label(label="Kết quả")
            ghi_chu = gr.Markdown()
            gr.Examples(VI_DU, inputs=o_nhap)
            gr.on([nut.click, o_nhap.submit], mot_cau, o_nhap, [ket_qua, ghi_chu], api_name="mot_cau")
        with gr.Tab("Nhiều đánh giá"):
            o_nhieu = gr.Textbox(label="Mỗi dòng một đánh giá", lines=8)
            nut_nhieu = gr.Button("Phân loại tất cả", variant="primary")
            tom_tat = gr.Markdown()
            bang = gr.Dataframe(headers=["Đánh giá", "Kết quả", "Độ tin cậy"], wrap=True, interactive=False)
            nut_nhieu.click(nhieu_cau, o_nhieu, [tom_tat, bang], api_name="nhieu_cau")
    return demo


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--so_nhan", type=int, choices=tuple(NHAN), default=3)
    p.add_argument("--thu_muc", type=Path, help="dùng mô hình ở thư mục khác")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()
    a.thu_muc = a.thu_muc or thu_muc_mo_hinh(a.so_nhan)
    if not (a.thu_muc / "config.json").exists():
        lenh = "python huan_luyen.py" + (" --so_nhan 3 --can_bang" if a.so_nhan == 3 else "")
        raise SystemExit(f"Chưa có mô hình ở {a.thu_muc}. Hãy chạy: {lenh}")
    tao_giao_dien(a.thu_muc).launch(server_name="127.0.0.1", server_port=a.port)
