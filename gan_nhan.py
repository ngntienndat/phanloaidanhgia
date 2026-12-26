"""Trang web để gán nhãn từng câu. Mỗi lần bấm là lưu ngay, tắt đi mở lại vẫn làm tiếp được."""

import argparse
import os
from pathlib import Path

import gradio as gr
import pandas as pd

from cau_hinh import NHAN
from chon_cau import TEP

BO_QUA = "Bỏ qua"


def doc(tep: Path) -> pd.DataFrame:
    return pd.read_csv(tep, encoding="utf-8-sig", dtype={"nhan_nguoi": str}, keep_default_na=False)


def luu(df: pd.DataFrame, tep: Path) -> None:
    tam = tep.with_suffix(".tam")
    df.to_csv(tam, index=False, encoding="utf-8-sig")
    os.replace(tam, tep)


def cau_tiep(df: pd.DataFrame) -> int:
    """Vị trí câu đầu tiên chưa gán; bằng len(df) nếu đã xong."""
    trong = (df["nhan_nguoi"] == "").to_numpy()
    return int(trong.argmax()) if trong.any() else len(df)


def tao_giao_dien(tep: Path) -> gr.Blocks:
    def hien(df: pd.DataFrame, i: int):
        tien_do = f"Đã gán **{(df['nhan_nguoi'] != '').sum()}/{len(df)}** câu."
        if i >= len(df):
            return i, "Đã xong. Hãy chạy: python cham_theo_nguoi.py", tien_do
        cu = df["nhan_nguoi"].iloc[i]
        return i, df["text"].iloc[i], tien_do + (f" Câu này đang có nhãn: **{cu}**." if cu else "")

    def mo():
        df = doc(tep)
        return hien(df, cau_tiep(df))

    def gan(i: int, nhan: str):
        df = doc(tep)
        if i < len(df):
            df.loc[i, "nhan_nguoi"] = nhan
            luu(df, tep)
        return hien(df, cau_tiep(df))

    def lui(i: int):
        return hien(doc(tep), max(i - 1, 0))

    with gr.Blocks(title="Gán nhãn đánh giá", analytics_enabled=False) as demo:
        gr.Markdown(
            "# Người viết đang khen hay chê?\n"
            "- **Chê**: ý chính là không hài lòng.\n"
            "- **Khen**: ý chính là hài lòng, dù có góp ý nhỏ.\n"
            "- **Trung tính**: khen chê ngang nhau, bình thường, hoặc không nêu ý kiến.\n"
            "- **Bỏ qua**: câu vô nghĩa, không hiểu được."
        )
        vi_tri = gr.State(0)
        o_cau = gr.Textbox(label="Đánh giá", lines=5, interactive=False)
        with gr.Row():
            nut = [gr.Button(t, variant="primary") for t in NHAN[3].values()] + [gr.Button(BO_QUA)]
        nut_lui = gr.Button("Quay lại câu trước")
        tien_do = gr.Markdown()
        ra = [vi_tri, o_cau, tien_do]
        demo.load(mo, None, ra, api_name="mo")
        for n, ten_api in zip(nut, ("che", "trung_tinh", "khen", "bo_qua")):
            n.click(lambda i, nhan=n.value: gan(i, nhan), vi_tri, ra, api_name=ten_api, concurrency_id="ghi")
        nut_lui.click(lui, vi_tri, ra, api_name="lui")
    return demo


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tep", type=Path, default=TEP)
    p.add_argument("--port", type=int, default=7861)
    a = p.parse_args()
    if not a.tep.exists():
        raise SystemExit("Chưa có câu để gán. Hãy chạy: python chon_cau.py")
    tao_giao_dien(a.tep).launch(server_name="127.0.0.1", server_port=a.port)
