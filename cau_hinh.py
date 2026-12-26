"""Tên nhãn và thư mục dùng chung cho bản 2 nhãn và bản 3 nhãn."""

from pathlib import Path

GOC = Path(__file__).parent
NHAN = {
    2: {0: "Chê", 1: "Khen"},
    3: {0: "Chê", 1: "Trung tính", 2: "Khen"},
}


def thu_muc_du_lieu(so_nhan: int) -> Path:
    return GOC / ("du_lieu" if so_nhan == 2 else "du_lieu_3_nhan")


def thu_muc_mo_hinh(so_nhan: int) -> Path:
    return GOC / ("mo_hinh" if so_nhan == 2 else "mo_hinh_3_nhan")


def thu_muc_loc(loai: str) -> Path:
    """Bản 3 nhãn đã lọc nhiễu; loai là "du_lieu" hoặc "mo_hinh"."""
    return GOC / f"{loai}_3_nhan_loc"
