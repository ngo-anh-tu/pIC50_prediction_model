"""
Khẳng định MỌI nhánh S7 đánh giá trên CÙNG MỘT tập mid.

Doc S4, chính sách thiếu dữ liệu: "mọi nhánh ở S7 đánh giá trên cùng một tập phân
tử. Với chất không dock được, điền đặc trưng 3D bằng giá trị thiếu và thêm một cột
cờ nhị phân dock_failed."

Lý do: chất dock hỏng KHÔNG thiếu ngẫu nhiên (phân tử lớn, nhiều liên kết quay).
Loại chúng khỏi nhánh 3D mà giữ ở nhánh 2D là so sánh hai tập khác nhau, và phép
so sánh MẤT HIỆU LỰC.

Chạy: pytest tests/test_same_subset.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import common as C  # noqa: E402

OOF = ROOT / "reports" / "predictions_oof.csv"
FEATURES = ROOT / "features"


@pytest.fixture(scope="module")
def oof():
    if not OOF.exists():
        pytest.skip(f"Chưa có {OOF} — chạy S7 trước")
    import pandas as pd
    return pd.read_csv(OOF)


def test_all_branches_predict_every_row(oof):
    """Không nhánh nào được bỏ trống dự đoán ở bất kỳ hàng nào."""
    pred_cols = [c for c in oof.columns if c.startswith("pred_")]
    assert pred_cols, "Không có cột pred_* nào trong predictions_oof.csv"
    for col in pred_cols:
        n_missing = int(oof[col].isna().sum())
        assert n_missing == 0, (
            f"Nhánh {col} thiếu dự đoán ở {n_missing} hàng. Mọi nhánh phải đánh giá "
            f"trên CÙNG tập mid; chất dock hỏng điền NaN đặc trưng chứ không bị loại."
        )


def test_branches_share_identical_mid_set(oof):
    """Tập mid phải giống hệt nhau giữa các nhánh (suy ra từ việc không có NaN)."""
    pred_cols = [c for c in oof.columns if c.startswith("pred_")]
    mid_sets = {c: set(oof.loc[oof[c].notna(), "mid"]) for c in pred_cols}
    reference = next(iter(mid_sets.values()))
    for col, s in mid_sets.items():
        assert s == reference, (
            f"Nhánh {col} đánh giá trên tập mid khác: thừa {len(s - reference)}, "
            f"thiếu {len(reference - s)}"
        )


def test_no_duplicate_mid(oof):
    dup = oof["mid"].duplicated().sum()
    assert dup == 0, f"{dup} mid trùng trong predictions_oof.csv"


def test_feature_blocks_cover_same_mids():
    """Các khối đặc trưng phải phủ cùng tập mid; thiếu thì điền NaN, không bỏ hàng."""
    blocks = {
        p.stem: p for p in FEATURES.glob("*.parquet")
    }
    if len(blocks) < 2:
        pytest.skip("Chưa đủ khối đặc trưng để so sánh")
    import pandas as pd
    index_sets = {name: set(pd.read_parquet(p).index) for name, p in blocks.items()}
    reference_name, reference = next(iter(index_sets.items()))
    for name, s in index_sets.items():
        assert s == reference, (
            f"Khối {name} phủ tập mid khác khối {reference_name}: "
            f"thừa {len(s - reference)}, thiếu {len(reference - s)}"
        )


def test_dock_failed_flag_exists_when_failures_recorded():
    """Có failures.csv thì phải có cờ dock_failed trong đặc trưng."""
    failures = ROOT / "docking" / "failures.csv"
    if not failures.exists():
        pytest.skip("Chưa có docking/failures.csv")
    import pandas as pd
    if not len(pd.read_csv(failures)):
        pytest.skip("Không có thất bại nào được ghi")
    cols = set()
    for p in FEATURES.glob("*.parquet"):
        cols |= set(pd.read_parquet(p).columns)
    assert any("dock_failed" in c for c in cols), (
        "docking/failures.csv có thất bại nhưng không khối đặc trưng nào có cờ "
        "dock_failed. HistGBM cần cờ này để phân biệt 'thiếu' với 'bằng 0'."
    )
