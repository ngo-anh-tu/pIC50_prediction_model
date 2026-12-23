"""
Khẳng định MỌI cấu hình mà S8 đánh giá đều chạy trên CÙNG MỘT tập mid.

Doc S4, chính sách thiếu dữ liệu: "mọi nhánh ở S8 đánh giá trên cùng một tập phân
tử. Với chất không dock được, điền đặc trưng 3D bằng giá trị thiếu và thêm một cột
cờ nhị phân dock_failed."

Lý do: chất dock hỏng KHÔNG thiếu ngẫu nhiên (phân tử lớn, nhiều liên kết quay).
Loại chúng khỏi nhánh 3D mà giữ ở nhánh 2D là so sánh hai tập khác nhau, và phép
so sánh MẤT HIỆU LỰC.

Từ khi S7 tách thành hai họ, điều kiện này còn một vế nữa. Doc S8: họ B "sinh dự
đoán out-of-fold trên ĐÚNG CÁC FOLD ĐÓ và ĐÚNG TẬP MID ĐÓ, nên Δ so với nhánh A
tính được y hệt và đứng chung một bảng". Hai họ chạy bằng hai lệnh khác nhau, có
thể cách nhau nhiều ngày, nên file này cũng khẳng định chúng không lệch nhau.

Chạy: pytest tests/test_same_subset.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import common as C  # noqa: E402

REPORTS = ROOT / "reports"
OOF = REPORTS / "predictions_oof.csv"
OOF_A = REPORTS / "predictions_oof_a.csv"
OOF_B = REPORTS / "predictions_oof_b.csv"
FEATURES = ROOT / "features"


@pytest.fixture(scope="module")
def oof():
    if not OOF.exists():
        pytest.skip(f"Chưa có {OOF} — chạy S8 trước")
    import pandas as pd
    return pd.read_csv(OOF)


def test_all_branches_predict_every_row(oof):
    """Không nhánh nào được bỏ trống dự đoán ở bất kỳ hàng nào.

    Cấu hình họ B CHƯA CHẠY thì không có cột trong file này — S8 loại cột toàn NaN
    và ghi vào `configs_not_run`. Một cột đã có mặt thì phải đầy.
    """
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


def test_two_families_share_mids_and_folds():
    """Họ A và họ B phải cùng tập mid VÀ cùng cách gán fold.

    Lệch fold là lỗi nguy hiểm hơn lệch mid: nó không làm hỏng hàng nào, chỉ làm
    hai cột Δ trong bảng S8 đo hai đại lượng khác nhau mà bảng vẫn in ra đẹp.
    """
    if not (OOF_A.exists() and OOF_B.exists()):
        pytest.skip("Cần cả hai file dự đoán của hai họ")
    import pandas as pd
    a, b = pd.read_csv(OOF_A), pd.read_csv(OOF_B)
    assert list(a["mid"]) == list(b["mid"]), (
        "Hai họ khác tập mid hoặc khác thứ tự hàng. Nguyên nhân thường gặp: chạy "
        "một họ với --limit còn họ kia không."
    )
    assert list(a["fold"]) == list(b["fold"]), (
        "Hai họ gán fold khác nhau cho cùng một chất. Cả hai phải lấy fold từ "
        "common.load_train_frame()."
    )


def test_fold_fingerprint_matches_across_families():
    """Hai họ phải ghi cùng một fold_fingerprint trong file meta của chúng."""
    fa, fb = REPORTS / "s7_model_a.json", REPORTS / "s7_model_b.json"
    if not (fa.exists() and fb.exists()):
        pytest.skip("Cần meta của cả hai họ")
    pa = json.loads(fa.read_text()).get("fold_fingerprint")
    pb = json.loads(fb.read_text()).get("fold_fingerprint")
    assert pa and pb and pa == pb, (
        f"fold_fingerprint lệch: họ A {pa}, họ B {pb}. Hai họ không chạy trên cùng "
        f"khung CV nên Δ của chúng không so được với nhau."
    )


def test_train_frame_is_deterministic():
    """load_train_frame() gọi hai lần phải cho cùng fold — nếu không, mọi so sánh
    giữa hai họ đều vô nghĩa vì chúng chạy ở hai thời điểm khác nhau."""
    split = ROOT / C.load_config()["paths"]["raw_split"]
    if not split.exists():
        pytest.skip(f"Chưa có {split}")
    first = C.load_train_frame(limit=400)
    second = C.load_train_frame(limit=400)
    assert first.fold_fingerprint == second.fold_fingerprint
    assert first.folds == second.folds


def test_family_b_unrun_configs_are_recorded():
    """Cấu hình họ B chưa chạy phải được GHI LÀ CHƯA CHẠY kèm lý do.

    Doc S9: "một cấu hình chưa chạy thì ghi là chưa chạy, KHÔNG TẠO FILE TRỐNG."
    Im lặng bỏ qua một cấu hình cũng là một dạng file rỗng.
    """
    meta = REPORTS / "s7_model_b.json"
    if not meta.exists():
        pytest.skip("Họ B chưa chạy lần nào")
    configs = json.loads(meta.read_text()).get("configs", {})
    assert configs, "s7_model_b.json không ghi trạng thái cấu hình nào"
    for code, st in configs.items():
        assert st.get("state") in ("da_chay", "chua_chay"), f"{code}: trạng thái lạ"
        if st["state"] == "chua_chay":
            assert st.get("reason"), (
                f"{code} ghi là chưa chạy nhưng KHÔNG nêu lý do. Lý do mới là thứ "
                f"cho biết cần cài gì hay chạy stage nào trước."
            )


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
