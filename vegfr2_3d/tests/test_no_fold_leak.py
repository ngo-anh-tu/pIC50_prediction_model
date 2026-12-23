"""
Khẳng định KHÔNG scaffold nào nằm ở hai fold.

Doc S8: "khẳng định không có scaffold nào nằm ở hai fold". Scaffold vắt qua fold
làm RMSE của CV lạc quan giả tạo, và vì ngưỡng phán quyết suy ra từ chính RMSE
đó nên sai số lan ra toàn bộ kết luận.

Chạy: pytest tests/test_no_fold_leak.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import common as C  # noqa: E402


@pytest.fixture(scope="module")
def train_set():
    import pandas as pd
    cfg = C.load_config()
    path = ROOT / cfg["paths"]["raw_split"]
    if not path.exists():
        pytest.skip(f"Chưa có {path}")
    df = pd.read_csv(path)
    return df[df["split"] == "train"].reset_index(drop=True), cfg


def test_make_cv_folds_no_leak_synthetic():
    """Chốt trên dữ liệu tổng hợp: mọi chất cùng scaffold phải cùng fold."""
    groups = [f"s{i % 53}" for i in range(1000)]
    folds = C.make_cv_folds(groups, n_splits=5, seed=20261223)
    C.assert_no_fold_leak(groups, folds)
    by_group = {}
    for g, f in zip(groups, folds):
        by_group.setdefault(g, set()).add(f)
    assert all(len(v) == 1 for v in by_group.values())


def test_make_cv_folds_is_deterministic():
    """Cùng seed phải cho cùng fold. Fold đổi giữa các lần chạy thì Δ vô nghĩa."""
    groups = [f"s{i % 37}" for i in range(500)]
    a = C.make_cv_folds(groups, 5, 20261223)
    b = C.make_cv_folds(groups, 5, 20261223)
    assert a == b
    assert C.make_cv_folds(groups, 5, 999) != a, "seed khác phải cho fold khác"


def test_folds_are_balanced():
    """Fold lệch kích thước quá nhiều làm CI của bootstrap khó diễn giải."""
    groups = [f"s{i % 53}" for i in range(1000)]
    folds = C.make_cv_folds(groups, 5, 20261223)
    sizes = [folds.count(f) for f in range(5)]
    assert max(sizes) / min(sizes) < 1.5, f"fold lệch: {sizes}"


def test_no_scaffold_leak_on_real_train(train_set):
    """Chốt trên 7.444 chất train thật."""
    train, cfg = train_set
    scaffolds = [C.murcko_scaffold(s) or f"__none_{i}" for i, s in enumerate(train["smiles"])]
    folds = C.make_cv_folds(
        scaffolds, cfg["evaluation"]["cv"]["n_splits"], cfg["evaluation"]["cv"]["fold_seed"]
    )
    C.assert_no_fold_leak(scaffolds, folds)


def test_every_row_assigned_a_fold(train_set):
    train, cfg = train_set
    scaffolds = [C.murcko_scaffold(s) or f"__none_{i}" for i, s in enumerate(train["smiles"])]
    folds = C.make_cv_folds(scaffolds, cfg["evaluation"]["cv"]["n_splits"],
                            cfg["evaluation"]["cv"]["fold_seed"])
    assert len(folds) == len(train)
    assert all(0 <= f < cfg["evaluation"]["cv"]["n_splits"] for f in folds)
