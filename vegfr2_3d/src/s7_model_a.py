"""
S7 họ A — đặc trưng rời đưa vào GBDT.

Doc S7: "IFP, scalar GNINA và đặc trưng 2D đưa vào HistGBM. NÓ KHÔNG KẾ THỪA ĐẦU
HỒI QUY CỦA GNINA; nó chỉ dùng các số đầu ra của GNINA làm cột đặc trưng. Rẻ,
nhanh, khó overfit."

Sáu cấu hình đặc trưng, KHÔNG phải sáu ứng viên ngang hàng (doc S8):

| Nhánh | Đặc trưng                              | Vai trò                     |
| A | 2D (ECFP4 2048 + descriptor)               | MÔ HÌNH. Baseline, mọi Δ so |
| B | 2D + IFP_in + IFP_out + IFP_delta          | MÔ HÌNH. Câu hỏi chính      |
| C | Chỉ IFP                                    | chẩn đoán                   |
| D | 2D + IFP đã XÁO TRỘN HÀNG                  | chẩn đoán: đối chứng pha loãng |
| E | 2D + phần dư IFP sau khi hồi quy khỏi 2D   | chẩn đoán                   |
| F | 2D + scalar GNINA                          | MÔ HÌNH. Phép dò NHẠY NHẤT  |

Module này CHỈ sinh dự đoán out-of-fold. Mọi phép so sánh, bootstrap, phân tầng và
phán quyết nằm ở s8_evaluate.py. Tách như vậy vì CV tốn hàng chục phút còn phân
tích thì chạy đi chạy lại: một lỗi ở bước phân tích không được phép đòi dock lại.

RÒ RỈ BÊN TRONG FOLD — ba thứ phải fit BÊN TRONG từng fold train:
  1. ngưỡng cắt cột IFP tần suất thấp
  2. mô hình Ridge sinh phần dư cho nhánh E
  3. mọi chuẩn hóa
Nhánh D xáo trộn MỘT LẦN TOÀN CỤC với seed cố định, TRƯỚC CV, vì mục đích là phá
tương ứng chất-với-IFP ở mọi nơi.

Đầu ra: reports/predictions_oof_a.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from s0_audit import featurize_2d  # noqa: E402

REPORTS = C.REPO_ROOT / "reports"
FEATURE_DIR = C.REPO_ROOT / "features"
OOF_PATH = REPORTS / "predictions_oof_a.csv"

# Vai trò của từng nhánh. Doc S8: "Bảng kết quả phải TÁCH HAI NHÓM NÀY RA, không
# xếp chung một cột hạng" — bạn sẽ không bao giờ triển khai một mô hình chạy trên
# IFP đã xáo trộn.
BRANCH_SPEC = {
    "A": ("2D (ECFP4 + descriptor) — baseline", "mo_hinh"),
    "B": ("2D + IFP_in + IFP_out + IFP_delta — câu hỏi chính", "mo_hinh"),
    "C": ("Chỉ IFP — IFP tự nó mạnh đến đâu", "chan_doan"),
    "D": ("2D + IFP đã xáo trộn hàng — đối chứng pha loãng", "chan_doan"),
    "E": ("2D + phần dư IFP sau khi hồi quy khỏi 2D", "chan_doan"),
    "F": ("2D + scalar GNINA — phép dò nhạy nhất", "mo_hinh"),
}


def low_frequency_mask(X, min_freq: float):
    """Cột gần-hằng-số. Gọi BÊN TRONG từng fold train, không gọi trên toàn tập."""
    import numpy as np
    nz = (np.abs(np.nan_to_num(X)) > 1e-9).mean(axis=0)
    return (nz >= min_freq) & (nz <= 1 - min_freq / 10)


def ifp_residuals(X_ifp_train, X2d_train, X_ifp_apply, X2d_apply, alpha: float = 1.0):
    """Phần dư của IFP sau khi hồi quy khỏi 2D. Ridge FIT BÊN TRONG fold train.

    Doc, nguyên tắc thiết kế số 2: giới hạn số 10 của báo cáo v1 ghi rằng kết luận
    "phần độc lập không mang tín hiệu" là suy luận GIÁN TIẾP, chưa có phép đo
    trực tiếp. Nhánh E là phép đo trực tiếp đó.
    """
    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.impute import SimpleImputer

    imp = SimpleImputer(strategy="median")
    A_tr = imp.fit_transform(X2d_train)
    A_ap = imp.transform(X2d_apply)
    ridge = Ridge(alpha=alpha)
    ridge.fit(A_tr, np.nan_to_num(X_ifp_train))
    return (
        np.nan_to_num(X_ifp_train) - ridge.predict(A_tr),
        np.nan_to_num(X_ifp_apply) - ridge.predict(A_ap),
    )


def shuffle_ifp_globally(X_ifp, seed: int):
    """Nhánh D: xáo trộn HÀNG một lần toàn cục, TRƯỚC CV.

    Cùng số chiều, cùng phân phối biên, KHÔNG còn tín hiệu. Hiệu số giữa nhánh
    thật và nhánh xáo là ước lượng tín hiệu đã trừ pha loãng.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X_ifp))
    return X_ifp[perm]


def run_branch(
    branch: str, y, folds, X2d, X_ifp=None, X_scalars=None, cfg=None, weights=None,
):
    """Chạy một nhánh qua CV, trả về dự đoán out-of-fold cho mọi chất.

    Siêu tham số GBM giữ NGUYÊN qua mọi nhánh. Ba seed mô hình, fold cố định.
    """
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingRegressor

    ev = cfg["evaluation"]
    n_splits = ev["cv"]["n_splits"]
    min_freq = cfg["features"]["ifp"]["min_frequency"]
    oof_sum = np.zeros(len(y))

    for seed in ev["cv"]["model_seeds"]:
        oof = np.full(len(y), np.nan)
        for f in range(n_splits):
            tr, te = folds != f, folds == f

            if branch == "A":
                Xtr, Xte = X2d[tr], X2d[te]
            elif branch == "F":
                Xtr = np.hstack([X2d[tr], X_scalars[tr]])
                Xte = np.hstack([X2d[te], X_scalars[te]])
            else:
                # Cắt cột tần suất thấp BÊN TRONG fold train.
                keep = low_frequency_mask(X_ifp[tr], min_freq)
                I_tr, I_te = X_ifp[tr][:, keep], X_ifp[te][:, keep]
                if branch in ("B", "D"):
                    Xtr, Xte = np.hstack([X2d[tr], I_tr]), np.hstack([X2d[te], I_te])
                elif branch == "C":
                    Xtr, Xte = I_tr, I_te
                elif branch == "E":
                    R_tr, R_te = ifp_residuals(I_tr, X2d[tr], I_te, X2d[te])
                    Xtr, Xte = np.hstack([X2d[tr], R_tr]), np.hstack([X2d[te], R_te])
                else:
                    raise ValueError(f"nhánh lạ: {branch}")

            model = HistGradientBoostingRegressor(random_state=seed, **ev["model"]["params"])
            model.fit(Xtr, y[tr], sample_weight=None if weights is None else weights[tr])
            oof[te] = model.predict(Xte)
        oof_sum += oof
    return oof_sum / len(ev["cv"]["model_seeds"])


def load_feature_blocks(mids, requested: list[str]):
    """Nạp IFP và scalar, căn theo mid. Chất thiếu -> NaN, KHÔNG bỏ hàng.

    Doc S4, chính sách thiếu dữ liệu: chất dock hỏng KHÔNG thiếu ngẫu nhiên (phân
    tử lớn, nhiều liên kết quay). Loại chúng khỏi nhánh 3D mà giữ ở nhánh 2D là so
    sánh hai tập khác nhau, và phép so sánh MẤT HIỆU LỰC.
    """
    import numpy as np
    import pandas as pd

    X_ifp = X_scalars = None
    if any(b in ("B", "C", "D", "E") for b in requested):
        blocks = []
        for name in ("ifp_in", "ifp_out", "ifp_delta"):
            p = FEATURE_DIR / f"{name}.parquet"
            if not p.exists():
                raise FileNotFoundError(f"THIẾU {p} — chạy S5 trước.")
            blocks.append(pd.read_parquet(p).reindex(mids))
        X_ifp = np.hstack([b.to_numpy(float) for b in blocks])
    if "F" in requested:
        p = FEATURE_DIR / "gnina_scalars.parquet"
        if not p.exists():
            raise FileNotFoundError(f"THIẾU {p} — chạy S5 trước.")
        X_scalars = pd.read_parquet(p).reindex(mids).to_numpy(float)
    return X_ifp, X_scalars


def check_gate2() -> str | None:
    """CỔNG 2 phải đạt trước. Trả về lý do dừng, hoặc None nếu đi tiếp được."""
    gate2 = REPORTS / "gate2.md"
    if gate2.exists() and "**dung**" in gate2.read_text():
        return "CỔNG 2 phán quyết dừng: IFP dư thừa với topology y như WHIM và RDF."
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="S7 họ A — sáu cấu hình đặc trưng -> HistGBM")
    ap.add_argument("--branches", default="A,B,C,D,E,F")
    ap.add_argument("--limit", type=int, help="Chỉ dùng N chất đầu (chạy thử)")
    ap.add_argument("--ignore-gate2", action="store_true",
                    help="Chạy dù CỔNG 2 phán quyết dừng (CHỈ để gỡ lỗi)")
    args = ap.parse_args()

    cfg = C.load_config()

    if (stop := check_gate2()) and not args.ignore_gate2:
        print(f"DỪNG: {stop}", file=sys.stderr)
        return 1

    import numpy as np
    import pandas as pd

    tf = C.load_train_frame(cfg, limit=args.limit)
    y, folds = tf.as_arrays()
    print(f"train {len(tf)} chất, {len(set(tf.scaffolds))} scaffold, "
          f"{tf.n_splits} fold, fingerprint {tf.fold_fingerprint}")

    weights, weight_note = C.load_inverse_variance_weights(tf.mids)
    print(f"trọng số: {weight_note}")

    X2d, _, _ = featurize_2d(tf.smiles)
    requested = [b.strip() for b in args.branches.split(",")]
    for b in requested:
        if b not in BRANCH_SPEC:
            print(f"Nhánh lạ: {b}. Chọn trong {sorted(BRANCH_SPEC)}", file=sys.stderr)
            return 1

    try:
        X_ifp, X_scalars = load_feature_blocks(tf.mids, requested)
    except FileNotFoundError as err:
        print(err, file=sys.stderr)
        return 1
    if X_ifp is not None:
        print(f"IFP: {X_ifp.shape[1]} cột")
    if X_scalars is not None:
        print(f"scalar: {X_scalars.shape[1]} cột")

    # Nhánh D: xáo trộn MỘT LẦN TOÀN CỤC, trước CV.
    X_ifp_shuffled = (
        shuffle_ifp_globally(X_ifp, cfg["evaluation"]["shuffle_seed"])
        if X_ifp is not None else None
    )

    preds = {}
    for b in requested:
        print(f"  nhánh {b} [{BRANCH_SPEC[b][1]}]: {BRANCH_SPEC[b][0]}")
        preds[b] = run_branch(
            b, y, folds, X2d,
            X_ifp=X_ifp_shuffled if b == "D" else X_ifp,
            X_scalars=X_scalars, cfg=cfg, weights=weights,
        )

    REPORTS.mkdir(parents=True, exist_ok=True)
    oof = pd.DataFrame({
        "mid": tf.mids, "y_true": tf.y, "fold": tf.folds, "scaffold": tf.scaffolds,
    })
    for b, p in preds.items():
        oof[f"pred_{b}"] = p
    oof.to_csv(OOF_PATH, index=False)
    print(f"\nđã ghi {OOF_PATH.relative_to(C.REPO_ROOT)}")

    # RMSE thô để biết CV đã chạy xong; phán quyết thuộc về S8, không phải ở đây.
    for b in requested:
        print(f"  RMSE {b}: {C.rmse(y, preds[b]):.4f}")
    print("\nPhán quyết, CI và phân tầng: chạy `make s8`.")

    meta = {
        "family": "A",
        "fold_fingerprint": tf.fold_fingerprint,
        "n_train": len(tf),
        "branches": {b: BRANCH_SPEC[b][0] for b in requested},
        "roles": {b: BRANCH_SPEC[b][1] for b in requested},
        "inverse_variance_weights": weight_note,
        "rmse_raw": {b: round(C.rmse(y, preds[b]), 4) for b in requested},
    }
    (REPORTS / "s7_model_a.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False)
    )
    C.write_manifest("S7_model_a", REPORTS, inputs=[FEATURE_DIR], outputs=[OOF_PATH],
                     extra=meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
