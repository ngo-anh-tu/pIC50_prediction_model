"""
S7 — Khung đánh giá và sáu nhánh. Module QUYẾT ĐỊNH câu trả lời.

Sáu nhánh, không phải hai, vì "2D so với 2D cộng 3D" KHÔNG PHÂN BIỆT ĐƯỢC
"3D vô ích" với "3D hữu ích nhưng bị pha loãng". Vòng trước vướng đúng chỗ đó.

| Nhánh | Đặc trưng                              | Trả lời điều gì            |
| A | 2D (ECFP4 + descriptor)                    | Baseline, mọi Δ so với đây |
| B | 2D + IFP_in + IFP_out + IFP_delta          | Câu hỏi chính              |
| C | Chỉ IFP                                    | IFP tự nó mạnh đến đâu     |
| D | 2D + IFP đã XÁO TRỘN HÀNG                  | Đối chứng pha loãng        |
| E | 2D + phần dư IFP sau khi hồi quy khỏi 2D   | Phần độc lập có tín hiệu?  |
| F | 2D + scalar GNINA                          | Phép dò NHẠY NHẤT          |

CÁCH ĐỌC: ΔB là con số thô. **ΔB − ΔD là ước lượng tín hiệu ĐÃ TRỪ PHA LOÃNG**, và
đây mới là đại lượng cần diễn giải. Nếu ΔD ≈ ΔB ≈ +0,02 thì toàn bộ mức gây hại là
pha loãng, và kết luận đúng là "3D trung tính, nhồi vào GBM thì hại" — khác hẳn
"3D vô ích". Nếu ΔF < 0 trong khi ΔB > 0 thì tín hiệu CÓ THẬT nhưng biểu diễn đầy
đủ quá thưa để khai thác.

RÒ RỈ BÊN TRONG FOLD — ba thứ phải fit BÊN TRONG từng fold train:
  1. ngưỡng cắt cột IFP tần suất thấp
  2. mô hình Ridge sinh phần dư cho nhánh E
  3. mọi chuẩn hóa
Nhánh D xáo trộn MỘT LẦN TOÀN CỤC với seed cố định, TRƯỚC CV, vì mục đích là phá
tương ứng chất-với-IFP ở mọi nơi.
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

BRANCH_SPEC = {
    "A": "2D (ECFP4 + descriptor) — baseline",
    "B": "2D + IFP_in + IFP_out + IFP_delta — câu hỏi chính",
    "C": "Chỉ IFP — IFP tự nó mạnh đến đâu",
    "D": "2D + IFP đã xáo trộn hàng — đối chứng pha loãng",
    "E": "2D + phần dư IFP sau khi hồi quy khỏi 2D",
    "F": "2D + scalar GNINA — phép dò nhạy nhất",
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
    branch: str, y, folds, scaffolds, X2d, X_ifp=None, X_scalars=None, cfg=None,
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
                if branch == "B" or branch == "D":
                    Xtr, Xte = np.hstack([X2d[tr], I_tr]), np.hstack([X2d[te], I_te])
                elif branch == "C":
                    Xtr, Xte = I_tr, I_te
                elif branch == "E":
                    R_tr, R_te = ifp_residuals(I_tr, X2d[tr], I_te, X2d[te])
                    Xtr, Xte = np.hstack([X2d[tr], R_tr]), np.hstack([X2d[te], R_te])
                else:
                    raise ValueError(f"nhánh lạ: {branch}")

            model = HistGradientBoostingRegressor(random_state=seed, **ev["model"]["params"])
            model.fit(Xtr, y[tr])
            oof[te] = model.predict(Xte)
        oof_sum += oof
    return oof_sum / len(ev["cv"]["model_seeds"])


def stratified_delta(y, pred_3d, pred_2d, strata: dict) -> dict:
    """Δ theo từng tầng.

    Doc S7: giả thuyết IFP đưa ra một DỰ ĐOÁN KIỂM ĐỊNH ĐƯỢC — lợi ích phải TẬP
    TRUNG vào scaffold lạ, không trải đều, vì IFP transfer qua scaffold còn
    fingerprint 2D thì không.

    "NẾU LỢI ÍCH TRẢI ĐỀU QUA MỌI TẦNG, HÃY NGHI NGỜ NÓ. Một tín hiệu 3D thật có
    hình dạng; một lợi ích phẳng thường là rò rỉ hoặc may mắn."
    """
    import numpy as np
    out = {}
    for name, labels in strata.items():
        labels = np.asarray(labels)
        per = {}
        for level in [l for l in dict.fromkeys(labels) if l is not None and l == l]:
            m = labels == level
            if m.sum() < 20:
                continue
            per[str(level)] = {
                "n": int(m.sum()),
                "delta": round(C.rmse(y[m], pred_3d[m]) - C.rmse(y[m], pred_2d[m]), 4),
                "rmse_2d": round(C.rmse(y[m], pred_2d[m]), 4),
            }
        deltas = [v["delta"] for v in per.values()]
        out[name] = {
            "levels": per,
            "spread": round(max(deltas) - min(deltas), 4) if deltas else None,
            "flat_warning": (
                "Lợi ích gần như PHẲNG qua các tầng — nghi ngờ rò rỉ hoặc may mắn."
                if deltas and max(deltas) - min(deltas) < 0.01 and min(deltas) < 0
                else None
            ),
        }
    return out


def max_tanimoto_out_of_fold(smiles: list[str], folds) -> list[float]:
    """Với mỗi chất, Tanimoto lớn nhất tới các chất Ở FOLD KHÁC.

    Đây mới là "khoảng cách tới train" đúng cho một dự đoán out-of-fold: chất ở
    fold f được dự đoán bởi mô hình huấn luyện trên các fold khác, nên phải so
    với CHÍNH các fold đó.

    So cả tập với cả tập (kể cả chính nó) cho Tanimoto = 1,0 ở mọi chất và tầng
    này mất hết ý nghĩa — đó là lỗi phiên bản trước của hàm này.
    """
    C._require_rdkit()
    import numpy as np
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [
        gen.GetFingerprint(m) if (m := Chem.MolFromSmiles(s)) is not None else None
        for s in smiles
    ]
    folds = np.asarray(folds)
    out = [float("nan")] * len(smiles)
    for f in sorted(set(folds)):
        te_idx = np.flatnonzero(folds == f)
        tr_idx = np.flatnonzero(folds != f)
        tr_fps = [fps[i] for i in tr_idx if fps[i] is not None]
        if not tr_fps:
            continue
        for i in te_idx:
            if fps[i] is not None:
                out[i] = max(DataStructs.BulkTanimotoSimilarity(fps[i], tr_fps))
    return out


def quantile_labels(values, n_bins: int = 5) -> list[str]:
    """Chia ngũ phân vị, chịu được trường hợp giá trị trùng nhiều làm mất mốc chia."""
    import numpy as np
    import pandas as pd
    s = pd.Series(values)
    binned = pd.qcut(s, n_bins, duplicates="drop")
    n_actual = len(binned.cat.categories)
    if n_actual < 2:
        return ["Q_all"] * len(s)
    return list(
        binned.cat.rename_categories([f"Q{i+1}" for i in range(n_actual)]).astype(str)
    )


def mechanism_family(smiles: str) -> str:
    """Nhóm cơ chế: diaryl urea / anilinoquinazolin / còn lại (doc S7 phân tầng)."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "unknown"
    urea = Chem.MolFromSmarts("[c]:[c]-[NX3H]-C(=O)-[NX3H]-[c]:[c]")
    quinazoline = Chem.MolFromSmarts("c1ncnc2ccccc12")
    anilino = Chem.MolFromSmarts("[c]:[c]-[NX3H]-[c]1[n]c[n]c2ccccc12")
    if urea and mol.HasSubstructMatch(urea):
        return "diaryl_urea"
    if anilino and mol.HasSubstructMatch(anilino):
        return "anilinoquinazolin"
    if quinazoline and mol.HasSubstructMatch(quinazoline):
        return "quinazolin_khac"
    return "con_lai"


def main() -> int:
    ap = argparse.ArgumentParser(description="S7 — sáu nhánh trên CV")
    ap.add_argument("--branches", default="A,B,C,D,E,F")
    ap.add_argument("--limit", type=int, help="Chỉ dùng N chất đầu (chạy thử)")
    ap.add_argument("--allow-unfrozen", action="store_true",
                    help="Chạy dù ngưỡng chưa đóng băng (CHỈ để gỡ lỗi)")
    args = ap.parse_args()

    cfg = C.load_config()
    # Chốt cứng: ngưỡng phải đóng băng và commit TRƯỚC khi chạy S7.
    if args.allow_unfrozen:
        thresholds = C.load_thresholds()
        print("CẢNH BÁO: chạy với ngưỡng CHƯA đóng băng. Kết quả KHÔNG dùng để "
              "phán quyết được.", file=sys.stderr)
    else:
        thresholds = C.require_frozen_thresholds()

    # Cổng 2 phải đạt trước.
    gate2 = REPORTS / "gate2.md"
    if gate2.exists() and "**dung**" in gate2.read_text():
        print("DỪNG: CỔNG 2 phán quyết dừng. IFP dư thừa với topology.", file=sys.stderr)
        return 1

    import numpy as np
    import pandas as pd

    split = pd.read_csv(C.REPO_ROOT / cfg["paths"]["raw_split"])
    train = split[split["split"] == "train"].reset_index(drop=True)  # val/test KHÔNG chạm
    if args.limit:
        train = train.head(args.limit)
    y = train["label"].to_numpy(float)
    mids = train["orig_idx"].to_numpy()

    scaffolds = [C.murcko_scaffold(s) or f"__none_{i}" for i, s in enumerate(train["smiles"])]
    folds = np.asarray(C.make_cv_folds(scaffolds, cfg["evaluation"]["cv"]["n_splits"],
                                       cfg["evaluation"]["cv"]["fold_seed"]))
    C.assert_no_fold_leak(scaffolds, folds)
    print(f"train {len(y)} chất, {len(set(scaffolds))} scaffold, "
          f"{cfg['evaluation']['cv']['n_splits']} fold")

    X2d, _, _ = featurize_2d(list(train["smiles"]))

    # --- nạp đặc trưng 3D, căn theo mid; chất thiếu -> NaN + cờ dock_failed -----
    X_ifp = X_scalars = None
    requested = [b.strip() for b in args.branches.split(",")]
    needs_ifp = any(b in ("B", "C", "D", "E") for b in requested)
    if needs_ifp:
        blocks = []
        for name in ("ifp_in", "ifp_out", "ifp_delta"):
            p = FEATURE_DIR / f"{name}.parquet"
            if not p.exists():
                print(f"THIẾU {p} — chạy S5 trước.", file=sys.stderr)
                return 1
            blocks.append(pd.read_parquet(p).reindex(mids))
        X_ifp = np.hstack([b.to_numpy(float) for b in blocks])
        print(f"IFP: {X_ifp.shape[1]} cột")
    if "F" in requested:
        p = FEATURE_DIR / "gnina_scalars.parquet"
        if not p.exists():
            print(f"THIẾU {p} — chạy S5 trước.", file=sys.stderr)
            return 1
        X_scalars = pd.read_parquet(p).reindex(mids).to_numpy(float)
        print(f"scalar: {X_scalars.shape[1]} cột")

    # Nhánh D: xáo trộn MỘT LẦN TOÀN CỤC, trước CV.
    X_ifp_shuffled = (
        shuffle_ifp_globally(X_ifp, cfg["evaluation"]["shuffle_seed"])
        if X_ifp is not None else None
    )

    # --- chạy các nhánh -------------------------------------------------------
    preds: dict[str, "np.ndarray"] = {}
    for b in requested:
        print(f"  nhánh {b}: {BRANCH_SPEC[b]}")
        preds[b] = run_branch(
            b, y, folds, scaffolds, X2d,
            X_ifp=X_ifp_shuffled if b == "D" else X_ifp,
            X_scalars=X_scalars, cfg=cfg,
        )

    # Ghi dự đoán NGAY, trước bootstrap và phân tầng: CV tốn hàng chục phút,
    # một lỗi ở bước phân tích phía sau không được phép làm mất kết quả đó.
    REPORTS.mkdir(parents=True, exist_ok=True)
    oof = pd.DataFrame({"mid": mids, "y_true": y, "fold": folds, "scaffold": scaffolds})
    for b, p in preds.items():
        oof[f"pred_{b}"] = p
    oof.to_csv(REPORTS / "predictions_oof.csv", index=False)
    print(f"  đã ghi {REPORTS / 'predictions_oof.csv'}")

    # --- Δ và CI, bootstrap theo CỤM SCAFFOLD ---------------------------------
    bs = cfg["evaluation"]["bootstrap"]
    results = {}
    for b in requested:
        if b == "A":
            continue
        r = C.cluster_bootstrap_paired(
            y, preds[b], preds["A"], scaffolds,
            n_resamples=bs["n_resamples"], seed=cfg["evaluation"]["cv"]["fold_seed"],
        )
        results[b] = {
            "rmse": round(C.rmse(y, preds[b]), 4),
            "delta": r.delta, "ci_low": r.ci_low, "ci_high": r.ci_high,
            "n_clusters": r.n_clusters,
            "verdict": r.verdict(thresholds["decision"]["success_threshold"]),
            "spearman": round(C.spearman(y, preds[b]), 4),
        }
    results["A"] = {
        "rmse": round(C.rmse(y, preds["A"]), 4),
        "spearman": round(C.spearman(y, preds["A"]), 4),
    }

    # ΔB − ΔD: ước lượng tín hiệu ĐÃ TRỪ PHA LOÃNG — đại lượng cần diễn giải.
    if "B" in results and "D" in results:
        results["dilution_corrected"] = {
            "delta_B": results["B"]["delta"],
            "delta_D": results["D"]["delta"],
            "delta_B_minus_delta_D": round(results["B"]["delta"] - results["D"]["delta"], 4),
            "how_to_read": (
                "Nếu ΔD ≈ ΔB và cả hai dương: toàn bộ mức gây hại là PHA LOÃNG, kết "
                "luận đúng là '3D trung tính, nhồi vào GBM thì hại' — khác '3D vô ích'."
            ),
        }

    # --- phân tầng ------------------------------------------------------------
    strata = {}
    if "B" in preds:
        tan = max_tanimoto_out_of_fold(list(train["smiles"]), folds)
        strata["max_tanimoto_to_train"] = quantile_labels(tan, 5)
        strata["mechanism_family"] = [mechanism_family(s) for s in train["smiles"]]
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        strata["n_rotatable_bonds"] = [
            (lambda m: int(Descriptors.NumRotatableBonds(m)) if m else None)(
                Chem.MolFromSmiles(s))
            for s in train["smiles"]
        ]
        results["stratified_B"] = stratified_delta(y, preds["B"], preds["A"], strata)

    # --- ghi ra ---------------------------------------------------------------
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"git_sha": C.git_sha(), "n_train": len(y),
               "thresholds_frozen": thresholds["provenance"].get("frozen"),
               "success_threshold": thresholds["decision"]["success_threshold"],
               "branches": BRANCH_SPEC, "results": results}
    (REPORTS / "s7_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print("\n" + _format_table(results, thresholds))
    _write_s7_report(payload, thresholds)
    C.write_manifest("S7", REPORTS, inputs=[FEATURE_DIR], outputs=[REPORTS / "s7_results.md"],
                     extra={"results": results})
    return 0


def _format_table(results: dict, thresholds: dict) -> str:
    lines = [f"{'Nhánh':6} {'RMSE':>8} {'Δ':>9} {'CI 95%':>22} {'Phán quyết':>14}"]
    for b in "ABCDEF":
        r = results.get(b)
        if not r:
            continue
        if b == "A":
            lines.append(f"{b:6} {r['rmse']:8.4f} {'—':>9} {'—':>22} {'baseline':>14}")
        else:
            lines.append(
                f"{b:6} {r['rmse']:8.4f} {r['delta']:+9.4f} "
                f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]".ljust(31)
                + f"{r['verdict']:>14}"
            )
    if "dilution_corrected" in results:
        d = results["dilution_corrected"]
        lines += ["", f"ΔB − ΔD = {d['delta_B_minus_delta_D']:+.4f}  "
                      f"(tín hiệu đã trừ pha loãng — ĐẠI LƯỢNG CẦN DIỄN GIẢI)"]
    lines.append(f"\nNgưỡng thành công: Δ ≤ {thresholds['decision']['success_threshold']}")
    return "\n".join(lines)


def _write_s7_report(payload: dict, thresholds: dict) -> Path:
    r = payload["results"]
    lines = [
        "# S7 — sáu nhánh trên CV", "",
        f"`git_sha`: {payload['git_sha']}",
        f"Ngưỡng đóng băng: {payload['thresholds_frozen']}",
        f"n train: {payload['n_train']}", "",
        "## Bảng Δ và CI", "",
        "| Nhánh | Đặc trưng | RMSE | Δ | CI 95% | Phán quyết |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for b in "ABCDEF":
        if b not in r:
            continue
        v = r[b]
        if b == "A":
            lines.append(f"| A | {payload['branches']['A']} | {v['rmse']} | — | — | baseline |")
        else:
            lines.append(
                f"| {b} | {payload['branches'][b]} | {v['rmse']} | {v['delta']:+.4f} | "
                f"[{v['ci_low']:+.4f}, {v['ci_high']:+.4f}] | {v['verdict']} |"
            )
    if "dilution_corrected" in r:
        d = r["dilution_corrected"]
        lines += ["", "## Tín hiệu đã trừ pha loãng", "",
                  f"**ΔB − ΔD = {d['delta_B_minus_delta_D']:+.4f}**", "",
                  d["how_to_read"], ""]
    if "stratified_B" in r:
        lines += ["## Phân tầng (nhánh B)", "",
                  "Lợi ích phải TẬP TRUNG ở scaffold lạ. Lợi ích phẳng là dấu hiệu "
                  "rò rỉ hoặc may mắn.", ""]
        for name, st in r["stratified_B"].items():
            lines += [f"### {name}", "", "| Tầng | n | Δ |", "| --- | --- | --- |"]
            for level, v in st["levels"].items():
                lines.append(f"| {level} | {v['n']} | {v['delta']:+.4f} |")
            lines.append("")
            if st.get("flat_warning"):
                lines += [f"> {st['flat_warning']}", ""]
    path = REPORTS / "s7_results.md"
    path.write_text("\n".join(lines))
    return path


if __name__ == "__main__":
    sys.exit(main())
