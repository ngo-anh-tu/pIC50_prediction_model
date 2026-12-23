"""
S6 — CỔNG 2: sàng dư thừa. Phép thử RẺ NHẤT trong cả pipeline.

Câu hỏi: IFP có mang thông tin mà topology 2D chưa có không. Nếu không, kết quả
null sẽ lặp lại và không cần chạy tiếp.

Vòng trước đo đại lượng này cho 471 descriptor 3D và được trung vị R² = 0,68,
tức hai phần ba phương sai suy được từ topology. Nếu IFP cũng rơi vào ngưỡng đó,
nên dừng.

Cách làm (doc S6): tách 20% scaffold trong train làm holdout. Dự báo TỪNG cột IFP
từ ma trận 2D bằng Ridge trên TOÀN BỘ cột, rồi HistGBM trên mẫu cột để bắt phần
phi tuyến. Ridge là CẬN DƯỚI, GBM là con số dùng để PHÁN QUYẾT.
KHÔNG CHẠM val và test.

Với IFP, số cột sau khi cắt thường chỉ vài trăm nên CHẠY HẾT bằng GBM là khả thi —
giới hạn số 1 ở Mục 10.6 của v1 ghi nhận 15 cột là bất định lấy mẫu.

BÁO HAI CON SỐ, không phải một:
  - trung vị R²            -> mức dư thừa trung bình
  - tỷ lệ cột có R² < 0,4  -> có bao nhiêu cột thực sự ĐỘC LẬP
Một kênh có trung vị cao nhưng ĐUÔI ĐỘC LẬP DÀY vẫn có thể hữu ích qua nhánh E.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from s0_audit import featurize_2d  # noqa: E402  (dùng CHUNG baseline 2D với S0/S7)

REPORTS = C.REPO_ROOT / "reports"
FEATURE_DIR = C.REPO_ROOT / "features"


def scaffold_holdout(scaffolds, frac: float = 0.2, seed: int = 20261223):
    """Tách `frac` SCAFFOLD (không phải phân tử) làm holdout.

    Tách theo phân tử sẽ để chất cùng scaffold nằm cả hai bên, và R² đo được sẽ
    lạc quan giả tạo — đúng loại rò rỉ mà cả pipeline này đang cố tránh.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(scaffolds)))
    rng.shuffle(uniq)
    n_hold = max(1, int(round(len(uniq) * frac)))
    hold = set(uniq[:n_hold])
    mask = np.array([s in hold for s in scaffolds])
    return ~mask, mask


def predict_columns_from_2d(
    X2d, Y_ifp, train_mask, test_mask, column_names, models=("ridge", "histgbm"),
    gbm_max_columns: int | None = None,
):
    """R² dự báo từng cột IFP từ đặc trưng 2D.

    Trả về {model: {column: r2}}. R² tính trên holdout scaffold.
    """
    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import r2_score
    from sklearn.impute import SimpleImputer

    imputer = SimpleImputer(strategy="median")
    Xtr = imputer.fit_transform(X2d[train_mask])
    Xte = imputer.transform(X2d[test_mask])

    out: dict[str, dict] = {m: {} for m in models}

    if "ridge" in models:
        # Một Ridge đa đầu ra cho TOÀN BỘ cột: rẻ, là cận dưới.
        ridge = Ridge(alpha=1.0)
        ridge.fit(Xtr, Y_ifp[train_mask])
        pred = ridge.predict(Xte)
        for j, col in enumerate(column_names):
            y = Y_ifp[test_mask][:, j]
            out["ridge"][col] = (
                float(r2_score(y, pred[:, j])) if np.std(y) > 1e-9 else float("nan")
            )

    if "histgbm" in models:
        # Chọn cột chạy GBM: trải đều theo thứ hạng R² của Ridge (doc S6).
        order = sorted(
            range(len(column_names)),
            key=lambda j: (out["ridge"].get(column_names[j], 0.0)
                           if "ridge" in models else 0.0),
        )
        if gbm_max_columns and len(order) > gbm_max_columns:
            idx = np.linspace(0, len(order) - 1, gbm_max_columns).astype(int)
            order = [order[i] for i in idx]
        for j in order:
            y_tr, y_te = Y_ifp[train_mask][:, j], Y_ifp[test_mask][:, j]
            if np.std(y_tr) < 1e-9 or np.std(y_te) < 1e-9:
                out["histgbm"][column_names[j]] = float("nan")
                continue
            m = HistGradientBoostingRegressor(
                max_iter=200, learning_rate=0.08, random_state=0
            )
            m.fit(Xtr, y_tr)
            out["histgbm"][column_names[j]] = float(r2_score(y_te, m.predict(Xte)))
    return out


def summarize(r2_by_column: dict) -> dict:
    """Hai con số phán quyết + phân bố."""
    import numpy as np
    vals = np.array([v for v in r2_by_column.values() if not np.isnan(v)])
    if not len(vals):
        return {"status": "không có cột hợp lệ"}
    return {
        "n_columns": len(vals),
        "median_r2": round(float(np.median(vals)), 4),
        "mean_r2": round(float(np.mean(vals)), 4),
        "frac_r2_below_0.4": round(float((vals < 0.4).mean()), 4),
        "frac_r2_above_0.7": round(float((vals > 0.7).mean()), 4),
        "percentiles": {
            str(p): round(float(np.percentile(vals, p)), 4) for p in (5, 25, 50, 75, 95)
        },
    }


def verdict(summary: dict, thresholds: dict) -> dict:
    """Áp bảng phán quyết CỔNG 2 (doc S6)."""
    med = summary.get("median_r2")
    tail = summary.get("frac_r2_below_0.4")
    if med is None:
        return {"verdict": "khong_do_du_lieu", "action": "DỪNG"}
    if med < 0.4:
        return {"verdict": "kenh_doc_lap", "action": "Kênh độc lập rõ. Chạy TOÀN BỘ S7."}
    if med <= 0.7:
        return {"verdict": "pha_tron",
                "action": "Pha trộn. Chạy S7, NHẤN MẠNH nhánh E (phần dư) và F (scalar)."}
    if tail is not None and tail >= 0.10:
        return {"verdict": "du_thua_con_duoi",
                "action": "Dư thừa cao nhưng còn đuôi. CHỈ chạy nhánh E và F."}
    return {"verdict": "dung",
            "action": "DỪNG. IFP dư thừa với topology y như WHIM và RDF vòng trước."}


def most_independent_columns(r2_by_column: dict, n: int = 25) -> list[tuple[str, float]]:
    """Cột độc lập nhất — doc S6 nói danh sách này ĐÁNG ĐỌC BẰNG MẮT THƯỜNG.

    Nếu chúng là tiếp xúc với BACK POCKET sau gatekeeper -> dấu hiệu TÍCH CỰC, vì
    đó là thứ phân biệt type I với type II mà 2D không nắm được.
    Nếu chúng là cột tần suất thấp ở RÌA pocket -> nhiều khả năng chỉ là nhiễu pose.
    """
    import math
    items = [(k, v) for k, v in r2_by_column.items() if not math.isnan(v)]
    return sorted(items, key=lambda kv: kv[1])[:n]


def interpret_column(col: str, cfg: dict) -> str:
    """Diễn giải sinh học một tên cột IFP, để đọc danh sách cột độc lập nhất."""
    import re
    landmarks = {v: k for k, v in cfg["target"]["landmarks"].items()}
    m = re.search(r"(\d+)$", col)
    if not m:
        return ""
    num = int(m.group(1))
    if num in landmarks:
        return f"{landmarks[num]} (UniProt {num})"
    if 1046 <= num <= 1075:
        return f"activation loop (UniProt {num})"
    if 915 <= num <= 922:
        return f"hinge (UniProt {num})"
    if 860 <= num <= 890:
        return f"beta3/alphaC, back pocket (UniProt {num})"
    return f"UniProt {num}"


def write_gate2_report(payload: dict, cfg: dict) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    v = payload["verdict"]
    s = payload["summary_histgbm"]
    lines = [
        "# CỔNG 2 — sàng dư thừa", "",
        f"`git_sha`: {payload['git_sha']}", "",
        "## Phán quyết", "",
        f"**{v['verdict']}** — {v['action']}", "",
        "## Hai con số", "",
        "| Đại lượng | Ridge (cận dưới) | HistGBM (phán quyết) |",
        "| --- | --- | --- |",
        f"| Trung vị R² | {payload['summary_ridge'].get('median_r2')} | {s.get('median_r2')} |",
        f"| Tỷ lệ cột R² < 0,4 | {payload['summary_ridge'].get('frac_r2_below_0.4')} | "
        f"{s.get('frac_r2_below_0.4')} |",
        f"| Số cột | {payload['summary_ridge'].get('n_columns')} | {s.get('n_columns')} |",
        "",
        f"Mốc đối chiếu: 471 descriptor 3D vòng trước có trung vị R² = "
        f"{payload['prior_round_median_r2']}.",
        "",
        "## Phân bố R² (HistGBM)", "",
        "```json", json.dumps(s.get("percentiles", {}), indent=2), "```", "",
        "## Cột độc lập nhất", "",
        "Đọc bằng mắt thường: tiếp xúc back pocket sau gatekeeper là dấu hiệu tích cực;",
        "cột tần suất thấp ở rìa pocket nhiều khả năng chỉ là nhiễu pose.", "",
        "| Cột | R² | Diễn giải |", "| --- | --- | --- |",
    ]
    for col, r2 in payload.get("most_independent", []):
        lines.append(f"| `{col}` | {r2:.3f} | {interpret_column(col, cfg)} |")
    lines += ["", "## Thiết lập", "",
              f"- Holdout: {payload['holdout']}",
              f"- n train / n holdout: {payload['n_train']} / {payload['n_holdout']}",
              "- Val và test: KHÔNG CHẠM", ""]
    path = REPORTS / "gate2.md"
    path.write_text("\n".join(lines))
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description="S6 — CỔNG 2 sàng dư thừa")
    ap.add_argument("--ifp", default=str(FEATURE_DIR / "ifp_in.parquet"),
                    help="Khối IFP để kiểm tra dư thừa")
    ap.add_argument("--limit", type=int, help="Chỉ dùng N chất đầu (chạy thử)")
    ap.add_argument("--gbm-columns", type=int, default=None,
                    help="Giới hạn số cột chạy GBM (mặc định: chạy hết)")
    args = ap.parse_args()

    cfg = C.load_config()
    thresholds = C.load_thresholds()
    ifp_path = Path(args.ifp)
    if not ifp_path.exists():
        print(f"THIẾU {ifp_path} — chạy S5 trước.", file=sys.stderr)
        return 1

    import numpy as np
    import pandas as pd

    split = pd.read_csv(C.REPO_ROOT / cfg["paths"]["raw_split"])
    train = split[split["split"] == "train"].reset_index(drop=True)   # KHÔNG chạm val/test
    if args.limit:
        train = train.head(args.limit)
    ifp = pd.read_parquet(ifp_path)
    ifp = ifp.reindex(train["orig_idx"].values)

    print(f"train {len(train)} chất | IFP {ifp.shape[1]} cột")
    scaffolds = [C.murcko_scaffold(s) or f"__none_{i}" for i, s in enumerate(train["smiles"])]
    tr_mask, te_mask = scaffold_holdout(scaffolds, 0.2, cfg["evaluation"]["cv"]["fold_seed"])
    print(f"holdout scaffold: {te_mask.sum()} chất / {tr_mask.sum()} chất train")

    X2d, _, _ = featurize_2d(list(train["smiles"]))
    Y = ifp.to_numpy(dtype=float)

    r2 = predict_columns_from_2d(
        X2d, Y, tr_mask, te_mask, list(ifp.columns),
        gbm_max_columns=args.gbm_columns,
    )
    payload = {
        "git_sha": C.git_sha(),
        "ifp_block": ifp_path.name,
        "holdout": "20% scaffold của train",
        "n_train": int(tr_mask.sum()),
        "n_holdout": int(te_mask.sum()),
        "prior_round_median_r2": thresholds["gate2"]["prior_round_median_r2"],
        "summary_ridge": summarize(r2["ridge"]),
        "summary_histgbm": summarize(r2["histgbm"]),
        "most_independent": most_independent_columns(r2["histgbm"]),
        "r2_by_column": {m: r2[m] for m in r2},
    }
    payload["verdict"] = verdict(payload["summary_histgbm"], thresholds)

    print(f"\nRidge   trung vị R² = {payload['summary_ridge'].get('median_r2')}")
    print(f"HistGBM trung vị R² = {payload['summary_histgbm'].get('median_r2')}  "
          f"(cột R²<0,4: {payload['summary_histgbm'].get('frac_r2_below_0.4')})")
    print(f"PHÁN QUYẾT: {payload['verdict']['verdict']} — {payload['verdict']['action']}")

    (FEATURE_DIR / "gate2_r2.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print("Đã ghi", write_gate2_report(payload, cfg))
    C.write_manifest("S6", REPORTS, inputs=[ifp_path], outputs=[REPORTS / "gate2.md"],
                     extra={"verdict": payload["verdict"]})
    return 0


if __name__ == "__main__":
    sys.exit(main())
