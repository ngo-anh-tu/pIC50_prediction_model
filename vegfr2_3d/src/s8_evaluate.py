"""
S8 — Khung đánh giá. Module QUYẾT ĐỊNH câu trả lời.

Không huấn luyện gì cả. Nó đọc dự đoán out-of-fold của HAI họ mô hình ở S7 và
biến chúng thành một bảng Δ kèm CI, bảng phân tầng, và một phán quyết đối chiếu
với ngưỡng ĐÃ ĐÓNG BĂNG TRƯỚC KHI CHẠY.

HAI NHÓM, ĐỪNG ĐỌC NHƯ CHÍN ỨNG VIÊN NGANG HÀNG (doc S8):
  Mô hình có thể đem dùng : A, B, F (họ A) + B1, B2, B3 (họ B) — SÁU ỨNG VIÊN THẬT
  Công cụ chẩn đoán       : C, D, E — trả lời câu hỏi "vì sao"
Bạn sẽ không bao giờ triển khai một mô hình chạy trên IFP đã xáo trộn, nên bảng
kết quả TÁCH HAI NHÓM NÀY RA, không xếp chung một cột hạng.

CÁCH ĐỌC: ΔB là con số thô. **ΔB − ΔD là ước lượng tín hiệu ĐÃ TRỪ PHA LOÃNG**, và
đây mới là đại lượng cần diễn giải. Nếu ΔD ≈ ΔB ≈ +0,02 thì toàn bộ mức gây hại là
pha loãng, và kết luận đúng là "3D trung tính, nhồi vào GBM thì hại" — khác hẳn
"3D vô ích". Nếu ΔF < 0 trong khi ΔB > 0 thì tín hiệu CÓ THẬT nhưng biểu diễn đầy
đủ quá thưa để khai thác.

PHÂN TẦNG là phần quan trọng nhất của việc đọc kết quả. Giả thuyết IFP đưa ra một
DỰ ĐOÁN KIỂM ĐỊNH ĐƯỢC: lợi ích phải TẬP TRUNG vào scaffold lạ, không trải đều.
"Nếu lợi ích trải đều qua mọi tầng, HÃY NGHI NGỜ NÓ. Một tín hiệu 3D thật có hình
dạng; một lợi ích phẳng thường là rò rỉ hoặc may mắn."

Đầu vào : reports/predictions_oof_a.csv, reports/predictions_oof_b.csv
Đầu ra  : reports/s8_results.md, s8_results.json, predictions_oof.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

REPORTS = C.REPO_ROOT / "reports"
FEATURE_DIR = C.REPO_ROOT / "features"
OOF_A = REPORTS / "predictions_oof_a.csv"
OOF_B = REPORTS / "predictions_oof_b.csv"
OOF_MERGED = REPORTS / "predictions_oof.csv"

BASELINE = "A"

# Vai trò của từng cột dự đoán. Doc S8: chỉ A, B, F, B1, B2, B3 là ứng viên thật.
ROLES = {
    "A": "mo_hinh", "B": "mo_hinh", "F": "mo_hinh",
    "C": "chan_doan", "D": "chan_doan", "E": "chan_doan",
    "B1": "mo_hinh", "B2": "mo_hinh", "B3": "mo_hinh",
}
LABELS = {
    "A": "2D (ECFP4 + descriptor) — baseline",
    "B": "2D + IFP_in + IFP_out + IFP_delta",
    "C": "Chỉ IFP",
    "D": "2D + IFP đã xáo trộn hàng",
    "E": "2D + phần dư IFP sau khi hồi quy khỏi 2D",
    "F": "2D + scalar GNINA",
    "B1": "GNINA zero-shot + hiệu chỉnh tuyến tính (2 tham số)",
    "B2": "GNINA backbone đóng băng + đầu hồi quy mới",
    "B3": "GNINA fine-tune khối conv cuối",
}


def load_oof_frames(require_b: bool = False):
    """Nạp dự đoán của hai họ và BẮT chúng khớp nhau từng hàng.

    Doc S8: họ B "sinh dự đoán out-of-fold trên ĐÚNG CÁC FOLD ĐÓ và ĐÚNG TẬP MID
    ĐÓ, nên Δ so với nhánh A tính được y hệt và đứng chung một bảng". Hàm này biến
    mệnh đề đó thành điều kiện cứng: lệch mid hoặc lệch fold là LỖI, không phải một
    Δ hơi khác mà không ai để ý.
    """
    import pandas as pd

    if not OOF_A.exists():
        raise FileNotFoundError(f"Thiếu {OOF_A.relative_to(C.REPO_ROOT)} — chạy `make s7a` trước.")
    a = pd.read_csv(OOF_A)
    b = None
    if OOF_B.exists():
        b = pd.read_csv(OOF_B)
    elif require_b:
        raise FileNotFoundError(
            f"Thiếu {OOF_B.relative_to(C.REPO_ROOT)} — chạy `make s7b` trước, "
            f"hoặc bỏ --require-family-b để đánh giá riêng họ A."
        )

    if b is not None:
        if list(a["mid"]) != list(b["mid"]):
            raise AssertionError(
                "predictions_oof_a.csv và _b.csv KHÁC TẬP MID hoặc khác thứ tự hàng. "
                "Hai họ phải đánh giá trên cùng tập mid. Nguyên nhân thường gặp: chạy "
                "một họ với --limit còn họ kia không."
            )

        if list(a["fold"]) != list(b["fold"]):
            raise AssertionError(
                "Hai họ gán FOLD KHÁC NHAU cho cùng một chất. Δ của hai họ khi đó "
                "không so được với nhau. Cả hai phải lấy fold từ common.load_train_frame()."
            )
        merged = a.merge(
            b[["mid"] + [c for c in b.columns if c.startswith("pred_")]],
            on="mid", how="left", validate="one_to_one",
        )
    else:
        merged = a
    return merged


def check_fold_fingerprint() -> tuple[bool, str]:
    """Hai họ phải ghi cùng một fold_fingerprint trong file meta của chúng."""
    fa, fb = REPORTS / "s7_model_a.json", REPORTS / "s7_model_b.json"
    if not fa.exists():
        return True, "chưa có s7_model_a.json"
    pa = json.loads(fa.read_text()).get("fold_fingerprint")
    if not fb.exists():
        return True, f"họ A {pa}, họ B chưa chạy"
    pb = json.loads(fb.read_text()).get("fold_fingerprint")
    if pa != pb:
        return False, (
            f"fold_fingerprint LỆCH: họ A {pa}, họ B {pb}. Hai họ chia fold khác "
            f"nhau nên Δ không so được. Chạy lại cả hai với cùng cấu hình."
        )
    return True, f"khớp ({pa})"


def stratified_delta(y, pred_3d, pred_2d, strata: dict) -> dict:
    """Δ theo từng tầng.

    Doc S8: giả thuyết IFP đưa ra một DỰ ĐOÁN KIỂM ĐỊNH ĐƯỢC — lợi ích phải TẬP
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
    """Nhóm cơ chế: diaryl urea / anilinoquinazolin / còn lại (doc S8 phân tầng)."""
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


def secondary_metrics(y, pred, pred_base, thresholds: dict) -> dict:
    """Chỉ số PHỤ: xếp hạng. Ngưỡng đã chốt TRƯỚC KHI CHẠY, trong thresholds.yaml.

    Doc S8: "Sàn nhiễu ảnh hưởng tới tương quan thứ hạng NHẸ HƠN tới RMSE, và nếu
    mục đích thực tế là chọn hợp chất thì đây mới là chỉ số đúng. 3D có thể thắng ở
    đây ngay cả khi RMSE không nhúc nhích. GHI RÕ ĐÂY LÀ CHỈ SỐ PHỤ VÀ NGƯỠNG CHO
    NÓ, TRƯỚC KHI CHẠY, nếu không nó thành phép thử thứ hai làm phình sai số loại một."
    """
    sm = thresholds["secondary_metrics"]
    out = {
        "is_secondary": True,
        "declared_before_run": sm.get("declared_before_run"),
        "spearman": round(C.spearman(y, pred), 4),
        "spearman_gain": round(C.spearman(y, pred) - C.spearman(y, pred_base), 4),
        "spearman_min_gain": sm["spearman_min_gain"],
        "enrichment": {},
    }
    for pct in sm["enrichment_top_pct"]:
        e, e0 = C.enrichment_at_top(y, pred, pct), C.enrichment_at_top(y, pred_base, pct)
        out["enrichment"][f"top_{pct}pct"] = {
            "value": round(e, 4), "baseline": round(e0, 4), "gain": round(e - e0, 4),
            "min_gain": sm["enrichment_min_gain"],
        }
    out["passes_declared_thresholds"] = bool(
        out["spearman_gain"] >= sm["spearman_min_gain"]
        and all(v["gain"] >= v["min_gain"] for v in out["enrichment"].values())
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="S8 — đánh giá, bootstrap, phán quyết")
    ap.add_argument("--require-family-b", action="store_true",
                    help="Từ chối chạy nếu họ B chưa sinh dự đoán")
    ap.add_argument("--allow-unfrozen", action="store_true",
                    help="Chạy dù ngưỡng chưa đóng băng (CHỈ để gỡ lỗi)")
    ap.add_argument("--no-strata", action="store_true", help="Bỏ phân tầng (chạy nhanh)")
    args = ap.parse_args()

    cfg = C.load_config()

    # Chốt cứng: ngưỡng phải đóng băng và commit TRƯỚC khi chạy S8. Chốt ngưỡng sau
    # khi nhìn kết quả là p-hacking, nên đây là lỗi cứng chứ không phải lời nhắc.
    if args.allow_unfrozen:
        thresholds = C.load_thresholds()
        print("CẢNH BÁO: ngưỡng CHƯA đóng băng. Kết quả KHÔNG dùng để phán quyết được.",
              file=sys.stderr)
    else:
        thresholds = C.require_frozen_thresholds()

    import numpy as np

    try:
        oof = load_oof_frames(require_b=args.require_family_b)
    except (FileNotFoundError, AssertionError) as err:
        print(f"DỪNG: {err}", file=sys.stderr)
        return 1

    ok, fp_note = check_fold_fingerprint()
    print(f"fold_fingerprint: {fp_note}")
    if not ok:
        print("DỪNG: hai họ không cùng khung CV.", file=sys.stderr)
        return 1

    y = oof["y_true"].to_numpy(float)
    scaffolds = list(oof["scaffold"])
    preds = {c[5:]: oof[c].to_numpy(float) for c in oof.columns if c.startswith("pred_")}
    if BASELINE not in preds:
        print(f"DỪNG: thiếu nhánh {BASELINE} (baseline) — mọi Δ đo so với nó.",
              file=sys.stderr)
        return 1

    # Cấu hình họ B có thể chưa chạy -> cột toàn NaN. Bỏ khỏi bảng, GHI LÀ CHƯA CHẠY.
    skipped = [k for k, v in preds.items() if not np.isfinite(v).all()]
    for k in skipped:
        preds.pop(k)
    print(f"{len(oof)} chất, {len(set(scaffolds))} cụm scaffold")
    print(f"cột dự đoán: {', '.join(sorted(preds))}"
          + (f"  (bỏ vì chưa đủ dự đoán: {', '.join(skipped)})" if skipped else ""))

    bs = cfg["evaluation"]["bootstrap"]
    base = preds[BASELINE]
    results = {
        BASELINE: {
            "label": LABELS[BASELINE], "role": ROLES[BASELINE],
            "rmse": round(C.rmse(y, base), 4),
            "rmse_scale": C.three_point_scale(C.rmse(y, base), thresholds),
            "macro_rmse": round(C.macro_rmse(y, base, scaffolds), 4),
            "spearman": round(C.spearman(y, base), 4),
        }
    }
    for name, p in preds.items():
        if name == BASELINE:
            continue
        r = C.cluster_bootstrap_paired(
            y, p, base, scaffolds, n_resamples=bs["n_resamples"],
            seed=cfg["evaluation"]["cv"]["fold_seed"],
        )
        results[name] = {
            "label": LABELS.get(name, name),
            "role": ROLES.get(name, "?"),
            "rmse": round(C.rmse(y, p), 4),
            "rmse_scale": C.three_point_scale(C.rmse(y, p), thresholds),
            "macro_rmse": round(C.macro_rmse(y, p, scaffolds), 4),
            "delta": r.delta, "ci_low": r.ci_low, "ci_high": r.ci_high,
            "n_clusters": r.n_clusters,
            "verdict": r.verdict(thresholds["decision"]["success_threshold"]),
            "secondary": secondary_metrics(y, p, base, thresholds),
        }

    # ΔB − ΔD: ước lượng tín hiệu ĐÃ TRỪ PHA LOÃNG — đại lượng cần diễn giải.
    if "B" in results and "D" in results:
        d = round(results["B"]["delta"] - results["D"]["delta"], 4)
        results["dilution_corrected"] = {
            "delta_B": results["B"]["delta"], "delta_D": results["D"]["delta"],
            "delta_B_minus_delta_D": d,
            "how_to_read": (
                "Nếu ΔD ≈ ΔB và cả hai dương: toàn bộ mức gây hại là PHA LOÃNG, kết "
                "luận đúng là '3D trung tính, nhồi vào GBM thì hại' — khác '3D vô ích'."
            ),
        }

    # Họ B so với mốc B1, không chỉ so với nhánh A: doc S7 gọi B1 là mốc phải vượt
    # của CẢ HỌ B.
    if "B1" in results:
        for name in ("B2", "B3"):
            if name in results:
                results[name]["delta_vs_B1"] = round(
                    results[name]["rmse"] - results["B1"]["rmse"], 4
                )
                results[name]["beats_b1_benchmark"] = bool(
                    results[name]["delta_vs_B1"] < 0
                )

    # --- phân tầng ------------------------------------------------------------
    if not args.no_strata:
        targets = [n for n in ("B", "F", "B2", "B3", "B1") if n in results]
        if targets:
            smiles = _smiles_for(oof, cfg)
            strata = {}
            if smiles is not None:
                tan = max_tanimoto_out_of_fold(smiles, oof["fold"].to_numpy())
                strata["max_tanimoto_to_train"] = quantile_labels(tan, 5)
                strata["mechanism_family"] = [mechanism_family(s) for s in smiles]
                from rdkit import Chem
                from rdkit.Chem import Descriptors
                strata["n_rotatable_bonds"] = [
                    (lambda m: int(Descriptors.NumRotatableBonds(m)) if m else None)(
                        Chem.MolFromSmiles(s))
                    for s in smiles
                ]
                for name in targets:
                    results[name]["stratified"] = stratified_delta(
                        y, preds[name], base, strata
                    )
            else:
                print("Bỏ phân tầng: không ghép được SMILES theo mid.", file=sys.stderr)

    # --- ghi ra ---------------------------------------------------------------
    REPORTS.mkdir(parents=True, exist_ok=True)
    oof.to_csv(OOF_MERGED, index=False)
    payload = {
        "git_sha": C.git_sha(), "n_train": len(oof),
        "n_scaffold_clusters": len(set(scaffolds)),
        "thresholds_frozen": thresholds["provenance"].get("frozen"),
        "success_threshold": thresholds["decision"]["success_threshold"],
        "fold_fingerprint_note": fp_note,
        "configs_not_run": skipped,
        "results": results,
    }
    (REPORTS / "s8_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False)
    )
    print("\n" + _format_table(results, thresholds))
    _write_report(payload, thresholds)
    C.write_manifest("S8", REPORTS, inputs=[OOF_A, OOF_B],
                     outputs=[REPORTS / "s8_results.md", OOF_MERGED],
                     extra={"results": results})
    return 0


def _smiles_for(oof, cfg: dict):
    """SMILES căn theo mid, lấy lại từ split gốc."""
    import pandas as pd
    path = C.REPO_ROOT / cfg["paths"]["raw_split"]
    if not path.exists():
        return None
    split = pd.read_csv(path).set_index("orig_idx")
    if not set(oof["mid"]).issubset(set(split.index)):
        return None
    return list(split["smiles"].reindex(oof["mid"]))


def _format_table(results: dict, thresholds: dict) -> str:
    order = [k for k in ("A", "B", "F", "B1", "B2", "B3") if k in results]
    diag = [k for k in ("C", "D", "E") if k in results]
    lines = []
    for title, keys in (("MÔ HÌNH (ứng viên thật)", order),
                        ("CHẨN ĐOÁN (không phải ứng viên)", diag)):
        if not keys:
            continue
        lines += [title, f"{'':6} {'RMSE':>8} {'Δ':>9} {'CI 95%':>24} {'Phán quyết':>14}"]
        for k in keys:
            r = results[k]
            if k == "A":
                lines.append(f"{k:6} {r['rmse']:8.4f} {'—':>9} {'—':>24} {'baseline':>14}")
            else:
                ci = f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
                lines.append(f"{k:6} {r['rmse']:8.4f} {r['delta']:+9.4f} {ci:>24} "
                             f"{r['verdict']:>14}")
        lines.append("")
    if "dilution_corrected" in results:
        d = results["dilution_corrected"]
        lines += [f"ΔB − ΔD = {d['delta_B_minus_delta_D']:+.4f}  "
                  f"(tín hiệu đã trừ pha loãng — ĐẠI LƯỢNG CẦN DIỄN GIẢI)", ""]
    for k in ("B2", "B3"):
        if k in results and "delta_vs_B1" in results[k]:
            v = results[k]
            lines.append(f"{k} so với mốc B1: {v['delta_vs_B1']:+.4f} "
                         f"({'vượt' if v['beats_b1_benchmark'] else 'KHÔNG vượt'})")
    lines.append(f"\nNgưỡng thành công: Δ ≤ {thresholds['decision']['success_threshold']}")
    return "\n".join(lines)


def _write_report(payload: dict, thresholds: dict) -> Path:
    r = payload["results"]
    lines = [
        "# S8 — kết quả đánh giá", "",
        f"`git_sha`: {payload['git_sha']}",
        f"Ngưỡng đóng băng: {payload['thresholds_frozen']}",
        f"n train: {payload['n_train']}, cụm scaffold: {payload['n_scaffold_clusters']}",
        f"fold_fingerprint: {payload['fold_fingerprint_note']}", "",
    ]
    if payload["configs_not_run"]:
        lines += [f"**Chưa chạy**: {', '.join(payload['configs_not_run'])} — xem "
                  f"`reports/s7_model_b.json` để biết lý do từng cấu hình.", ""]

    for title, keys, note in (
        ("Mô hình — sáu ứng viên thật", ["A", "B", "F", "B1", "B2", "B3"],
         "Đây là các cấu hình có thể đem dùng."),
        ("Chẩn đoán — không phải ứng viên", ["C", "D", "E"],
         "Trả lời câu hỏi *vì sao*. Không xếp chung một cột hạng với nhóm trên: "
         "bạn sẽ không bao giờ triển khai một mô hình chạy trên IFP đã xáo trộn."),
    ):
        keys = [k for k in keys if k in r]
        if not keys:
            continue
        lines += [f"## {title}", "", note, "",
                  "| Cấu hình | Đặc trưng | RMSE | Δ | CI 95% | Phán quyết |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for k in keys:
            v = r[k]
            if k == "A":
                lines.append(f"| A | {v['label']} | {v['rmse']} | — | — | baseline |")
            else:
                lines.append(
                    f"| {k} | {v['label']} | {v['rmse']} | {v['delta']:+.4f} | "
                    f"[{v['ci_low']:+.4f}, {v['ci_high']:+.4f}] | {v['verdict']} |"
                )
        lines.append("")

    if "dilution_corrected" in r:
        d = r["dilution_corrected"]
        lines += ["## Tín hiệu đã trừ pha loãng", "",
                  f"**ΔB − ΔD = {d['delta_B_minus_delta_D']:+.4f}**", "",
                  d["how_to_read"], ""]

    b_rows = [k for k in ("B2", "B3") if k in r and "delta_vs_B1" in r[k]]
    if b_rows:
        lines += ["## Họ B so với mốc B1", "",
                  "Doc S7: B1 là **mốc phải vượt của cả họ B**. Nếu B2 và B3 không vượt "
                  "được hai tham số này thì mọi thứ phía sau là công vô ích.", "",
                  "| Cấu hình | RMSE | Δ so với B1 | Vượt mốc |",
                  "| --- | --- | --- | --- |"]
        for k in b_rows:
            v = r[k]
            lines.append(f"| {k} | {v['rmse']} | {v['delta_vs_B1']:+.4f} | "
                         f"{'có' if v['beats_b1_benchmark'] else '**KHÔNG**'} |")
        lines.append("")

    for k in ("B", "F", "B1", "B2", "B3"):
        if k not in r or "stratified" not in r[k]:
            continue
        lines += [f"## Phân tầng — {k}", "",
                  "Lợi ích phải TẬP TRUNG ở scaffold lạ. Lợi ích phẳng là dấu hiệu "
                  "rò rỉ hoặc may mắn, không phải tín hiệu 3D thật.", ""]
        for name, st in r[k]["stratified"].items():
            lines += [f"### {name}", "", "| Tầng | n | Δ |", "| --- | --- | --- |"]
            for level, v in st["levels"].items():
                lines.append(f"| {level} | {v['n']} | {v['delta']:+.4f} |")
            lines.append("")
            if st.get("flat_warning"):
                lines += [f"> {st['flat_warning']}", ""]

    sec = [(k, v["secondary"]) for k, v in r.items()
           if isinstance(v, dict) and "secondary" in v]
    if sec:
        lines += ["## Chỉ số phụ — xếp hạng", "",
                  "Ngưỡng chốt TRƯỚC KHI CHẠY trong `config/thresholds.yaml`. Đây là "
                  "chỉ số **phụ**; đọc nó như phép thử chính làm phình sai số loại một.",
                  "", "| Cấu hình | Spearman | Δ Spearman | Đạt ngưỡng đã chốt |",
                  "| --- | --- | --- | --- |"]
        for k, s in sec:
            lines.append(f"| {k} | {s['spearman']} | {s['spearman_gain']:+.4f} | "
                         f"{'có' if s['passes_declared_thresholds'] else 'không'} |")
        lines.append("")

    path = REPORTS / "s8_results.md"
    path.write_text("\n".join(lines))
    return path


if __name__ == "__main__":
    sys.exit(main())
