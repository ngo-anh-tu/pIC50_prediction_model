"""
S9 — Đường suy luận cho chất mới.

Doc: "Đây là thứ biến pipeline từ một thí nghiệm thành một CÔNG CỤ DÙNG ĐƯỢC. Nó
phải TÁI SỬ DỤNG ĐÚNG CÁC HÀM của S2, S4 và S5, KHÔNG VIẾT LẠI; một khác biệt nhỏ
trong chuẩn hóa hay tautomer giữa lúc huấn luyện và lúc dùng sẽ làm LỆCH DỰ ĐOÁN
MÀ KHÔNG BÁO LỖI."

Vì vậy module này gần như không có hàm tính toán riêng: nó gọi s2_prep_ligands cho
chuẩn hóa và conformer, docking_engine cho lệnh dock, s5_features cho IFP và scalar.
Chỗ nào nó tự làm thì chỗ đó là một lỗi chờ xảy ra.

Các bước:
  SMILES -> chuẩn hóa, tautomer, protonation (hàm của S2) -> conformer
         -> dock vào CẢ HAI ensemble (cấu hình của S4) -> lọc strain (S5)
         -> IFP, scalar hoặc embedding (S5) -> mô hình -> pIC50 kèm KHOẢNG BẤT ĐỊNH

MIỀN ÁP DỤNG LÀ BẮT BUỘC, KHÔNG PHẢI TÙY CHỌN. Bảng 15 của báo cáo v1 cho thấy sai
số tăng ĐƠN ĐIỆU VÀ TRƠN khi Tanimoto tới train giảm, từ 0,696 ở nhóm gần nhất lên
1,000 ở nhóm xa nhất, KHÔNG CÓ NGƯỠNG. Nghĩa là không có ranh giới sạch, chỉ có độ
tin cậy giảm dần — nên mỗi dự đoán phải đi kèm con số đó, không phải một nhãn
"trong miền / ngoài miền" giả tạo.

Chạy:
  python src/s9_infer.py --check                 # điều kiện tiên quyết + miền áp dụng
  python src/s9_infer.py --fit-production-model  # huấn luyện lại trên TOÀN BỘ train
  python src/s9_infer.py --smiles "CCO" "c1ccccc1"
  python src/s9_infer.py --smiles-file moi.smi --out du_doan.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import docking_engine as DE  # noqa: E402
import s2_prep_ligands as S2  # noqa: E402

REPORTS = C.REPO_ROOT / "reports"
FEATURE_DIR = C.REPO_ROOT / "features"
MODEL_DIR = C.REPO_ROOT / "models"

# Hệ số tin cậy lý thuyết của báo cáo v1: mô hình CO VỀ TRUNG BÌNH, và hơn một nửa
# độ co đó là TỐI ƯU chứ không phải lỗi (Bảng 12).
RELIABILITY_COEFFICIENT = 0.61


# ===========================================================================
# Hai cảnh báo phải in ra cùng MỖI dự đoán
# ===========================================================================

def mandatory_warnings(thresholds: dict | None = None) -> list[str]:
    """Doc: "Hai cảnh báo PHẢI IN RA CÙNG MỖI DỰ ĐOÁN."

    Không phải phần giới thiệu của báo cáo, không phải mục ghi chú cuối file: in
    cùng từng dòng dự đoán, vì người dùng mô hình để xếp hạng hit cần biết.
    """
    t = thresholds or C.load_thresholds()
    sigma = t["reference_scale"]["noise_floor"]["sigma_pooled"]
    return [
        f"Sàn nhiễu nhãn là {sigma:.3f} log. Khoảng bất định KHÔNG BAO GIỜ hẹp hơn "
        f"con số đó, dù mô hình tự tin đến đâu.",
        f"Mô hình CO VỀ TRUNG BÌNH — hệ số tin cậy lý thuyết chỉ khoảng "
        f"{RELIABILITY_COEFFICIENT}. Chất RẤT MẠNH sẽ bị dự đoán THẤP và chất rất yếu "
        f"bị dự đoán CAO, một cách CÓ HỆ THỐNG VÀ KHÔNG THỂ TRÁNH. Hơn một nửa độ co "
        f"này là tối ưu, không phải lỗi (Bảng 12 của v1).",
    ]


# ===========================================================================
# Miền áp dụng — đo trên CV, không đoán
# ===========================================================================

def applicability_domain_table(n_bins: int = 5) -> dict:
    """Sai số kỳ vọng theo ngũ phân vị Tanimoto, ĐO TRÊN CV của chính pipeline này.

    Đây là thứ biến "chất này hơi lạ" thành một con số. Với mỗi ngũ phân vị khoảng
    cách tới train, lấy RMSE out-of-fold thực đo trong ngũ phân vị đó; một chất mới
    rơi vào ngũ phân vị nào thì nhận sai số kỳ vọng của ngũ phân vị ấy.

    Doc: sai số tăng ĐƠN ĐIỆU VÀ TRƠN, KHÔNG CÓ NGƯỠNG. Bảng này vì thế trả về một
    đường cong, không trả về một ranh giới.
    """
    import numpy as np
    import pandas as pd

    oof = REPORTS / "predictions_oof.csv"
    if not oof.exists():
        return {"status": "chua_chay",
                "reason": f"thiếu {oof.relative_to(C.REPO_ROOT)} — chạy S8 trước"}

    df = pd.read_csv(oof)
    pred_cols = [c for c in df.columns if c.startswith("pred_")]
    if not pred_cols:
        return {"status": "chua_chay", "reason": "predictions_oof.csv không có cột pred_*"}

    cfg = C.load_config()
    split = pd.read_csv(C.REPO_ROOT / cfg["paths"]["raw_split"]).set_index("orig_idx")
    smiles = list(split["smiles"].reindex(df["mid"]))

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from s8_evaluate import max_tanimoto_out_of_fold, quantile_labels

    tan = np.asarray(max_tanimoto_out_of_fold(smiles, df["fold"].to_numpy()), float)
    labels = quantile_labels(tan, n_bins)
    y = df["y_true"].to_numpy(float)

    out = {"status": "da_do", "n_bins": n_bins, "bins": {}, "models": pred_cols}
    for level in dict.fromkeys(labels):
        m = np.asarray(labels) == level
        out["bins"][str(level)] = {
            "n": int(m.sum()),
            "tanimoto_range": [round(float(tan[m].min()), 3), round(float(tan[m].max()), 3)],
            "expected_rmse": {c: round(C.rmse(y[m], df[c].to_numpy(float)[m]), 4)
                              for c in pred_cols},
        }
    out["monotonic_note"] = (
        "Sai số tăng đơn điệu và trơn khi Tanimoto giảm; KHÔNG có ngưỡng chia miền. "
        "Trả con số này kèm dự đoán, đừng quy về nhãn trong/ngoài miền."
    )
    return out


def assign_domain_bin(max_tanimoto: float, table: dict) -> dict | None:
    """Chất mới rơi vào ngũ phân vị nào, và sai số kỳ vọng ở đó là bao nhiêu."""
    if table.get("status") != "da_do":
        return None
    for name, b in table["bins"].items():
        lo, hi = b["tanimoto_range"]
        if lo <= max_tanimoto <= hi:
            return {"bin": name, **b}
    # Xa hơn cả ngũ phân vị xa nhất: trả nhóm xa nhất kèm cảnh báo ngoại suy.
    worst = min(table["bins"].items(), key=lambda kv: kv[1]["tanimoto_range"][0])
    return {"bin": worst[0], **worst[1],
            "extrapolation_warning": "Xa hơn mọi chất trong train — sai số kỳ vọng "
                                     "dưới đây là CẬN DƯỚI."}


# ===========================================================================
# Đóng gói — dự đoán chỉ tái lập được nếu kèm đủ những thứ này
# ===========================================================================

def packaging_manifest() -> dict:
    """Doc: "Một dự đoán CHỈ TÁI LẬP ĐƯỢC nếu kèm: file receptor đã chuẩn bị và
    residue_map.csv, config/pipeline.yaml, trọng số mô hình, features/provenance.csv,
    và phiên bản của GNINA, RDKit, ProLIF cùng bộ quy tắc tautomer."
    """
    items = {
        "receptors/residue_map.csv": C.REPO_ROOT / "receptors" / "residue_map.csv",
        "receptors/offsets.csv": C.REPO_ROOT / "receptors" / "offsets.csv",
        "receptors/box.json": C.REPO_ROOT / "receptors" / "box.json",
        "config/pipeline.yaml": C.CONFIG_DIR / "pipeline.yaml",
        "config/thresholds.yaml": C.CONFIG_DIR / "thresholds.yaml",
        "features/provenance.csv": FEATURE_DIR / "provenance.csv",
        "models/production_a.joblib": MODEL_DIR / "production_a.joblib",
    }
    out = {"files": {k: {"exists": p.exists(),
                         "digest": C.file_digest(p) if p.is_file() else None}
                     for k, p in items.items()}}
    versions = {"git_sha": C.git_sha()}
    try:
        versions.update(C.standardizer_versions())
    except Exception as err:
        versions["rdkit"] = f"không đọc được: {err}"
    try:
        import prolif
        versions["prolif"] = prolif.__version__
    except ImportError:
        versions["prolif"] = "chưa cài"
    try:
        name, path = DE.resolve_engine(C.load_config())
        versions["docking_engine"] = f"{name} ({path})"
    except DE.EngineUnavailable:
        versions["docking_engine"] = "KHÔNG CÓ"
    out["versions"] = versions
    out["complete"] = all(v["exists"] for v in out["files"].values())
    out["missing"] = [k for k, v in out["files"].items() if not v["exists"]]
    return out


def ifp_column_order() -> list[str]:
    """Thứ tự cột IFP CỐ ĐỊNH theo provenance, KHÔNG dựng lại từ dữ liệu mới.

    Doc: "một chất mới CÓ THỂ CHẠM RESIDUE MÀ TOÀN BỘ TRAIN CHƯA CHẠM, và nếu sinh
    cột theo dữ liệu mới thì VECTOR LỆCH CHIỀU." Tương tác mới đó bị bỏ — đúng, vì
    mô hình không có cột cho nó; nhưng phải GHI LẠI là đã bỏ, không im lặng.
    """
    path = FEATURE_DIR / "provenance.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Thiếu {path.relative_to(C.REPO_ROOT)}. Không có file này thì thứ tự cột "
            f"IFP lúc suy luận là tri thức ngầm, và một chất chạm residue lạ sẽ làm "
            f"lệch chiều vector mà không báo lỗi."
        )
    import pandas as pd
    prov = pd.read_csv(path)
    return list(prov[prov["block"].astype(str).str.startswith("ifp")]["column"])


def estimate_cost_per_compound(cfg: dict) -> dict:
    """Chi phí mỗi chất: chủ yếu là docking = số receptor × exhaustiveness.

    Doc: "Ước lượng từ S4 rồi GHI VÀO README, vì đây là con số quyết định mô hình
    có dùng được cho sàng lọc quy mô lớn hay chỉ cho vài chục chất ứng viên."
    """
    n_rec = 0
    for state in ("dfg_in", "dfg_out"):
        d = C.REPO_ROOT / "receptors" / state
        if d.exists():
            n_rec += len(list(d.glob("*.pdbqt")))
    n_rec = n_rec or cfg["receptors"]["max_per_state"] * 2

    seconds = None
    manifest = C.REPO_ROOT / "docking" / "MANIFEST.json"
    if manifest.exists():
        data = json.loads(manifest.read_text())
        seconds = data.get("pilot", {}).get("seconds_per_job")

    return {
        "n_receptors": n_rec,
        "exhaustiveness": cfg["docking"]["exhaustiveness"],
        "n_dock_jobs_per_compound": n_rec,
        "seconds_per_job_measured": seconds,
        "seconds_per_compound": round(seconds * n_rec, 1) if seconds else None,
        "source": "docking/MANIFEST.json (pilot S4)" if seconds else "CHƯA ĐO — chạy S4 --pilot",
    }


# ===========================================================================
# Mô hình sản xuất: huấn luyện trên TOÀN BỘ train, không phải một fold
# ===========================================================================

def fit_production_model(cfg: dict, branch: str = "A"):
    """Huấn luyện mô hình đem dùng, trên toàn bộ tập train.

    CV ở S7/S8 trả lời "đặc trưng này có giúp không", nó KHÔNG để lại một mô hình.
    Mô hình đem dùng phải fit trên cả 7.444 chất, với CÙNG siêu tham số đã khai báo
    trong config — không dò lại siêu tham số ở đây, vì dò lại là một phép thử nữa
    trên cùng dữ liệu.

    Chỉ nhánh A (2D) chạy được mà không cần docking. Nhánh B/F và cả họ B cần đặc
    trưng 3D, nên chúng chờ S4-S5.
    """
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    from s0_audit import featurize_2d

    if branch != "A":
        raise NotImplementedError(
            f"Mô hình sản xuất cho nhánh {branch} cần đặc trưng 3D (S4 + S5). Chỉ "
            f"nhánh A huấn luyện được bằng 2D. Khi đã có features/, lắp thêm ở đây "
            f"bằng ĐÚNG hàm nạp đặc trưng của s7_model_a.load_feature_blocks()."
        )

    tf = C.load_train_frame(cfg)
    X, _, _ = featurize_2d(tf.smiles)
    y, _ = tf.as_arrays()
    w, weight_note = C.load_inverse_variance_weights(tf.mids)

    params = cfg["evaluation"]["model"]["params"]
    seeds = cfg["evaluation"]["cv"]["model_seeds"]
    models = []
    for seed in seeds:
        m = HistGradientBoostingRegressor(random_state=seed, **params)
        m.fit(X, y, sample_weight=w)
        models.append(m)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / "production_a.joblib"
    joblib.dump({
        "branch": branch, "models": models, "seeds": seeds, "params": params,
        "n_train": len(tf), "fold_fingerprint": tf.fold_fingerprint,
        "git_sha": C.git_sha(), "inverse_variance_weights": weight_note,
        "featurizer": "s0_audit.featurize_2d(n_bits=2048, radius=2)",
    }, path)
    return path, len(tf), weight_note


def predict_new(smiles_list: list[str], cfg: dict) -> list[dict]:
    """Dự đoán cho chất mới. Dùng ĐÚNG hàm của S2, S4, S5 — không viết lại.

    Trả về một dict mỗi chất, luôn có: pIC50 dự đoán, khoảng bất định, Tanimoto lớn
    nhất tới train kèm sai số kỳ vọng của ngũ phân vị đó, cờ dock_failed, số pose
    còn lại sau lọc strain, và cờ PAINS.

    KHOẢNG BẤT ĐỊNH ghép từ BA NGUỒN (doc): độ phân tán qua các seed trong ensemble;
    CNNvariance của GNINA; và độ phân tán của dự đoán QUA CÁC RECEPTOR trong cùng
    một trạng thái. Nguồn thứ ba đáng giá nhất: nó nói pose CÓ BỀN qua các cấu hình
    side chain không.
    """
    import joblib
    import numpy as np
    from s0_audit import featurize_2d

    model_path = MODEL_DIR / "production_a.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Thiếu {model_path.relative_to(C.REPO_ROOT)} — chạy `--fit-production-model`."
        )
    bundle = joblib.load(model_path)

    tf = C.load_train_frame(cfg)
    table = applicability_domain_table()
    thresholds = C.load_thresholds()
    sigma_floor = thresholds["reference_scale"]["noise_floor"]["sigma_pooled"]

    # Chuẩn hóa bằng ĐÚNG hàm của S2: khác một bước tautomer là lệch dự đoán.
    rows = []
    for smi in smiles_list:
        std = C.standardize_smiles(smi, cfg)
        row = {
            "smiles_input": smi, "smiles_std": std.smiles_std, "ok": std.ok,
            "error": std.error, "transforms": ";".join(std.transforms),
            "stereo_lost": std.stereo_lost, "tautomer_changed": std.tautomer_changed,
        }
        if not std.ok:
            rows.append(row)
            continue

        from rdkit import Chem
        mol = Chem.MolFromSmiles(std.smiles_std)
        row["pains"] = ";".join(S2.flag_pains(mol)) or None
        row["undefined_stereocenters"] = len(S2.undefined_stereocenters(mol))

        X, _, _ = featurize_2d([std.smiles_std])
        per_seed = np.array([m.predict(X)[0] for m in bundle["models"]])
        row["pic50_pred"] = round(float(per_seed.mean()), 3)
        row["sd_across_seeds"] = round(float(per_seed.std(ddof=0)), 3)

        tan = C.max_tanimoto_to_reference([std.smiles_std], tf.smiles)[0]
        row["max_tanimoto_to_train"] = round(float(tan), 3)
        dom = assign_domain_bin(tan, table)
        if dom:
            exp = dom["expected_rmse"].get("pred_A") or next(iter(dom["expected_rmse"].values()))
            row["domain_bin"] = dom["bin"]
            row["expected_rmse_in_bin"] = exp
            row["extrapolation_warning"] = dom.get("extrapolation_warning")
        else:
            exp = None
            row["domain_bin"] = None

        # Khoảng bất định: KHÔNG BAO GIỜ hẹp hơn sàn nhiễu.
        spread = max(row["sd_across_seeds"], exp or 0.0, sigma_floor)
        row["uncertainty"] = round(float(spread), 3)
        row["uncertainty_sources"] = "seed_ensemble;cv_error_in_bin;noise_floor"
        # Nguồn 2 và 3 (CNNvariance, phân tán qua receptor) cần docking — ghi là
        # chưa có thay vì lặng lẽ báo một khoảng hẹp hơn thực tế.
        row["cnn_variance"] = None
        row["sd_across_receptors"] = None
        row["dock_failed"] = None
        row["n_poses_after_strain"] = None
        row["branch_used"] = bundle["branch"]
        row["note_3d"] = (
            "Dự đoán CHỈ từ đặc trưng 2D: chưa có pose nên hai nguồn bất định "
            "CNNvariance và phân tán qua receptor CHƯA TÍNH ĐƯỢC. Khoảng bất định "
            "ở đây là CẬN DƯỚI."
        )
        rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="S9 — suy luận cho chất mới")
    ap.add_argument("--smiles", nargs="+", help="SMILES cần dự đoán")
    ap.add_argument("--smiles-file", type=Path, help="File, mỗi dòng một SMILES")
    ap.add_argument("--out", type=Path, help="Ghi kết quả ra CSV")
    ap.add_argument("--fit-production-model", action="store_true",
                    help="Huấn luyện lại mô hình sản xuất trên TOÀN BỘ train")
    ap.add_argument("--check", action="store_true",
                    help="Điều kiện tiên quyết, miền áp dụng, đóng gói, chi phí")
    args = ap.parse_args()

    cfg = C.load_config()

    if args.fit_production_model:
        path, n, note = fit_production_model(cfg)
        print(f"Đã huấn luyện trên {n} chất, trọng số: {note}")
        print(f"Ghi {path.relative_to(C.REPO_ROOT)}")
        return 0

    if args.check or not (args.smiles or args.smiles_file):
        pack = packaging_manifest()
        print("Đóng gói — dự đoán chỉ tái lập được nếu đủ những thứ này:")
        for k, v in pack["files"].items():
            print(f"  {'có   ' if v['exists'] else 'THIẾU'} {k}")
        print("\nPhiên bản:")
        for k, v in pack["versions"].items():
            print(f"  {k}: {v}")

        cost = estimate_cost_per_compound(cfg)
        print(f"\nChi phí mỗi chất: {cost['n_dock_jobs_per_compound']} lần dock "
              f"(exhaustiveness {cost['exhaustiveness']}), "
              f"{cost['seconds_per_compound'] or '?'} giây — nguồn: {cost['source']}")

        table = applicability_domain_table()
        if table.get("status") == "da_do":
            print(f"\nMiền áp dụng, đo trên CV ({table['n_bins']} ngũ phân vị):")
            for name, b in table["bins"].items():
                errs = ", ".join(f"{k[5:]}={v}" for k, v in b["expected_rmse"].items())
                print(f"  {name}: n={b['n']}, Tanimoto {b['tanimoto_range']}, {errs}")
        else:
            print(f"\nMiền áp dụng: CHƯA ĐO — {table.get('reason')}")

        print("\nHai cảnh báo in cùng mỗi dự đoán:")
        for w in mandatory_warnings():
            print(f"  - {w}")

        try:
            cols = ifp_column_order()
            print(f"\nThứ tự cột IFP cố định: {len(cols)} cột từ provenance.csv")
        except FileNotFoundError as err:
            print(f"\nThứ tự cột IFP: {err}")
        return 0

    smiles = list(args.smiles or [])
    if args.smiles_file:
        smiles += [l.strip() for l in args.smiles_file.read_text().splitlines() if l.strip()]

    try:
        rows = predict_new(smiles, cfg)
    except (FileNotFoundError, NotImplementedError) as err:
        print(f"DỪNG: {err}", file=sys.stderr)
        return 1

    for w in mandatory_warnings():
        print(f"CẢNH BÁO: {w}")
    print()
    for r in rows:
        if not r["ok"]:
            print(f"{r['smiles_input']}: LỖI — {r['error']}")
            continue
        print(f"{r['smiles_input']}")
        print(f"  pIC50 = {r['pic50_pred']} ± {r['uncertainty']} "
              f"(nguồn: {r['uncertainty_sources']})")
        print(f"  Tanimoto tới train = {r['max_tanimoto_to_train']} "
              f"-> ngũ phân vị {r['domain_bin']}, sai số kỳ vọng "
              f"{r.get('expected_rmse_in_bin')}")
        if r.get("pains"):
            print(f"  PAINS: {r['pains']}")
        if r.get("extrapolation_warning"):
            print(f"  {r['extrapolation_warning']}")
        print(f"  {r['note_3d']}")

    if args.out:
        import pandas as pd
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"\nĐã ghi {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
