"""
S0 — Kiểm toán, sàn nhiễu, ngưỡng và rò rỉ.

Module này KHÔNG dock gì cả. Nó sinh ra ba thứ mà mọi module sau phụ thuộc:
ngưỡng phán quyết, danh sách co-crystal cho CỔNG 1, và báo cáo rò rỉ.
Chạy trước tiên.

Bốn việc, theo doc:
  1. Tính lại sàn nhiễu  — nhóm theo InChIKey chuẩn hóa, KHÔNG theo SMILES thô.
  2. Suy ra ngưỡng       — chạy baseline 2D qua ĐÚNG khung CV của S7.
  3. Kiểm kê co-crystal  — RCSB theo P35968, giao với 9.306 chất.
  4. Kiểm tra rò rỉ GNINA — chất nào CNNaffinity đã thấy nhãn lúc huấn luyện.

Đầu ra: data/audit/audit.json, data/audit/cocrystal_set.csv,
        reports/leakage_report.md, config/thresholds.yaml (khối decision).

Chạy:
  python src/s0_audit.py --all
  python src/s0_audit.py --cocrystals      # chỉ việc 3, cần mạng
  python src/s0_audit.py --threshold       # chỉ việc 2, tốn vài phút
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

OUT_DIR = C.REPO_ROOT / "data" / "audit"
REPORTS = C.REPO_ROOT / "reports"

RCSB_SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
RCSB_GRAPHQL = "https://data.rcsb.org/graphql"
CHEMCOMP_API = "https://data.rcsb.org/rest/v1/core/chemcomp/{code}"

# Ion, dung môi, chất kết tinh — không phải ligand ức chế.
JUNK_LIGANDS = {
    "SO4", "EDO", "GOL", "ACT", "DTT", "NAG", "CA", "NA", "CS", "HG", "CAC",
    "CL", "MG", "ZN", "PO4", "TRS", "MES", "PEG", "IPA", "DMS", "FMT", "ACY",
    "BME", "MPD", "K", "MN", "NI", "IOD", "BR", "F",
}


# ---------------------------------------------------------------------------
# Việc 1: sàn nhiễu
# ---------------------------------------------------------------------------

def compute_noise_floor(replicates_path: Path, cfg: dict) -> dict:
    """σ_pooled và σ_pairwise, nhóm theo InChIKey CHUẨN HÓA.

    Doc S0 việc 1: "Nhóm phép đo theo InChIKey chuẩn hóa, không theo chuỗi SMILES
    thô như vòng trước." Nhóm theo SMILES thô tách nhầm cùng một chất viết hai kiểu
    thành hai nhóm, làm σ nhỏ đi một cách giả tạo.

    Thiếu file replicates thì KHÔNG bịa số: trả về trạng thái missing để
    audit.json ghi rõ ngưỡng đang dựa trên σ của vòng trước.
    """
    if not replicates_path.exists():
        return {
            "status": "missing_input",
            "path": str(replicates_path),
            "message": (
                "Chưa có file phép đo lặp. S0 không tính lại được sàn nhiễu, nên "
                "ngưỡng vẫn dựa trên σ = 0,683 của vòng trước. Đặt file Excel gốc "
                "(5.385 phép đo / 2.207 chất) vào đúng đường dẫn rồi chạy lại."
            ),
        }

    import pandas as pd

    df = pd.read_excel(replicates_path)
    smi_col = next((c for c in df.columns if c.lower() in ("smiles", "canonical_smiles")), None)
    val_col = next((c for c in df.columns if "pic50" in c.lower() or c.lower() == "label"), None)
    if smi_col is None or val_col is None:
        raise ValueError(
            f"Không tìm thấy cột SMILES / pIC50 trong {replicates_path.name}. "
            f"Các cột có: {list(df.columns)}"
        )

    # Nhóm theo InChIKey chuẩn hóa — dùng CHUNG hàm với S2.
    keys, failures = [], 0
    for smi in df[smi_col]:
        r = C.standardize_smiles(str(smi), cfg)
        keys.append(r.inchikey_full if r.ok else None)
        failures += not r.ok
    df["_key"] = keys
    grouped = df.dropna(subset=["_key"]).groupby("_key")[val_col].apply(list)

    sigma_pooled, n_groups, n_meas = C.pooled_sigma(grouped)
    sigma_pw = C.pairwise_sigma(grouped)
    n_total = df["_key"].nunique()

    return {
        "status": "computed",
        "grouping": "inchikey_full_standardized",
        "sigma_pooled": round(sigma_pooled, 4),
        "sigma_pairwise": round(sigma_pw, 4),
        "n_compounds_with_replicates": n_groups,
        "n_compounds_total": int(n_total),
        "n_measurements": int(n_meas),
        "coverage_fraction": round(n_groups / n_total, 4) if n_total else None,
        "standardization_failures": failures,
        # Doc S0 bẫy 3: σ là ước lượng CÓ GIẢ ĐỊNH.
        "assumption_warning": (
            "σ đo trên tập con có phép đo lặp và giả định nhiễu đồng nhất. "
            "Bảng 11 của báo cáo v1 cho thấy chất đo nhiều lần lại dễ dự đoán hơn, "
            "tức giả định này không chặt. Mọi ngưỡng phụ thuộc vào σ."
        ),
    }


# ---------------------------------------------------------------------------
# Việc 2: suy ra ngưỡng từ baseline 2D chạy trên ĐÚNG khung CV của S7
# ---------------------------------------------------------------------------

def featurize_2d(smiles: list[str], n_bits: int = 2048, radius: int = 2):
    """ECFP4 + descriptor 2D — baseline của nhánh A.

    Giữ ở S0 để ngưỡng được suy ra từ CÙNG một baseline mà S7 sẽ so.
    S7 import đúng hàm này, không tự dựng lại.
    """
    C._require_rdkit()
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    desc_fns = [(n, f) for n, f in Descriptors.descList]
    rows, failed = [], []
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            rows.append(np.full(n_bits + len(desc_fns), np.nan))
            failed.append(i)
            continue
        fp = np.zeros(n_bits, dtype=np.float32)
        for b in gen.GetFingerprint(mol).GetOnBits():
            fp[b] = 1.0
        desc = np.array([_safe_desc(f, mol) for _, f in desc_fns], dtype=np.float32)
        rows.append(np.concatenate([fp, desc]))
    names = [f"ecfp4_{i}" for i in range(n_bits)] + [f"desc_{n}" for n, _ in desc_fns]
    return np.vstack(rows), names, failed


def _safe_desc(fn, mol) -> float:
    try:
        v = fn(mol)
        return float(v) if v is not None else float("nan")
    except Exception:
        return float("nan")


def baseline_2d_cv_rmse(split_path: Path, cfg: dict) -> dict:
    """RMSE của baseline 2D trên ĐÚNG khung CV sẽ dùng ở S7.

    Doc S0 bẫy 4: "Đừng tính ngưỡng từ RMSE trên val. Ngưỡng phải tính trên cùng
    phép đo sẽ dùng để phán quyết." Hàm này vì vậy chạy GroupKFold theo scaffold
    trên 7.444 chất train, giống hệt S7.
    """
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingRegressor

    df = pd.read_csv(split_path)
    train = df[df["split"] == "train"].reset_index(drop=True)

    ev = cfg["evaluation"]
    scaffolds = [C.murcko_scaffold(s) or f"__none_{i}" for i, s in enumerate(train["smiles"])]
    folds = C.make_cv_folds(scaffolds, ev["cv"]["n_splits"], ev["cv"]["fold_seed"])
    C.assert_no_fold_leak(scaffolds, folds)

    X, _, _ = featurize_2d(list(train["smiles"]))
    y = train["label"].to_numpy(float)
    folds = np.asarray(folds)

    oof = np.full(len(y), np.nan)
    for seed in ev["cv"]["model_seeds"]:
        preds = np.full(len(y), np.nan)
        for f in range(ev["cv"]["n_splits"]):
            tr, te = folds != f, folds == f
            model = HistGradientBoostingRegressor(random_state=seed, **ev["model"]["params"])
            model.fit(X[tr], y[tr])
            preds[te] = model.predict(X[te])
        oof = preds if np.isnan(oof).all() else oof + preds
    oof /= len(ev["cv"]["model_seeds"])  # trung bình qua seed

    return {
        "rmse_cv": round(C.rmse(y, oof), 4),
        "pearson_cv": round(C.pearson(y, oof), 4),
        "n_train": len(y),
        "n_folds": ev["cv"]["n_splits"],
        "n_features": X.shape[1],
        "model_seeds": ev["cv"]["model_seeds"],
    }


def derive_threshold(rmse_2d_cv: float, sigma: float) -> dict:
    """headroom = RMSE_2D_CV − σ;  ngưỡng = −1/3 × headroom.

    Doc S0 việc 2: "Ngưỡng là số suy ra từ dữ liệu, không phải số đoán."
    """
    headroom = rmse_2d_cv - sigma
    return {
        "rmse_2d_cv": round(rmse_2d_cv, 4),
        "sigma": round(sigma, 4),
        "headroom_cv": round(headroom, 4),
        "success_threshold": round(-headroom / 3, 4),
        "formula": "success_threshold = -(RMSE_2D_CV - sigma) / 3",
    }


# ---------------------------------------------------------------------------
# Việc 3: kiểm kê co-crystal
# ---------------------------------------------------------------------------

def _post_json(url: str, payload: dict, timeout: int = 60):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "vegfr2-pipeline/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _get_json(url: str, timeout: int = 30):
    req = urllib.request.Request(url, headers={"User-Agent": "vegfr2-pipeline/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def fetch_vegfr2_entries(uniprot: str) -> list[str]:
    """Mọi PDB entry khớp UniProt đã cho."""
    query = {
        "query": {
            "type": "terminal", "service": "text",
            "parameters": {
                "attribute": "rcsb_polymer_entity_container_identifiers."
                             "reference_sequence_identifiers.database_accession",
                "operator": "exact_match", "value": uniprot,
            },
        },
        "return_type": "entry",
        "request_options": {"return_all_hits": True},
    }
    data = _post_json(RCSB_SEARCH, query)
    return [r["identifier"] for r in data.get("result_set", [])]


def fetch_entry_details(pdb_ids: list[str]) -> list[dict]:
    """Metadata + ligand cho một loạt entry, qua GraphQL (một lần gọi)."""
    q = """query($ids:[String!]!){entries(entry_ids:$ids){
        rcsb_id struct{title}
        rcsb_entry_info{experimental_method resolution_combined}
        nonpolymer_entities{nonpolymer_comp{chem_comp{id name formula_weight}}}
        polymer_entities{rcsb_polymer_entity_align{
            reference_database_accession aligned_regions{ref_beg_seq_id length}}}}}"""
    data = _post_json(RCSB_GRAPHQL, {"query": q, "variables": {"ids": pdb_ids}})
    return data["data"]["entries"]


def fetch_ligand_smiles(code: str) -> str | None:
    """SMILES của một ligand từ PDB chemical component dictionary."""
    try:
        data = _get_json(CHEMCOMP_API.format(code=code))
    except Exception:
        return None
    for d in data.get("rcsb_chem_comp_descriptor", {}), :
        for k in ("smilesstereo", "smiles"):
            if d.get(k):
                return d[k]
    for d in data.get("pdbx_chem_comp_descriptor", []):
        if d.get("type", "").upper() == "SMILES_CANONICAL":
            return d.get("descriptor")
    return None


def build_cocrystal_set(split_path: Path, cfg: dict) -> tuple["object", dict]:
    """cocrystal_set.csv: chất nào trong 9.306 có cấu trúc co-crystal với VEGFR2.

    Ghép ở HAI mức (doc S0 bẫy 1):
      - inchikey_full   : ghép CHẶT, phân biệt lập thể -> dùng cho CỔNG 1
      - inchikey_block1 : ghép LỎNG, chỉ kết nối       -> dùng cho báo cáo rò rỉ
    """
    import pandas as pd

    df = pd.read_csv(split_path)
    std = [C.standardize_smiles(s, cfg) for s in df["smiles"]]
    by_full, by_block1 = {}, {}
    for i, r in enumerate(std):
        if r.ok:
            by_full.setdefault(r.inchikey_full, []).append(i)
            by_block1.setdefault(r.inchikey_block1, []).append(i)

    uniprot = cfg["target"]["uniprot"]
    entries = fetch_entry_details(fetch_vegfr2_entries(uniprot))

    rows = []
    ligand_cache: dict[str, C.StandardResult | None] = {}
    for e in entries:
        info = e["rcsb_entry_info"]
        resolution = (info.get("resolution_combined") or [None])[0]
        regions = [
            (r["ref_beg_seq_id"], r["ref_beg_seq_id"] + r["length"] - 1)
            for pe in (e["polymer_entities"] or [])
            for a in (pe["rcsb_polymer_entity_align"] or [])
            if a["reference_database_accession"] == uniprot
            for r in a["aligned_regions"]
        ]
        # Chỉ giữ entry phủ vùng kinase; domain ngoại bào không có túi ATP.
        kinase_domain = any(b <= 1162 and end >= 834 for b, end in regions)

        for comp in e["nonpolymer_entities"] or []:
            chem = comp["nonpolymer_comp"]["chem_comp"]
            code = chem["id"]
            if code in JUNK_LIGANDS:
                continue
            if code not in ligand_cache:
                smi = fetch_ligand_smiles(code)
                ligand_cache[code] = C.standardize_smiles(smi, cfg) if smi else None
            lig = ligand_cache[code]
            if lig is None or not lig.ok:
                continue
            hits_full = by_full.get(lig.inchikey_full, [])
            hits_block1 = by_block1.get(lig.inchikey_block1, [])
            for idx in hits_full or hits_block1:
                rows.append({
                    "mid": int(df.loc[idx, "orig_idx"]),
                    "pdb_id": e["rcsb_id"],
                    "ligand_code": code,
                    "ligand_name": chem.get("name"),
                    "resolution_A": resolution,
                    "method": info.get("experimental_method"),
                    "kinase_domain": kinase_domain,
                    "dfg_state": "",   # S1 điền từ receptors/metadata.csv
                    "split": df.loc[idx, "split"],
                    "match_level": "full" if idx in hits_full else "block1",
                    "dataset_smiles": df.loc[idx, "smiles"],
                    "label_pic50": df.loc[idx, "label"],
                })

    out = pd.DataFrame(rows).drop_duplicates(subset=["mid", "pdb_id", "ligand_code"])
    stats = {
        "n_entries_uniprot": len(entries),
        "n_ligands_checked": len(ligand_cache),
        "n_ligands_resolved": sum(v is not None and v.ok for v in ligand_cache.values()),
        "n_matches_full": int((out["match_level"] == "full").sum()) if len(out) else 0,
        "n_matches_block1": int((out["match_level"] == "block1").sum()) if len(out) else 0,
        "n_unique_compounds": int(out["mid"].nunique()) if len(out) else 0,
        "n_kinase_domain": int(out["kinase_domain"].sum()) if len(out) else 0,
    }
    return out, stats


# ---------------------------------------------------------------------------
# Việc 3b: trùng lặp sau chuẩn hóa (phát sinh từ chính việc chuẩn hóa tautomer)
# ---------------------------------------------------------------------------

def check_duplicates_across_splits(split_path: Path, cfg: dict) -> dict:
    """Chất nào gộp thành một InChIKey sau chuẩn hóa, và có vắt qua split không.

    Vì sao phải kiểm: chuẩn hóa tautomer có thể GỘP hai stereoisomer khác nhau
    thành một khóa (RDKit dời liên kết đôi thì cấu hình E/Z biến mất). Nếu hai
    bản sao đó rơi vào train và test, mô hình thấy nhãn của test lúc huấn luyện.

    Đây là hệ quả trực tiếp của lựa chọn tautomer ở S2, nên phải đo ở S0 trước
    khi lựa chọn đó lan xuống toàn bộ pipeline.
    """
    import pandas as pd

    df = pd.read_csv(split_path)
    std = [C.standardize_smiles(s, cfg) for s in df["smiles"]]
    df = df.assign(
        _key=[r.inchikey_full for r in std],
        _stereo_lost=[r.stereo_lost for r in std],
        _taut_changed=[r.tautomer_changed for r in std],
    )

    dup = df[df.duplicated("_key", keep=False) & df["_key"].notna()]
    groups = []
    for key, g in dup.groupby("_key"):
        groups.append({
            "inchikey": key,
            "n": len(g),
            "splits": sorted(set(g["split"])),
            "spans_splits": g["split"].nunique() > 1,
            "mids": [int(v) for v in g["orig_idx"]],
            "labels": [round(float(v), 4) for v in g["label"]],
            "label_spread": round(float(g["label"].max() - g["label"].min()), 4),
            "smiles": list(g["smiles"]),
            "stereo_lost": bool(g["_stereo_lost"].any()),
        })
    spanning = [g for g in groups if g["spans_splits"]]

    return {
        "n_rows": len(df),
        "n_unique_inchikey_full": int(df["_key"].nunique()),
        "n_unique_inchikey_block1": int(pd.Series([r.inchikey_block1 for r in std]).nunique()),
        "n_stereo_lost": int(sum(r.stereo_lost for r in std)),
        "n_tautomer_changed": int(sum(r.tautomer_changed for r in std)),
        "n_duplicate_groups": len(groups),
        "n_groups_spanning_splits": len(spanning),
        "groups_spanning_splits": spanning,
        "max_label_spread_in_duplicates": (
            max((g["label_spread"] for g in groups), default=0.0)
        ),
        "action_required": (
            "Mỗi nhóm vắt qua split là rò rỉ train/test. Quyết định: gộp về một hàng "
            "(lấy trung bình nhãn) rồi gán lại split, hoặc giữ lập thể bằng cách tắt "
            "chuẩn hóa tautomer. Ghi quyết định vào config và audit.json."
        ) if spanning else "Không có nhóm trùng nào vắt qua split.",
    }


# ---------------------------------------------------------------------------
# Việc 4: rò rỉ GNINA
# ---------------------------------------------------------------------------

def check_gnina_leakage(split_path: Path, cfg: dict, cocrystals=None) -> dict:
    """Chất nào mà CNNaffinity ĐÃ THẤY NHÃN ái lực lúc GNINA huấn luyện.

    Doc S0 việc 4 + rủi ro số 1: VEGFR2 gần như chắc chắn có trong CrossDocked2020.
    Chất vừa nằm trong 9.306 vừa nằm trong PDBbind thì nhánh F bị nhiễm.

    Cần danh sách ligand VEGFR2 của PDBbind và CrossDocked. Hai tập này KHÔNG
    tải tự động được (PDBbind cần đăng ký). Chưa có file thì báo trạng thái
    missing và dùng tập co-crystal làm cận dưới — mọi co-crystal VEGFR2 gần như
    chắc chắn nằm trong CrossDocked2020 vì tập đó dựng từ PDB.
    """
    import pandas as pd

    pdbbind = C.REPO_ROOT / "data" / "raw" / "pdbbind_vegfr2_ligands.txt"
    crossdocked = C.REPO_ROOT / "data" / "raw" / "crossdocked_vegfr2_ligands.txt"
    available = {p.name: p.exists() for p in (pdbbind, crossdocked)}

    result = {
        "external_lists": available,
        "status": "complete" if all(available.values()) else "lower_bound_only",
    }

    if cocrystals is not None and len(cocrystals):
        df = pd.read_csv(split_path)
        train = df[df["split"] == "train"].reset_index(drop=True)
        scaffolds = [C.murcko_scaffold(s) or f"__none_{i}" for i, s in enumerate(train["smiles"])]
        folds = C.make_cv_folds(
            scaffolds, cfg["evaluation"]["cv"]["n_splits"], cfg["evaluation"]["cv"]["fold_seed"]
        )
        fold_of_mid = dict(zip(train["orig_idx"], folds))
        leaked = sorted(set(cocrystals["mid"]) & set(fold_of_mid))
        per_fold: dict[int, int] = {}
        for mid in leaked:
            f = fold_of_mid[mid]
            per_fold[f] = per_fold.get(f, 0) + 1
        result.update({
            "lower_bound_n_leaked": len(leaked),
            "leaked_mids": leaked,
            "distribution_by_fold": per_fold,
            # Doc: "Nếu phần giao rơi không đều vào các fold, Δ của nhánh F bị nhiễm."
            "uneven_across_folds": (
                max(per_fold.values()) > 2 * min(per_fold.values())
                if len(per_fold) == cfg["evaluation"]["cv"]["n_splits"] and min(per_fold.values()) > 0
                else None
            ),
        })
    result["mitigation"] = "Báo kết quả S7 CÓ và KHÔNG CÓ nhóm giao (doc, rủi ro số 1)."
    return result


# ---------------------------------------------------------------------------
# Ghi ngưỡng vào config
# ---------------------------------------------------------------------------

def freeze_thresholds(derived: dict) -> Path:
    """Ghi ngưỡng suy ra được vào config/thresholds.yaml và đánh dấu đã tính.

    KHÔNG tự đặt frozen=true: việc đóng băng là hành động có chủ ý của người chạy,
    kèm một commit. common.require_frozen_thresholds() chặn S7 cho tới lúc đó.
    """
    import yaml
    path = C.CONFIG_DIR / "thresholds.yaml"
    data = yaml.safe_load(path.read_text())
    data["provenance"]["computed_by"] = f"s0_audit.py @ {C.git_sha()}"
    data["provenance"]["source"] = "s0_derived"
    data["headroom"]["cv"] = derived["headroom_cv"]
    data["decision"]["success_threshold"] = derived["success_threshold"]
    data["decision"]["rules"][0]["condition"] = (
        f"delta <= {derived['success_threshold']} and ci95 excludes 0"
    )
    data["decision"]["rules"][1]["condition"] = (
        f"delta < 0 and ci95 excludes 0 and delta > {derived['success_threshold']}"
    )
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return path


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="S0 — kiểm toán, sàn nhiễu, ngưỡng, rò rỉ")
    ap.add_argument("--all", action="store_true", help="Chạy cả bốn việc")
    ap.add_argument("--sigma", action="store_true", help="Việc 1: sàn nhiễu")
    ap.add_argument("--threshold", action="store_true", help="Việc 2: baseline 2D + ngưỡng")
    ap.add_argument("--cocrystals", action="store_true", help="Việc 3: kiểm kê co-crystal")
    ap.add_argument("--leakage", action="store_true", help="Việc 4: rò rỉ GNINA")
    ap.add_argument("--duplicates", action="store_true", help="Việc 3b: trùng lặp vắt qua split")
    ap.add_argument("--freeze", action="store_true", help="Ghi ngưỡng vào config/thresholds.yaml")
    args = ap.parse_args()
    if not any([args.all, args.sigma, args.threshold, args.cocrystals, args.leakage,
                args.duplicates]):
        ap.error("chọn ít nhất một việc, hoặc --all")

    cfg = C.load_config()
    thresholds = C.load_thresholds()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    split_path = C.REPO_ROOT / cfg["paths"]["raw_split"]
    if not split_path.exists():
        print(f"THIẾU đầu vào: {split_path}", file=sys.stderr)
        return 1

    audit: dict = {
        "git_sha": C.git_sha(),
        "standardizer_versions": C.standardizer_versions(),
        "config_paths": cfg["paths"],
    }
    cocrystals = None

    if args.all or args.sigma:
        print("[1/4] Sàn nhiễu ...")
        audit["noise_floor"] = compute_noise_floor(
            C.REPO_ROOT / cfg["paths"]["raw_replicates"], cfg
        )
        print("      ", audit["noise_floor"].get("status"))

    if args.all or args.cocrystals:
        print("[3/4] Kiểm kê co-crystal từ RCSB ...")
        cocrystals, stats = build_cocrystal_set(split_path, cfg)
        cocrystals.to_csv(OUT_DIR / "cocrystal_set.csv", index=False)
        audit["cocrystals"] = stats
        print(f"       {stats['n_unique_compounds']} chất khớp "
              f"(full={stats['n_matches_full']}, block1={stats['n_matches_block1']})")
        if stats["n_unique_compounds"] < thresholds["gate1"]["min_cocrystals_for_power"]:
            print(f"       CẢNH BÁO: dưới {thresholds['gate1']['min_cocrystals_for_power']} "
                  f"co-crystal — CỔNG 1 không đủ lực thống kê, xem doc S3 phần phương án thay thế.")

    if args.all or args.duplicates:
        print("[3b/4] Trùng lặp sau chuẩn hóa ...")
        audit["duplicates"] = check_duplicates_across_splits(split_path, cfg)
        d = audit["duplicates"]
        print(f"       {d['n_duplicate_groups']} nhóm trùng, "
              f"{d['n_groups_spanning_splits']} nhóm VẮT QUA split")
        print(f"       mất lập thể: {d['n_stereo_lost']}, đổi tautomer: {d['n_tautomer_changed']}")
        if d["n_groups_spanning_splits"]:
            print(f"       CẢNH BÁO: rò rỉ train/test. {d['action_required']}")

    if args.all or args.leakage:
        print("[4/4] Rò rỉ GNINA ...")
        if cocrystals is None and (OUT_DIR / "cocrystal_set.csv").exists():
            import pandas as pd
            cocrystals = pd.read_csv(OUT_DIR / "cocrystal_set.csv")
        audit["gnina_leakage"] = check_gnina_leakage(split_path, cfg, cocrystals)
        print("      ", audit["gnina_leakage"]["status"])

    if args.all or args.threshold:
        print("[2/4] Baseline 2D trên khung CV của S7 (vài phút) ...")
        baseline = baseline_2d_cv_rmse(split_path, cfg)
        audit["baseline_2d"] = baseline
        nf = audit.get("noise_floor", {})
        sigma = nf.get("sigma_pooled") or thresholds["reference_scale"]["noise_floor"]["sigma_pooled"]
        audit["threshold"] = derive_threshold(baseline["rmse_cv"], sigma)
        audit["threshold"]["sigma_source"] = (
            "s0_computed" if nf.get("status") == "computed" else "bao_cao_v1"
        )
        print("       RMSE_2D_CV =", C.three_point_scale(baseline["rmse_cv"], thresholds))
        print("       ngưỡng     =", audit["threshold"]["success_threshold"])
        if args.freeze:
            print("       ghi vào", freeze_thresholds(audit["threshold"]))

    (OUT_DIR / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False))
    _write_leakage_report(audit)
    C.write_manifest(
        "S0", OUT_DIR,
        inputs=[split_path, C.CONFIG_DIR / "pipeline.yaml"],
        outputs=[OUT_DIR / "audit.json", OUT_DIR / "cocrystal_set.csv",
                 REPORTS / "leakage_report.md"],
    )
    print(f"\nĐã ghi {OUT_DIR / 'audit.json'}")
    return 0


def _write_leakage_report(audit: dict) -> None:
    leak = audit.get("gnina_leakage")
    if not leak:
        return
    lines = [
        "# Báo cáo rò rỉ nhãn qua GNINA",
        "",
        f"`git_sha`: {audit['git_sha']}",
        "",
        "## Vấn đề",
        "",
        "VEGFR2 gần như chắc chắn có trong CrossDocked2020, tập huấn luyện của GNINA CNN.",
        "Chất vừa nằm trong 9.306 vừa nằm trong PDBbind là chất mà `CNNaffinity` **đã nhìn",
        "thấy nhãn ái lực** lúc GNINA huấn luyện. Nếu phần giao rơi không đều vào các fold,",
        "Δ của nhánh F bị nhiễm.",
        "",
        "## Trạng thái",
        "",
        f"- Trạng thái: `{leak['status']}`",
        f"- Danh sách ngoài: {leak['external_lists']}",
    ]
    if "lower_bound_n_leaked" in leak:
        lines += [
            f"- Cận dưới số chất rò rỉ: **{leak['lower_bound_n_leaked']}**",
            f"- Phân bố theo fold CV: {leak['distribution_by_fold']}",
            f"- Lệch giữa các fold: {leak['uneven_across_folds']}",
        ]
    lines += ["", "## Giảm thiểu", "", leak["mitigation"], ""]
    (REPORTS / "leakage_report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
