"""
S2 — Chuẩn bị ligand.

Đầu vào: 9.306 SMILES từ split_all.csv.
Đầu ra:  ligands/prepared.sdf, ligands/prep_log.csv, ligands/flags.csv

Sáu việc theo doc S2. Việc 1-2 (chuẩn hóa + tautomer) gọi ĐÚNG hàm
common.standardize_smiles() mà S0 dùng — nếu S0 chuẩn hóa khác S2 thì danh sách
co-crystal không khớp ligand thực sự đem dock (doc S0 bẫy 2).

Ba bẫy doc nêu, và cách module này xử lý:
  - Tautomer đi thẳng vào IFP     -> ghi phiên bản + đếm số chất đổi tautomer
  - Thất bại chuẩn bị KHÔNG ngẫu nhiên -> ghi TẤT CẢ vào prep_log.csv, không bỏ lặng
  - Đừng dùng một conformer       -> sinh n_confs conformer làm điểm khởi đầu

Chạy (cần env có rdkit):
  /opt/anaconda3/envs/CNN_molecular_model/bin/python src/s2_prep_ligands.py
  ... --limit 200      # chạy thử
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

OUT_DIR = C.REPO_ROOT / "ligands"


def flag_pains(mol) -> list[str]:
    """Bộ lọc PAINS. ĐÁNH DẤU, KHÔNG XÓA (doc S2 việc 6)."""
    from rdkit.Chem import FilterCatalog
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    catalog = FilterCatalog.FilterCatalog(params)
    return [e.GetDescription() for e in catalog.GetMatches(mol)]


def flag_suspicious_label(label: float, cfg: dict) -> list[str]:
    """Nhãn đáng ngờ: giá trị mặc định hay dùng và trần pIC50.

    Doc S2 việc 6, tiếp việc số 3 lộ trình v1: các ca nhãn mặc định 525 và
    10.500 nM, nhãn chặn ở pIC50 = 9,00.
    """
    import math
    flags = []
    fcfg = cfg["ligands"]["flags"]
    for nm in fcfg["suspicious_ic50_nm"]:
        if abs(label - (9 - math.log10(nm))) < 1e-4:   # pIC50 = 9 - log10(nM)
            flags.append(f"default_label_{nm:g}nM")
    if abs(label - fcfg["ceiling_pic50"]) < 1e-9:
        flags.append("ceiling_pic50")
    return flags


def undefined_stereocenters(mol) -> list[int]:
    """Tâm bất đối CHƯA xác định. Doc S2 việc 4: sinh cả hai và đánh dấu, hoặc loại."""
    from rdkit import Chem
    return [
        idx for idx, kind in Chem.FindMolChiralCenters(
            mol, includeUnassigned=True, useLegacyImplementation=False
        ) if kind == "?"
    ]


def embed_conformers(mol, cfg: dict):
    """Sinh conformer bằng ETKDG rồi tối ưu MMFF.

    Doc S2 việc 5 + bẫy 3: sinh NHIỀU conformer khởi đầu và để bộ docking tự tìm;
    một conformer duy nhất chính là giới hạn đã làm hẹp kết luận vòng trước.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    ccfg = cfg["ligands"]["conformers"]
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = cfg["docking"]["seed"]
    params.pruneRmsThresh = ccfg["prune_rms"]
    cids = AllChem.EmbedMultipleConfs(mol_h, numConfs=ccfg["n_confs"], params=params)
    if not cids:
        return None, "embed thất bại (ETKDG không sinh được conformer nào)"
    try:
        if ccfg["optimize"].startswith("MMFF"):
            AllChem.MMFFOptimizeMoleculeConfs(
                mol_h, mmffVariant=ccfg["optimize"], maxIters=500
            )
    except Exception as err:
        return mol_h, f"MMFF cảnh báo: {type(err).__name__}: {err}"
    return mol_h, None


def prepare_all(split_path: Path, cfg: dict, limit: int | None = None) -> dict:
    import pandas as pd
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    df = pd.read_csv(split_path)
    if limit:
        df = df.head(limit)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(OUT_DIR / "prepared.sdf"))
    log_rows, flag_rows = [], []
    n_ok = 0

    for _, row in df.iterrows():
        mid = int(row["orig_idx"])
        entry = {
            "mid": mid, "smiles_input": row["smiles"], "split": row["split"],
            "smiles_std": None, "inchikey": None, "n_confs": 0,
            "stage_failed": None, "error": None, "transforms": "",
            "stereo_lost": False, "tautomer_changed": False,
        }

        std = C.standardize_smiles(row["smiles"], cfg)
        entry["transforms"] = ";".join(std.transforms)
        entry["stereo_lost"] = std.stereo_lost
        entry["tautomer_changed"] = std.tautomer_changed
        if not std.ok:
            entry.update(stage_failed="standardize", error=std.error)
            log_rows.append(entry)
            continue
        entry["smiles_std"] = std.smiles_std
        entry["inchikey"] = std.inchikey_full

        mol = Chem.MolFromSmiles(std.smiles_std)
        undefined = undefined_stereocenters(mol)
        pains = flag_pains(mol)
        label_flags = flag_suspicious_label(float(row["label"]), cfg)
        if pains or label_flags or undefined or std.stereo_lost:
            flag_rows.append({
                "mid": mid,
                "pains": ";".join(pains),
                "n_undefined_stereocenters": len(undefined),
                "undefined_atom_idx": ";".join(map(str, undefined)),
                "label_flags": ";".join(label_flags),
                "stereo_lost_in_standardization": std.stereo_lost,
                "tautomer_changed": std.tautomer_changed,
            })

        mol_h, warn = embed_conformers(mol, cfg)
        if mol_h is None:
            entry.update(stage_failed="embed", error=warn)
            log_rows.append(entry)
            continue
        entry["error"] = warn
        entry["n_confs"] = mol_h.GetNumConformers()

        mol_h.SetProp("_Name", str(mid))
        mol_h.SetProp("mid", str(mid))
        mol_h.SetProp("inchikey", std.inchikey_full)
        mol_h.SetProp("split", str(row["split"]))
        mol_h.SetProp("label_pic50", str(row["label"]))
        for cid in range(mol_h.GetNumConformers()):
            writer.write(mol_h, confId=cid)
        n_ok += 1
        log_rows.append(entry)

    writer.close()
    log = pd.DataFrame(log_rows)
    flags = pd.DataFrame(flag_rows)
    log.to_csv(OUT_DIR / "prep_log.csv", index=False)
    flags.to_csv(OUT_DIR / "flags.csv", index=False)

    failed = log[log["stage_failed"].notna()]
    stats = {
        "n_input": len(df),
        "n_prepared": n_ok,
        "n_failed": len(failed),
        "failure_rate": round(len(failed) / len(df), 4) if len(df) else 0.0,
        "failures_by_stage": failed["stage_failed"].value_counts().to_dict(),
        "n_flagged": len(flags),
        "n_pains": int((flags["pains"] != "").sum()) if len(flags) else 0,
        "n_undefined_stereo": int((flags["n_undefined_stereocenters"] > 0).sum()) if len(flags) else 0,
        "n_label_flagged": int((flags["label_flags"] != "").sum()) if len(flags) else 0,
        "n_stereo_lost": int(log["stereo_lost"].sum()),
        "n_tautomer_changed": int(log["tautomer_changed"].sum()),
        "total_conformers": int(log["n_confs"].sum()),
        "standardizer_versions": C.standardizer_versions(),
    }

    # Doc S2 bẫy 2: thất bại chuẩn bị KHÔNG ngẫu nhiên. Đo độ lệch thay vì chỉ đếm.
    if len(failed):
        from rdkit.Chem import Descriptors
        def _props(smis):
            vals = []
            for s in smis:
                m = Chem.MolFromSmiles(str(s))
                if m:
                    vals.append((Descriptors.MolWt(m), Descriptors.NumRotatableBonds(m)))
            return vals
        f_props, ok_props = _props(failed["smiles_input"]), _props(
            log[log["stage_failed"].isna()]["smiles_input"].head(2000)
        )
        if f_props and ok_props:
            stats["failure_bias"] = {
                "mean_mw_failed": round(sum(p[0] for p in f_props) / len(f_props), 1),
                "mean_mw_ok": round(sum(p[0] for p in ok_props) / len(ok_props), 1),
                "mean_rotb_failed": round(sum(p[1] for p in f_props) / len(f_props), 2),
                "mean_rotb_ok": round(sum(p[1] for p in ok_props) / len(ok_props), 2),
                "note": "Chất hỏng lệch về phía lớn và linh động -> xử lý theo "
                        "chính sách thiếu dữ liệu ở S4, không loại khỏi tập đánh giá.",
            }
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="S2 — chuẩn bị ligand")
    ap.add_argument("--limit", type=int, help="Chỉ xử lý N chất đầu (chạy thử)")
    args = ap.parse_args()

    cfg = C.load_config()
    split_path = C.REPO_ROOT / cfg["paths"]["raw_split"]
    if not split_path.exists():
        print(f"THIẾU đầu vào: {split_path}", file=sys.stderr)
        return 1

    stats = prepare_all(split_path, cfg, args.limit)
    print(f"chuẩn bị: {stats['n_prepared']}/{stats['n_input']} "
          f"(thất bại {stats['n_failed']}, tỷ lệ {stats['failure_rate']:.2%})")
    print(f"  conformer tổng cộng : {stats['total_conformers']}")
    print(f"  PAINS               : {stats['n_pains']}")
    print(f"  tâm bất đối chưa rõ : {stats['n_undefined_stereo']}")
    print(f"  nhãn đáng ngờ       : {stats['n_label_flagged']}")
    print(f"  mất lập thể         : {stats['n_stereo_lost']}")
    print(f"  đổi tautomer        : {stats['n_tautomer_changed']}")
    if stats["n_failed"]:
        print(f"  thất bại theo bước  : {stats['failures_by_stage']}")
    if stats.get("failure_bias"):
        b = stats["failure_bias"]
        print(f"  ĐỘ LỆCH thất bại    : MW {b['mean_mw_failed']} vs {b['mean_mw_ok']}, "
              f"rotB {b['mean_rotb_failed']} vs {b['mean_rotb_ok']}")

    if stats["failure_rate"] > cfg["docking"]["max_failure_rate"]:
        print(f"\nDỪNG: tỷ lệ thất bại {stats['failure_rate']:.2%} vượt "
              f"{cfg['docking']['max_failure_rate']:.0%}. Doc S4: thường đó là lỗi "
              f"chuẩn bị ligand hoặc hộp docking quá nhỏ, không phải tính chất dữ liệu.",
              file=sys.stderr)

    import json
    (OUT_DIR / "prep_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    C.write_manifest(
        "S2", OUT_DIR, inputs=[split_path],
        outputs=[OUT_DIR / f for f in ("prepared.sdf", "prep_log.csv", "flags.csv")],
        extra={"stats": stats},
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
