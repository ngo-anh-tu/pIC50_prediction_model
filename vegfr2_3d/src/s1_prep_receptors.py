"""
S1 — Chuẩn bị receptor hai trạng thái.

Mục tiêu là hai ENSEMBLE receptor, không phải hai cấu trúc. Một cấu trúc mỗi
trạng thái là quá ít: trong DFG-in còn tách alphaC-in và alphaC-out, và rotamer
của gatekeeper cùng DFG-Phe thay đổi đáng kể giữa các phức.

Sáu việc theo doc S1:
  1. Tải cấu trúc, giữ một chain, bỏ ligand và ion không liên quan.
  2. Bỏ hết nước ở nhánh chính (ghi quyết định vào cấu hình).
  3. Thêm hydro ở pH 7,4, tối ưu mạng H-bond, giữ backbone cố định.
  4. Superpose về một hệ quy chiếu chung, căn theo residue pocket ổn định.
  5. Dựng bảng ánh xạ numbering về UniProt P35968.   <-- QUAN TRỌNG NHẤT
  6. Định nghĩa hộp docking một lần trong hệ quy chiếu chung.

BẪY LỚN NHẤT (doc S1): numbering residue. IFP là vector có chỉ số là residue;
nếu hai receptor trong cùng ensemble đánh số lệch nhau, cùng một cột IFP mang
hai ý nghĩa khác nhau và đặc trưng thành rác MÀ KHÔNG BÁO LỖI. Toàn bộ IFP phải
viết trong numbering UniProt. tests/test_residue_map.py khẳng định điều đó.

Chạy:
  python src/s1_prep_receptors.py --select      # chọn cấu trúc theo tiêu chí
  python src/s1_prep_receptors.py --residue-map # việc 5
  python src/s1_prep_receptors.py --box         # việc 6
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from receptor_tools import dfg_state  # noqa: E402

RECEPTOR_DIR = C.REPO_ROOT / "receptors"
RAW_PDB_DIR = C.REPO_ROOT / "data" / "raw" / "pdb"


# ---------------------------------------------------------------------------
# Việc 5 (làm trước, vì mọi việc khác phụ thuộc): bảng ánh xạ numbering
# ---------------------------------------------------------------------------

def build_residue_map(pdb_paths: list[Path], cfg: dict) -> tuple[list[dict], list[dict]]:
    """Ánh xạ author numbering -> UniProt cho từng cấu trúc.

    Dò offset bằng motif VAVK (K868) và DFG (D1046) — cả hai chỉ xuất hiện MỘT LẦN
    trong P35968 — rồi kiểm tra chéo bằng sequence identity. Hai phương pháp phải
    cho cùng một offset, nếu không thì báo lỗi chứ không đoán.

    Trả về (bảng ánh xạ landmark, bảng offset mỗi chain).
    """
    landmarks = cfg["target"]["landmarks"]
    mapping_rows, offset_rows = [], []

    for path in sorted(pdb_paths):
        chains = dfg_state.parse_pdb(path)
        for chain_id, residues in sorted(chains.items()):
            try:
                offset = dfg_state.find_uniprot_offset(residues)
            except dfg_state.ResidueError as err:
                offset_rows.append({
                    "pdb_id": path.stem, "chain": chain_id,
                    "offset": None, "status": "FAILED", "error": str(err),
                })
                continue

            matched, compared = dfg_state._identity(residues, offset)
            offset_rows.append({
                "pdb_id": path.stem, "chain": chain_id, "offset": offset,
                "status": "ok", "identity": round(matched / compared, 4),
                "n_residues_compared": compared,
                "author_range": f"{min(residues)}-{max(residues)}",
            })

            for name, uniprot_num in landmarks.items():
                author_num = uniprot_num + offset
                res = residues.get(author_num)
                mapping_rows.append({
                    "pdb_id": path.stem,
                    "chain": chain_id,
                    "landmark": name,
                    "uniprot_resnum": uniprot_num,
                    "author_resnum": author_num,
                    "residue_name": res["name"] if res else "",
                    "present": res is not None,
                    "has_sidechain_tip": bool(
                        res and len(res["atoms"]) > 4
                    ) if res else False,
                })
    return mapping_rows, offset_rows


def verify_residue_map(mapping_rows: list[dict], cfg: dict) -> dict:
    """Khẳng định hinge và gatekeeper ánh xạ về CÙNG một số UniProt ở mọi receptor.

    Doc S1: "Viết một test khẳng định rằng residue hinge và gatekeeper ánh xạ về
    cùng một số UniProt ở mọi receptor, và cho nó chạy cùng make check."
    """
    critical = ["gatekeeper", "hinge_cys", "dfg_phe", "beta3_lys", "alphac_glu"]
    problems = []
    by_landmark: dict[str, set] = {}
    for row in mapping_rows:
        by_landmark.setdefault(row["landmark"], set()).add(row["uniprot_resnum"])
        if row["landmark"] in critical and not row["present"]:
            problems.append(
                f"{row['pdb_id']}:{row['chain']} thiếu {row['landmark']} "
                f"(UniProt {row['uniprot_resnum']})"
            )
    for landmark, nums in by_landmark.items():
        if len(nums) > 1:
            problems.append(f"{landmark} ánh xạ về nhiều số UniProt: {sorted(nums)}")

    expected = {
        "beta3_lys": "LYS", "alphac_glu": "GLU", "dfg_asp": "ASP",
        "dfg_phe": "PHE", "dfg_gly": "GLY", "gatekeeper": "VAL",
        "hinge_glu": "GLU", "hinge_cys": "CYS",
    }
    for row in mapping_rows:
        want = expected.get(row["landmark"])
        if want and row["present"] and row["residue_name"] != want:
            problems.append(
                f"{row['pdb_id']}:{row['chain']} {row['landmark']} là "
                f"{row['residue_name']}, mong đợi {want}"
            )
    return {"ok": not problems, "n_problems": len(problems), "problems": problems}


# ---------------------------------------------------------------------------
# Sàng đột biến điểm — không có trong doc, thêm vào sau khi phát hiện V916T
# ---------------------------------------------------------------------------

# Residue lót túi ATP và back pocket, theo numbering UniProt. Đột biến TRONG
# tập này làm đổi profile tương tác ở ĐÚNG cột IFP mang tên residue đó.
POCKET_RESIDUES = set(
    list(range(915, 923))
    + [841, 848, 864, 865, 866, 867, 868, 884, 885, 886, 889,
       1025, 1043, 1044, 1045, 1046, 1047, 1048]
)


def find_point_mutations(residues: dict, offset: int) -> list[str]:
    """So từng residue quan sát được với wild-type P35968, trả về danh sách đột biến.

    Vì sao cần: 13 trong 42 cấu trúc VEGFR2 mang V916T, một đột biến gatekeeper
    dùng để dễ kết tinh. Gatekeeper kiểm soát lối vào back pocket - đúng thứ
    phân biệt type I với type II mà IFP phải nắm. Trộn mutant vào ensemble thì
    cùng một cột IFP mang hai hóa học khác nhau MÀ KHÔNG BÁO LỖI.

    Phân biệt đột biến với lệch numbering: nếu các residue lân cận đều khớp mà
    chỉ một vị trí lệch, đó là đột biến điểm, không phải sai offset.
    """
    muts = []
    for author_num, res in residues.items():
        u = author_num - offset
        idx = u - dfg_state.REGION_START
        if 0 <= idx < len(dfg_state.REGION_SEQ):
            got = dfg_state.AA3_TO_1[res["name"]]
            want = dfg_state.REGION_SEQ[idx]
            if got != want:
                muts.append(f"{want}{u}{got}")
    return sorted(muts, key=lambda m: int(m[1:-1]))


# ---------------------------------------------------------------------------
# Việc 1: chọn cấu trúc theo tiêu chí
# ---------------------------------------------------------------------------

def score_candidates(pdb_paths: list[Path], cfg: dict, cocrystal_mids: set | None = None):
    """Chấm từng cấu trúc theo bốn tiêu chí của doc S1.

    - Độ phân giải <= 2,5 A
    - Không thiếu residue trong pocket và activation loop quanh DFG
    - Trạng thái DFG xác định bằng PHÉP ĐO HÌNH HỌC, không theo nhãn bài báo
    - Ưu tiên cấu trúc có ligand KHÔNG nằm trong 9.306 chất
    """
    import pandas as pd

    rcfg = cfg["receptors"]
    rows = []
    for path in sorted(pdb_paths):
        result = dfg_state.classify_file(path)
        chains = dfg_state.parse_pdb(path)
        chain_a = chains.get(rcfg["keep_chain"]) or next(iter(chains.values()), {})
        try:
            offset = dfg_state.find_uniprot_offset(chain_a)
        except dfg_state.ResidueError:
            offset = None

        # Residue khuyết trong activation loop (UniProt 1046-1075).
        missing_aloop = (
            [u for u in range(1046, 1076) if (u + offset) not in chain_a]
            if offset is not None else None
        )
        # Residue khuyết trong pocket (hinge + gatekeeper + beta3 + alphaC).
        pocket_nums = list(range(915, 923)) + [864, 865, 866, 867, 868, 885, 886, 889]
        missing_pocket = (
            [u for u in pocket_nums if (u + offset) not in chain_a]
            if offset is not None else None
        )

        mutations = find_point_mutations(chain_a, offset) if offset is not None else []
        pocket_mutations = [m for m in mutations if int(m[1:-1]) in POCKET_RESIDUES]

        rows.append({
            "pdb_id": path.stem,
            "dfg_state": result["state"],
            "D1": (next(iter(result["chains"].values()), {}) or {}).get("D1"),
            "D2": (next(iter(result["chains"].values()), {}) or {}).get("D2"),
            "n_chains": result["n_chains"],
            "uniprot_offset": offset,
            "n_missing_activation_loop": len(missing_aloop) if missing_aloop is not None else None,
            "n_missing_pocket": len(missing_pocket) if missing_pocket is not None else None,
            "missing_pocket_residues": ";".join(map(str, missing_pocket or [])),
            "pocket_complete": (missing_pocket == []) if missing_pocket is not None else False,
            "n_mutations": len(mutations),
            "mutations": ";".join(mutations),
            "pocket_mutations": ";".join(pocket_mutations),
            "wild_type_pocket": not pocket_mutations,
            "errors": "; ".join(f"{k}:{v}" for k, v in result["errors"].items()),
        })
    return pd.DataFrame(rows)


def load_cocrystal_ligands() -> dict:
    """{pdb_id: mid} cho cấu trúc được kết tinh cùng một chất CÓ trong 9.306 chất.

    Đọc từ data/audit/cocrystal_set.csv do S0 sinh. Chưa chạy S0 --cocrystals thì
    trả về rỗng, và tiêu chí 4 bị bỏ qua kèm cảnh báo.
    """
    path = C.REPO_ROOT / "data" / "audit" / "cocrystal_set.csv"
    if not path.exists():
        return {}
    import pandas as pd
    df = pd.read_csv(path)
    return dict(zip(df["pdb_id"], df["mid"])) if len(df) else {}


def select_ensemble(candidates, cfg: dict, resolutions: dict | None = None):
    """Chọn ensemble tối thiểu min_per_state cho mỗi trạng thái.

    Trả về DataFrame có thêm cột `selected` và `reject_reason`, để quyết định
    loại từng cấu trúc đều truy ngược được, không phải hộp đen.
    """
    rcfg = cfg["receptors"]
    df = candidates.copy()
    df["resolution_A"] = df["pdb_id"].map(resolutions or {})
    df["selected"] = False
    df["reject_reason"] = ""

    # Tiêu chí 4 (doc S1): ưu tiên cấu trúc có ligand KHÔNG nằm trong 9.306 chất.
    # Nếu receptor lấy từ phức của chính một chất trong tập, pocket đã được "đúc"
    # quanh chất đó và nó được lợi không công bằng.
    cocrystal = load_cocrystal_ligands()
    df["cocrystal_mid"] = df["pdb_id"].map(cocrystal)
    df["ligand_in_dataset"] = df["cocrystal_mid"].notna()
    if not cocrystal:
        print("CẢNH BÁO: chưa có data/audit/cocrystal_set.csv — bỏ qua tiêu chí 4 "
              "(ưu tiên ligand ngoài tập). Chạy `s0_audit.py --cocrystals` trước.",
              file=sys.stderr)

    for i, row in df.iterrows():
        reasons = []
        if row["dfg_state"] not in ("DFG-in", "DFG-out"):
            reasons.append(f"trạng thái DFG = {row['dfg_state']}")
        res = row["resolution_A"]
        if res is None or (isinstance(res, float) and math.isnan(res)):
            reasons.append("thiếu độ phân giải")
        elif res > rcfg["max_resolution"]:
            reasons.append(f"độ phân giải {res} > {rcfg['max_resolution']}")
        if rcfg["require_complete_pocket"] and not row["pocket_complete"]:
            reasons.append(f"thiếu residue pocket: {row['missing_pocket_residues']}")
        if rcfg.get("require_wild_type_pocket", True) and row["pocket_mutations"]:
            reasons.append(f"đột biến trong pocket: {row['pocket_mutations']}")
        df.at[i, "reject_reason"] = "; ".join(reasons)

    for state in ("DFG-in", "DFG-out"):
        pool = df[(df["dfg_state"] == state) & (df["reject_reason"] == "")]
        pool = pool.sort_values("resolution_A")
        # Đa dạng rotamer (doc S1): không chọn ba bản sao gần trùng. Chọn tham lam
        # theo độ phân giải nhưng bỏ qua cấu trúc có (D1, D2) quá giống cái đã chọn,
        # vì D1/D2 chính là tọa độ mô tả vị trí DFG-Phe.
        # Xếp cấu trúc có ligand NGOÀI tập lên trước, trong mỗi nhóm thì theo độ
        # phân giải. Chỉ dùng cấu trúc "trong tập" khi không còn đủ lựa chọn.
        if rcfg.get("prefer_ligand_outside_dataset", True):
            pool = pool.sort_values(["ligand_in_dataset", "resolution_A"])

        picked, kept = [], []
        for idx, row in pool.iterrows():
            d = (row["D1"], row["D2"])
            if any(abs(d[0] - k[0]) < 0.4 and abs(d[1] - k[1]) < 0.4 for k in kept):
                df.at[idx, "reject_reason"] = "rotamer DFG gần trùng cấu trúc đã chọn"
                continue
            picked.append(idx)
            kept.append(d)
            if len(picked) >= rcfg.get("max_per_state", 3):
                break
        for idx in pool.index:
            if idx not in picked and not df.at[idx, "reject_reason"]:
                df.at[idx, "reject_reason"] = "vượt max_per_state (dự phòng)"
        df.loc[picked, "selected"] = True
        tainted = [
            (df.at[i, "pdb_id"], int(df.at[i, "cocrystal_mid"]))
            for i in picked if df.at[i, "ligand_in_dataset"]
        ]
        if tainted:
            print(
                f"CẢNH BÁO [{state}]: {len(tainted)}/{len(picked)} receptor đã chọn được "
                f"kết tinh cùng chất CÓ trong tập đánh giá: "
                + ", ".join(f"{p}→mid {m}" for p, m in tainted) + ".\n"
                f"  Doc S1 tiêu chí 4: đánh dấu các chất đó và BÁO KẾT QUẢ S7 CẢ KHI CÓ "
                f"VÀ KHI LOẠI chúng. Danh sách ghi ở receptors/tainted_compounds.csv.",
                file=sys.stderr,
            )
        if len(picked) < rcfg["min_per_state"]:
            print(
                f"CẢNH BÁO: {state} chỉ có {len(pool)} cấu trúc đạt tiêu chí, "
                f"cần tối thiểu {rcfg['min_per_state']}. Nới max_resolution hoặc "
                f"require_complete_pocket trong config, và ghi lại việc nới.",
                file=sys.stderr,
            )
    return df


# ---------------------------------------------------------------------------
# Việc 6: hộp docking
# ---------------------------------------------------------------------------

def compute_box(pdb_paths: list[Path], cfg: dict) -> dict:
    """Hộp docking định nghĩa MỘT LẦN, dùng chung mọi receptor.

    Tâm hộp là trọng tâm của bộ residue pocket; kích thước đủ rộng để chứa cả
    back pocket của DFG-out (doc S1 việc 6).

    LƯU Ý: hộp chỉ dùng chung được SAU khi đã superpose (việc 4). Hàm này giả
    định các file đầu vào đã ở hệ quy chiếu chung và kiểm tra giả định đó bằng
    độ phân tán của tâm; phân tán lớn nghĩa là chưa superpose.
    """
    landmarks = cfg["target"]["landmarks"]
    # Residue lót túi ATP + back pocket, theo numbering UniProt.
    pocket_uniprot = [
        landmarks["beta3_lys"], landmarks["alphac_glu"], landmarks["gatekeeper"],
        landmarks["hinge_cys"], landmarks["dfg_asp"], landmarks["dfg_phe"],
        841, 848, 866, 884, 916, 918, 1025, 1043, 1044,
    ]
    centers = {}
    for path in sorted(pdb_paths):
        chains = dfg_state.parse_pdb(path)
        chain = chains.get(cfg["receptors"]["keep_chain"]) or next(iter(chains.values()), {})
        try:
            offset = dfg_state.find_uniprot_offset(chain)
        except dfg_state.ResidueError:
            continue
        pts = [
            atom
            for u in pocket_uniprot
            if (res := chain.get(u + offset))
            for name, atom in res["atoms"].items()
            if name in ("CA", "CB")
        ]
        if pts:
            centers[path.stem] = tuple(sum(c) / len(pts) for c in zip(*pts))

    if not centers:
        raise RuntimeError("không tính được tâm hộp từ bất kỳ cấu trúc nào")

    import statistics
    cx, cy, cz = (statistics.mean(c[i] for c in centers.values()) for i in range(3))
    spread = max(
        math.dist(c, (cx, cy, cz)) for c in centers.values()
    )
    padding = cfg["docking"]["box_padding_angstrom"]
    # Kích thước: bao trọn mọi nguyên tử pocket của mọi receptor, cộng padding.
    half = max(
        max(abs(a - m) for a, m in zip(c, (cx, cy, cz))) for c in centers.values()
    )
    size = 2 * (half + padding) + 16.0  # 16 A nền cho chiều dài túi ATP + back pocket

    return {
        "center": [round(cx, 3), round(cy, 3), round(cz, 3)],
        "size": [round(size, 1)] * 3,
        "padding_angstrom": padding,
        "n_receptors": len(centers),
        "center_spread_angstrom": round(spread, 3),
        "superposed": spread < 2.0,
        "warning": (
            None if spread < 2.0 else
            f"Tâm pocket phân tán {spread:.1f} A giữa các receptor — CHƯA SUPERPOSE. "
            f"Phải chạy việc 4 (superpose về hệ quy chiếu chung) trước, nếu không "
            f"một hộp dùng chung sẽ lệch khỏi túi ở một số receptor."
        ),
        "per_receptor_center": {k: [round(v, 3) for v in c] for k, c in centers.items()},
    }


# ---------------------------------------------------------------------------
# Việc 2-4: còn cần công cụ ngoài
# ---------------------------------------------------------------------------

def prepare_pdbqt(selected, cfg: dict) -> dict:
    """Việc 1-3: giữ một chain, bỏ ligand/ion/nước, thêm hydro pH 7,4, xuất .pdbqt.

    CẦN CÔNG CỤ NGOÀI chưa có trong máy: obabel hoặc ADFR (prepare_receptor4.py),
    và PDBFixer/PROPKA cho hydro ở pH xác định. Hàm này kiểm tra sự có mặt của
    chúng và dừng với hướng dẫn, thay vì xuất file .pdbqt sai lặng lẽ.
    """
    import shutil as sh
    tools = {t: sh.which(t) for t in ("obabel", "prepare_receptor", "pdb2pqr", "reduce")}
    if not any(tools.values()):
        raise RuntimeError(
            "Không tìm thấy công cụ chuẩn bị receptor nào.\n"
            "Cần MỘT trong các lựa chọn sau:\n"
            "  conda install -c conda-forge openbabel        # obabel\n"
            "  pip install pdb2pqr                           # hydro theo pH\n"
            "  conda install -c hcc adfr-suite               # prepare_receptor\n"
            f"Đã kiểm tra: {tools}\n"
            "Không xuất .pdbqt bằng cách đoán: file receptor sai sẽ làm hỏng toàn "
            "bộ IFP phía sau mà không báo lỗi."
        )
    raise NotImplementedError(
        "Cài công cụ xong thì nối vào đây. Thứ tự bắt buộc: giữ chain -> bỏ "
        "ligand/ion/nước (keep_waters=false) -> thêm hydro pH 7,4 -> superpose "
        "-> xuất .pdbqt. Superpose PHẢI làm trước khi tính hộp."
    )


def superpose_ensemble(pdb_paths: list[Path], cfg: dict) -> dict:
    """Việc 4: superpose mọi receptor về hệ quy chiếu chung.

    Căn theo bộ residue pocket ổn định (cfg.receptors.superpose_on), KHÔNG căn
    toàn protein: activation loop và kinase insert biến thiên mạnh, căn toàn phần
    sẽ kéo túi ATP lệch đi.

    Cần Biopython (có trong env Dynamic_protein) hoặc MDAnalysis. Chưa nối vì
    phải chạy sau prepare_pdbqt để superpose đúng file sẽ đem dock.
    """
    raise NotImplementedError(
        "Chạy sau prepare_pdbqt. Dùng Bio.PDB.Superimposer trên CA của các residue "
        "trong cfg.receptors.superpose_on, ánh xạ qua receptors/residue_map.csv. "
        "Env có Biopython: /opt/anaconda3/envs/Dynamic_protein/bin/python"
    )


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="S1 — chuẩn bị receptor hai trạng thái")
    ap.add_argument("--pdb-dir", default=str(RAW_PDB_DIR), help="Thư mục chứa .pdb thô")
    ap.add_argument("--select", action="store_true", help="Việc 1: chấm và chọn ensemble")
    ap.add_argument("--residue-map", action="store_true", help="Việc 5: bảng ánh xạ numbering")
    ap.add_argument("--box", action="store_true", help="Việc 6: hộp docking")
    ap.add_argument("--prepare", action="store_true", help="Việc 1-4: xuất .pdbqt (cần tool ngoài)")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    cfg = C.load_config()
    RECEPTOR_DIR.mkdir(parents=True, exist_ok=True)
    pdb_paths = sorted(Path(args.pdb_dir).glob("*.pdb"))
    if not pdb_paths:
        print(f"Không có .pdb nào trong {args.pdb_dir}. Chạy trước:\n"
              f"  python src/receptor_tools/fetch_rcsb.py --file <ids.txt> --out {args.pdb_dir}",
              file=sys.stderr)
        return 1
    print(f"{len(pdb_paths)} cấu trúc trong {args.pdb_dir}")

    import pandas as pd
    outputs = []

    if args.all or args.residue_map:
        print("\n[việc 5] Bảng ánh xạ numbering -> UniProt")
        mapping_rows, offset_rows = build_residue_map(pdb_paths, cfg)
        pd.DataFrame(mapping_rows).to_csv(RECEPTOR_DIR / "residue_map.csv", index=False)
        pd.DataFrame(offset_rows).to_csv(RECEPTOR_DIR / "offsets.csv", index=False)
        outputs += [RECEPTOR_DIR / "residue_map.csv", RECEPTOR_DIR / "offsets.csv"]
        check = verify_residue_map(mapping_rows, cfg)
        offsets = {r["offset"] for r in offset_rows if r["offset"] is not None}
        print(f"  offset gặp phải: {sorted(offsets)}")
        status = "ĐẠT" if check["ok"] else f"{check['n_problems']} vấn đề"
        print(f"  kiểm tra landmark: {status}")
        for p in check["problems"][:10]:
            print(f"    - {p}")
        (RECEPTOR_DIR / "residue_map_check.json").write_text(
            json.dumps(check, indent=2, ensure_ascii=False)
        )

    if args.all or args.select:
        print("\n[việc 1] Chấm cấu trúc theo tiêu chí")
        candidates = score_candidates(pdb_paths, cfg)
        resolutions = _load_resolutions()
        selected = select_ensemble(candidates, cfg, resolutions)
        selected.to_csv(RECEPTOR_DIR / "metadata.csv", index=False)
        outputs.append(RECEPTOR_DIR / "metadata.csv")
        # Danh sách chất được lợi không công bằng — S7 phải báo kết quả có và không có.
        tainted = selected[selected["selected"] & selected["ligand_in_dataset"]]
        tainted_path = RECEPTOR_DIR / "tainted_compounds.csv"
        tainted[["pdb_id", "dfg_state", "cocrystal_mid"]].to_csv(tainted_path, index=False)
        outputs.append(tainted_path)
        n_mut = int((selected["pocket_mutations"] != "").sum())
        if n_mut:
            print(f"  loại {n_mut} cấu trúc vì đột biến trong pocket "
                  f"(hay gặp nhất: V916T, gatekeeper)")
        for state in ("DFG-in", "DFG-out"):
            picked = selected[(selected["dfg_state"] == state) & selected["selected"]]
            print(f"  {state}: chọn {len(picked)} — {', '.join(picked['pdb_id'])}")

    if args.all or args.box:
        print("\n[việc 6] Hộp docking")
        box = compute_box(pdb_paths, cfg)
        (RECEPTOR_DIR / "box.json").write_text(json.dumps(box, indent=2, ensure_ascii=False))
        outputs.append(RECEPTOR_DIR / "box.json")
        print(f"  tâm {box['center']}, kích thước {box['size']}")
        if box["warning"]:
            print(f"  CẢNH BÁO: {box['warning']}")

    if args.prepare:
        prepare_pdbqt(None, cfg)

    C.write_manifest("S1", RECEPTOR_DIR, inputs=pdb_paths, outputs=outputs)
    return 0


def _load_resolutions() -> dict:
    """Độ phân giải lấy từ bảng tổng hợp của S0 nếu có, hoặc từ chính file PDB."""
    path = C.REPO_ROOT / "data" / "audit" / "structures.csv"
    if path.exists():
        import pandas as pd
        df = pd.read_csv(path)
        return dict(zip(df["pdb_id"], df["resolution_A"]))
    out = {}
    for p in RAW_PDB_DIR.glob("*.pdb"):
        for line in p.read_text(errors="replace").splitlines():
            if line.startswith("REMARK   2 RESOLUTION."):
                try:
                    out[p.stem] = float(line.split()[3])
                except (ValueError, IndexError):
                    pass
                break
    return out


if __name__ == "__main__":
    sys.exit(main())
