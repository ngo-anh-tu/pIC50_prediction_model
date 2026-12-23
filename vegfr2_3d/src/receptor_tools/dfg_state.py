"""
Phân loại trạng thái DFG (DFG-in / DFG-out) của các cấu trúc VEGFR2 kinase domain.

Phương pháp: tiêu chí hình học của Dunbrack (Modi & Dunbrack, PNAS 2019,
"Defining a new nomenclature for the structures of active and inactive kinases").
Đo hai khoảng cách tới nguyên tử CZ (carbon đầu vòng thơm) của DFG-Phe:

    D1 = khoảng cách từ CA của residue (alphaC-Glu + 4)  tới  CZ của DFG-Phe
    D2 = khoảng cách từ CA của beta3-Lys                 tới  CZ của DFG-Phe

Ý nghĩa: DFG-Phe nằm ở túi kỵ nước sau (back pocket) hay ở túi ATP.
    DFG-in    : D1 <= 11 A  va  D2 >= 11 A   (Phe ở back pocket, túi ATP mở)
    DFG-out   : D1 >  11 A  va  D2 <  11 A   (Phe lật vào túi ATP, mở back pocket
                                              cho nhánh đuôi của type-II inhibitor)
    DFG-inter : các trường hợp còn lại (trạng thái trung gian / "DFG-inter")

Residue của VEGFR2 (UniProt P35968, đã kiểm tra trực tiếp từ sequence):
    beta3-Lys   = K868   (nằm trong motif VAVK, xuất hiện duy nhất 1 lần)
    alphaC-Glu  = E885   -> alphaC-Glu+4 = L889
    DFG motif   = D1046-F1047-G1048  (motif "DFG" xuất hiện duy nhất 1 lần)

Author numbering trong file PDB KHÔNG phải lúc nào cũng trùng UniProt (một số
cấu trúc lệch +17), nên script dò vị trí bằng motif VAVK và DFG rồi suy ra offset,
thay vì tin vào số residue ghi trong file.

Cách chạy:
    python Data/dfg_classification.py                      # phân loại, chỉ in bảng
    python Data/dfg_classification.py --split              # phân loại rồi chia vào thư mục
    python Data/dfg_classification.py --split --copy       # chia bằng cách sao chép
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import sys
from pathlib import Path

# Mặc định đọc/ghi ở data/raw/pdb, cùng chỗ với fetch_rcsb.py.
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "pdb"

# Ngưỡng của Dunbrack 2019, đơn vị angstrom.
D_CUTOFF = 11.0

# Vị trí theo UniProt P35968.
BETA3_LYS = 868
ALPHAC_GLU = 885
DFG_ASP = 1046

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M", "SEP": "S", "TPO": "T", "PTR": "Y",
}

# Vùng kinase của P35968 (residue 780-1180), nhúng sẵn để script chạy được offline.
# Dùng để kiểm tra chéo offset: sau khi dò bằng motif, phải đạt identity cao với chuỗi này.
REGION_START = 780
REGION_SEQ = (
    "LLLVIILRTVKRANGGELKTGYLSIVMDPDELPLDEHCERLPYDASKWEFPRDRLKLGKPLGRGAFGQVI"
    "EADAFGIDKTATCRTVAVKMLKEGATHSEHRALMSELKILIHIGHHLNVVNLLGACTKPGGPLMVIVEFC"
    "KFGNLSTYLRSKRNEFVPYKTKGARFRQGKDYVGAIPVDLKRRLDSITSSQSSASSGFVEEKSLSDVEEE"
    "EAPEDLYKDFLTLEHLICYSFQVAKGMEFLASRKCIHRDLAARNILLSEKNVVKICDFGLARDIYKDPDY"
    "VRKGDARLPLKWMAPETIFDRVYTIQSDVWSFGVLLWEIFSLGASPYPGVKIDEEFCRRLKEGTRMRAPD"
    "YTTPEMYQTMLDCWHGEPSQRPTFSELVEHLGNLLQANAQQDGKDYIVLPI"
)
MIN_IDENTITY = 0.90

# Residue mong đợi tại các vị trí UniProt dùng để đo (để kiểm tra chéo).
EXPECTED = {BETA3_LYS: "K", ALPHAC_GLU: "E", ALPHAC_GLU + 4: "L", DFG_ASP: "D", DFG_ASP + 1: "F"}


# Ánh xạ trạng thái -> thư mục khi dùng --split.
# DFG-inter gộp vào DFG-out: ở các cấu trúc này DFG-Phe đã rời khỏi back pocket
# (D1 > 11 A) hoặc nằm chen giữa, và KLIFS cũng xếp cả 5 ca vào out / out-like.
# Ba cấu trúc thiếu hẳn DFG-Phe thì không xếp bừa, để riêng một thư mục.
FOLDER_MAP = {
    "DFG-in": "DFG-in",
    "DFG-out": "DFG-out",
    "DFG-inter": "DFG-out",
    "unknown": "DFG-undetermined",
    "mixed": "DFG-undetermined",
}

KLIFS_API = "https://klifs.net/api/structures_pdb_list?pdb-codes={ids}"


class ResidueError(Exception):
    """Không xác định được residue cần thiết trong chuỗi."""


def parse_pdb(path: Path) -> dict[str, dict[int, dict]]:
    """Đọc ATOM records -> {chain: {resnum: {'name': 'PHE', 'atoms': {'CZ': (x,y,z)}}}}.

    Với altloc, giữ nguyên tử có occupancy cao nhất.
    """
    chains: dict[str, dict[int, dict]] = {}
    for line in path.read_text(errors="replace").splitlines():
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        resname = line[17:20].strip()
        if resname not in AA3_TO_1:  # bỏ nước, ion, ligand
            continue
        if line[26].strip():  # insertion code -> bỏ qua, không gặp ở VEGFR2
            continue
        try:
            resnum = int(line[22:26])
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
        try:
            occ = float(line[54:60])
        except ValueError:
            occ = 1.0

        residue = chains.setdefault(line[21], {}).setdefault(resnum, {"name": resname, "atoms": {}, "occ": {}})
        atom = line[12:16].strip()
        # Chỉ ghi đè nếu altloc này có occupancy cao hơn.
        if atom not in residue["atoms"] or occ > residue["occ"].get(atom, -1):
            residue["atoms"][atom] = xyz
            residue["occ"][atom] = occ
    return chains


def _identity(residues: dict[int, dict], offset: int) -> tuple[int, int]:
    """Đếm số residue khớp với REGION_SEQ khi áp dụng offset; trả về (khớp, tổng so sánh)."""
    matched = compared = 0
    for num, res in residues.items():
        idx = num - offset - REGION_START
        if 0 <= idx < len(REGION_SEQ):
            compared += 1
            matched += REGION_SEQ[idx] == AA3_TO_1[res["name"]]
    return matched, compared


def find_uniprot_offset(residues: dict[int, dict]) -> int:
    """Suy ra offset (author_resnum - uniprot_resnum) từ motif VAVK và DFG.

    Hai motif này đều chỉ xuất hiện 1 lần trong P35968, nên vị trí là duy nhất.
    """
    nums = sorted(residues)
    seq = "".join(AA3_TO_1[residues[n]["name"]] for n in nums)

    offsets = {}
    for motif, uniprot_start in (("VAVK", 865), ("DFG", DFG_ASP)):
        hits = [i for i in range(len(seq) - len(motif) + 1) if seq[i:i + len(motif)] == motif]
        # Motif phải nằm trên các residue liên tiếp về numbering (không vắt qua chỗ đứt chuỗi).
        hits = [i for i in hits if nums[i + len(motif) - 1] - nums[i] == len(motif) - 1]
        if len(hits) == 1:
            offsets[motif] = nums[hits[0]] - uniprot_start

    if not offsets:
        raise ResidueError("không tìm thấy motif VAVK hoặc DFG")
    if len(set(offsets.values())) > 1:
        raise ResidueError(f"hai motif cho offset khác nhau: {offsets}")
    offset = next(iter(offsets.values()))

    # Kiểm tra chéo: offset đúng thì chuỗi quan sát phải trùng gần như hoàn toàn với
    # VEGFR2. Chốt này bắt trường hợp motif khớp nhầm, hoặc file không phải VEGFR2.
    matched, compared = _identity(residues, offset)
    if compared < 50 or matched / compared < MIN_IDENTITY:
        raise ResidueError(
            f"offset {offset} chỉ cho identity {matched}/{compared} với VEGFR2 "
            f"(cần >= {MIN_IDENTITY:.0%}) - có thể không phải VEGFR2 hoặc numbering lạ"
        )
    return offset


def _distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.dist(a, b)


def measure_chain(residues: dict[int, dict]) -> dict:
    """Tính D1, D2 cho một chain và trả về kết quả phân loại."""
    offset = find_uniprot_offset(residues)

    def get(uniprot_num: int, atom: str) -> tuple[float, float, float]:
        num = uniprot_num + offset
        residue = residues.get(num)
        if residue is None:
            raise ResidueError(f"thiếu residue {uniprot_num} (author {num})")
        one = AA3_TO_1[residue["name"]]
        if one != EXPECTED[uniprot_num]:
            raise ResidueError(f"residue {uniprot_num} là {one}, mong đợi {EXPECTED[uniprot_num]}")
        if atom not in residue["atoms"]:
            raise ResidueError(f"thiếu nguyên tử {atom} của residue {uniprot_num}")
        return residue["atoms"][atom]

    phe_cz = get(DFG_ASP + 1, "CZ")
    d1 = _distance(get(ALPHAC_GLU + 4, "CA"), phe_cz)
    d2 = _distance(get(BETA3_LYS, "CA"), phe_cz)

    if d1 <= D_CUTOFF and d2 >= D_CUTOFF:
        state = "DFG-in"
    elif d1 > D_CUTOFF and d2 < D_CUTOFF:
        state = "DFG-out"
    else:
        state = "DFG-inter"
    return {"offset": offset, "D1": round(d1, 2), "D2": round(d2, 2), "state": state}


def classify_file(path: Path) -> dict:
    """Phân loại một file PDB; tính cho từng chain rồi gộp lại."""
    chains = parse_pdb(path)
    per_chain, errors = {}, {}
    for chain_id, residues in sorted(chains.items()):
        try:
            per_chain[chain_id] = measure_chain(residues)
        except ResidueError as err:
            errors[chain_id] = str(err)

    states = {m["state"] for m in per_chain.values()}
    if not states:
        state = "unknown"
    elif len(states) == 1:
        state = next(iter(states))
    else:
        state = "mixed"  # các chain trong cùng file không cùng trạng thái

    return {
        "pdb_id": path.stem,
        "state": state,
        "n_chains": len(chains),
        "chains": per_chain,
        "errors": errors,
    }


def fetch_klifs(pdb_ids: list[str]) -> dict[str, str]:
    """Lấy trạng thái DFG do KLIFS curate, để đối chiếu độc lập. Lỗi mạng -> trả về rỗng."""
    import json
    import urllib.request
    try:
        url = KLIFS_API.format(ids=",".join(pdb_ids))
        with urllib.request.urlopen(url, timeout=60) as response:
            entries = json.load(response)
    except Exception as err:  # không để lỗi mạng làm hỏng phần phân loại
        print(f"[cảnh báo] không lấy được dữ liệu KLIFS: {err}", file=sys.stderr)
        return {}
    states: dict[str, set] = {}
    for e in entries:
        states.setdefault(e["pdb"].upper(), set()).add(e["DFG"])
    return {k: ",".join(sorted(v)) for k, v in states.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description="Phân loại DFG-in / DFG-out cho cấu trúc VEGFR2.")
    parser.add_argument("--dir", default=str(DATA_DIR), help="Thư mục chứa file .pdb")
    parser.add_argument("--split", action="store_true", help="Chia file vào thư mục DFG-in / DFG-out")
    parser.add_argument("--copy", action="store_true", help="Dùng với --split: sao chép thay vì di chuyển")
    parser.add_argument("--csv", default=str(DATA_DIR / "vegfr2_dfg_states.csv"), help="File CSV kết quả")
    parser.add_argument("--klifs", action="store_true", help="Đối chiếu thêm với trạng thái KLIFS curate")
    args = parser.parse_args()

    files = sorted(Path(args.dir).glob("*.pdb"))
    if not files:
        print(f"Không có file .pdb nào trong {args.dir}", file=sys.stderr)
        return 1

    results = [classify_file(f) for f in files]
    klifs = fetch_klifs([r["pdb_id"] for r in results]) if args.klifs else {}

    rows = []
    print(f"{'PDB':6} {'state':10} {'D1':>6} {'D2':>6}  chains")
    for r in results:
        detail = "  ".join(
            f"{c}:{m['state'].replace('DFG-', '')} D1={m['D1']} D2={m['D2']}" for c, m in r["chains"].items()
        )
        first = next(iter(r["chains"].values()), None)
        d1 = f"{first['D1']:6.2f}" if first else "     -"
        d2 = f"{first['D2']:6.2f}" if first else "     -"
        print(f"{r['pdb_id']:6} {r['state']:10} {d1} {d2}  {detail}")
        for chain, err in r["errors"].items():
            print(f"{'':6} {'':10} {'':6} {'':6}  [chain {chain}] {err}", file=sys.stderr)
        rows.append({
            "pdb_id": r["pdb_id"],
            "dfg_state": r["state"],
            "n_chains": r["n_chains"],
            "D1_angstrom": first["D1"] if first else "",
            "D2_angstrom": first["D2"] if first else "",
            "per_chain": detail,
            "klifs_dfg": klifs.get(r["pdb_id"], "") if args.klifs else "",
            "folder": FOLDER_MAP[r["state"]],
            "notes": "; ".join(f"chain {c}: {e}" for c, e in r["errors"].items()),
        })

    with open(args.csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nĐã ghi {args.csv}")

    counts: dict[str, int] = {}
    for r in results:
        counts[r["state"]] = counts.get(r["state"], 0) + 1
    print("Tổng: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))

    if args.split:
        move = shutil.copy2 if args.copy else shutil.move
        for r in results:
            dest_dir = Path(args.dir) / FOLDER_MAP[r["state"]]
            dest_dir.mkdir(parents=True, exist_ok=True)
            src = Path(args.dir) / f"{r['pdb_id']}.pdb"
            move(str(src), str(dest_dir / src.name))
        verb = "Đã sao chép" if args.copy else "Đã chuyển"
        print(f"{verb} {len(results)} file vào các thư mục con theo trạng thái.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
