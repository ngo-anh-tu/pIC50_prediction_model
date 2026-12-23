"""
Khẳng định residue hinge và gatekeeper ánh xạ về CÙNG số UniProt ở MỌI receptor.

Doc S1, bẫy lớn nhất: "IFP là vector có chỉ số là residue; nếu hai receptor trong
cùng một ensemble đánh số lệch nhau, cùng một cột IFP sẽ mang hai ý nghĩa khác nhau
và đặc trưng trở thành rác mà KHÔNG BÁO LỖI. Viết một test khẳng định rằng residue
hinge và gatekeeper ánh xạ về cùng một số UniProt ở mọi receptor, và cho nó chạy
cùng make check."

Chạy: pytest tests/test_residue_map.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import common as C  # noqa: E402
import s1_prep_receptors as S1  # noqa: E402
from receptor_tools import dfg_state  # noqa: E402

RESIDUE_MAP = ROOT / "receptors" / "residue_map.csv"
PDB_DIR = ROOT / "data" / "raw" / "pdb"

# Residue mà mọi receptor BẮT BUỘC phải có và phải ánh xạ đúng.
CRITICAL = {
    "beta3_lys": "LYS",
    "alphac_glu": "GLU",
    "gatekeeper": "VAL",
    "hinge_glu": "GLU",
    "hinge_cys": "CYS",
    "dfg_asp": "ASP",
    "dfg_phe": "PHE",
}


@pytest.fixture(scope="module")
def residue_map():
    if not RESIDUE_MAP.exists():
        pytest.skip(f"Chưa có {RESIDUE_MAP} — chạy `python src/s1_prep_receptors.py --residue-map`")
    import pandas as pd
    return pd.read_csv(RESIDUE_MAP)


@pytest.fixture(scope="module")
def selected_only(residue_map):
    """Chỉ xét receptor ĐÃ CHỌN vào ensemble; cấu trúc bị loại không cần đạt."""
    meta = ROOT / "receptors" / "metadata.csv"
    if not meta.exists():
        pytest.skip("Chưa có receptors/metadata.csv — chạy `--select`")
    import pandas as pd
    picked = set(pd.read_csv(meta).query("selected")["pdb_id"])
    if not picked:
        pytest.skip("Chưa chọn receptor nào")
    return residue_map[residue_map["pdb_id"].isin(picked)]


def test_landmark_maps_to_single_uniprot_number(residue_map):
    """Mỗi landmark chỉ được ánh xạ về ĐÚNG MỘT số UniProt, qua mọi cấu trúc."""
    for landmark, group in residue_map.groupby("landmark"):
        nums = set(group["uniprot_resnum"])
        assert len(nums) == 1, (
            f"{landmark} ánh xạ về nhiều số UniProt: {sorted(nums)}. "
            f"Cột IFP mang tên residue này sẽ có hai ý nghĩa khác nhau."
        )


def test_critical_residues_present_in_selected(selected_only):
    """Receptor đã chọn phải có đủ residue then chốt, kèm nguyên tử nhánh bên."""
    missing = [
        f"{r['pdb_id']}:{r['chain']} thiếu {r['landmark']}"
        for _, r in selected_only.iterrows()
        if r["landmark"] in CRITICAL and not r["present"]
    ]
    assert not missing, "Receptor đã chọn thiếu residue then chốt:\n  " + "\n  ".join(missing)


def test_critical_residues_are_wild_type_in_selected(selected_only):
    """Residue then chốt phải đúng loại wild-type, không phải đột biến.

    13/42 cấu trúc VEGFR2 mang V916T (gatekeeper). Gatekeeper kiểm soát lối vào
    back pocket — đúng thứ IFP phải phân biệt giữa type I và type II.
    """
    wrong = [
        f"{r['pdb_id']}:{r['chain']} {r['landmark']} = {r['residue_name']}, "
        f"mong đợi {CRITICAL[r['landmark']]}"
        for _, r in selected_only.iterrows()
        if r["landmark"] in CRITICAL and r["present"]
        and r["residue_name"] != CRITICAL[r["landmark"]]
    ]
    assert not wrong, "Đột biến ở residue then chốt:\n  " + "\n  ".join(wrong)


def test_offset_detection_agrees_with_sequence_identity():
    """Offset dò bằng motif phải TRÙNG offset cho identity cao nhất.

    Hai phương pháp độc lập: motif (VAVK, DFG — mỗi cái chỉ xuất hiện 1 lần trong
    P35968) và chấm điểm identity toàn chuỗi. Lệch nhau nghĩa là mapping đáng ngờ.
    """
    paths = sorted(PDB_DIR.glob("*.pdb"))
    if not paths:
        pytest.skip(f"Không có .pdb trong {PDB_DIR}")

    disagreements = []
    for path in paths:
        for chain_id, residues in dfg_state.parse_pdb(path).items():
            try:
                motif_offset = dfg_state.find_uniprot_offset(residues)
            except dfg_state.ResidueError:
                continue
            scores = [
                (dfg_state._identity(residues, o)[0], o) for o in range(-40, 41)
            ]
            best_matches, best_offset = max(scores)
            if motif_offset != best_offset:
                disagreements.append(
                    f"{path.stem}:{chain_id} motif={motif_offset} identity={best_offset}"
                )
    assert not disagreements, (
        "Offset dò bằng motif lệch khỏi offset identity cao nhất:\n  "
        + "\n  ".join(disagreements)
    )


def test_config_landmarks_match_uniprot_sequence():
    """Số residue trong config phải khớp chuỗi P35968 thật.

    Chốt này bắt lỗi gõ nhầm trong config — ví dụ đặt gatekeeper = 917 (là Glu)
    thay vì 916 (là Val).
    """
    cfg = C.load_config()
    expected_letter = {
        "beta3_lys": "K", "alphac_glu": "E", "gatekeeper": "V",
        "hinge_glu": "E", "hinge_cys": "C",
        "dfg_asp": "D", "dfg_phe": "F", "dfg_gly": "G",
    }
    for name, num in cfg["target"]["landmarks"].items():
        if name not in expected_letter:
            continue
        idx = num - dfg_state.REGION_START
        assert 0 <= idx < len(dfg_state.REGION_SEQ), f"{name}={num} ngoài vùng tham chiếu"
        got = dfg_state.REGION_SEQ[idx]
        assert got == expected_letter[name], (
            f"config đặt {name} = {num}, nhưng P35968 vị trí đó là {got}, "
            f"không phải {expected_letter[name]}"
        )
