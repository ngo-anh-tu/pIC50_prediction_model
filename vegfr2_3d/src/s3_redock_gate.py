"""
S3 — CỔNG 1: kiểm định redock.

Module này trả lời câu hỏi mà toàn bộ phần còn lại của pipeline GIẢ ĐỊNH là đúng:
pose có đúng không. Nó cũng là nơi DUY NHẤT có ground truth, nên là nơi duy nhất
chọn được tiêu chí pose một cách có căn cứ.

Hai phép đo, không phải một:
  - Self-dock : dock lại ligand vào chính receptor nó kết tinh cùng -> CẬN TRÊN.
                Self-dock hỏng nghĩa là lỗi ở thiết lập docking, không phải độ khó.
  - Cross-dock: dock vào ensemble, LOẠI TRỪ receptor gốc -> ĐIỀU KIỆN THỰC TẾ,
                và là con số dùng để phán quyết (9.306 chất sản xuất đều cross-dock).

Phán quyết (chốt trong config/thresholds.yaml trước khi chạy):
  >= 50% cross-dock top-1 RMSD < 2 A, CẢ HAI nhóm type  -> đi tiếp S4
  >= 50% toàn bộ nhưng một type < 30%                   -> đi tiếp, chỉ dùng nhánh đạt
  < 50%                                                 -> DỪNG, viết reports/gate1.md

Việc thứ hai, quan trọng không kém: CHỌN TIÊU CHÍ POSE BẰNG DỮ LIỆU. Trên tập
co-crystal, đo xem tiêu chí nào chọn đúng trạng thái DFG thật: CNNscore,
CNNaffinity, Vina score, hay strain.

Dự đoán của tác giả doc, ghi ra để KIỂM ĐỊNH chứ không để tin:
  - CNNaffinity thiên về DFG-out (pocket sâu hơn, kín hơn -> điểm tiếp xúc cao hơn)
  - strain thiên về DFG-in (conformation duỗi qua gatekeeper căng hơn)
Nếu đúng, cả hai là CONFOUND chứ không phải bộ chọn, và phải đo độ lệch hệ thống
đó để TRỪ ở S5.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import docking_engine as DE  # noqa: E402

REPORTS = C.REPO_ROOT / "reports"
WORK_DIR = C.REPO_ROOT / "docking" / "redock"


def symmetry_corrected_rmsd(ref_mol, probe_mol) -> float:
    """RMSD có hiệu chỉnh đối xứng (doc S3: bắt buộc).

    Không hiệu chỉnh thì một vòng phenyl quay 180 độ — về hóa học là cùng một pose —
    bị tính thành RMSD lớn, và tỷ lệ đạt của CỔNG 1 thấp giả tạo.
    """
    from rdkit.Chem import rdMolAlign
    return rdMolAlign.GetBestRMS(probe_mol, ref_mol)


def classify_ligand_type(dfg_state_of_structure: str) -> str:
    """Phân nhóm type I / type II theo trạng thái DFG của phức co-crystal.

    Doc S3: phân tầng theo type I và type II, vì hai nhóm có độ khó khác hẳn nhau
    và một con số gộp sẽ che mất việc một nhóm hỏng hoàn toàn.
    """
    return {"DFG-in": "type_I", "DFG-out": "type_II"}.get(dfg_state_of_structure, "unknown")


def criterion_accuracy(poses_by_criterion: dict, true_state: dict) -> dict:
    """Tỷ lệ mỗi tiêu chí chọn ĐÚNG trạng thái DFG thật, phân tầng theo type.

    poses_by_criterion: {mid: {criterion: state_được_chọn}}
    true_state:         {mid: trạng thái thật từ co-crystal}
    """
    out: dict[str, dict] = {}
    criteria = {c for v in poses_by_criterion.values() for c in v}
    for crit in sorted(criteria):
        per_type: dict[str, list] = {}
        for mid, chosen in poses_by_criterion.items():
            if crit not in chosen or mid not in true_state:
                continue
            t = classify_ligand_type(true_state[mid])
            per_type.setdefault(t, []).append(chosen[crit] == true_state[mid])
        out[crit] = {
            t: {"n": len(v), "accuracy": round(sum(v) / len(v), 4)}
            for t, v in per_type.items() if v
        }
        allv = [x for v in per_type.values() for x in v]
        out[crit]["overall"] = {
            "n": len(allv),
            "accuracy": round(sum(allv) / len(allv), 4) if allv else None,
        }
    return out


def measure_branch_bias(scores_in: list, scores_out: list) -> dict:
    """Độ lệch hệ thống giữa hai nhánh, để S5 TRỪ trước khi tính chênh lệch.

    Doc S5 nhóm 2: "Pocket DFG-out sâu hơn và kín hơn nên hàm chấm điểm dựa trên
    tiếp xúc có xu hướng cho điểm cao hơn bất kể sự thật. Không trừ thì IFP_delta
    và ΔCNNaffinity mang theo một hằng số cộng thêm và cờ nhánh thắng gần như
    luôn chỉ về một phía."
    """
    import statistics
    if not scores_in or not scores_out:
        return {"status": "không đủ dữ liệu"}
    mi, mo = statistics.mean(scores_in), statistics.mean(scores_out)
    return {
        "mean_dfg_in": round(mi, 4),
        "mean_dfg_out": round(mo, 4),
        "bias_out_minus_in": round(mo - mi, 4),
        "n_in": len(scores_in),
        "n_out": len(scores_out),
        "apply_at_s5": "Trừ bias_out_minus_in khỏi điểm nhánh out trước khi tính delta.",
    }


def verdict_from_rmsd(per_type_pass: dict, thresholds: dict) -> dict:
    """Áp bảng phán quyết của CỔNG 1."""
    g = thresholds["gate1"]
    overall = per_type_pass.get("overall", {}).get("pass_fraction")
    types = {k: v["pass_fraction"] for k, v in per_type_pass.items() if k != "overall"}
    if overall is None:
        return {"verdict": "khong_do_du_lieu", "action": "DỪNG"}
    if overall >= g["pass_fraction"] and all(v >= g["pass_fraction"] for v in types.values()):
        return {"verdict": "dat", "action": "đi tiếp S4"}
    if overall >= g["pass_fraction"] and any(
        v < g["partial_pass_min_per_type"] for v in types.values()
    ):
        weak = [k for k, v in types.items() if v < g["partial_pass_min_per_type"]]
        return {
            "verdict": "dat_mot_phan",
            "action": f"đi tiếp nhưng CHỈ dùng nhánh đạt; nhóm yếu: {weak}. "
                      f"Ghi rõ phạm vi kết luận bị thu hẹp.",
        }
    if overall >= g["pass_fraction"]:
        return {"verdict": "dat", "action": "đi tiếp S4"}
    return {
        "verdict": "khong_dat",
        "action": "DỪNG. Viết reports/gate1.md và kết thúc hướng này. "
                  "Pose sai biến IFP thành nhiễu CÓ CẤU TRÚC, nguy hiểm hơn nhiễu trắng.",
    }


def write_gate1_report(payload: dict) -> Path:
    """Ghi reports/gate1.md kèm git_sha, KỂ CẢ khi phán quyết là dừng.

    Doc: "Một cổng không đạt vẫn là kết quả có giá trị công bố."
    """
    REPORTS.mkdir(parents=True, exist_ok=True)
    v = payload.get("verdict", {})
    lines = [
        "# CỔNG 1 — kiểm định redock", "",
        f"`git_sha`: {payload['git_sha']}",
        f"Engine: {payload.get('engine', '?')}",
        f"Số co-crystal: {payload.get('n_cocrystals', 0)}", "",
        "## Phán quyết", "",
        f"**{v.get('verdict', '?')}** — {v.get('action', '?')}", "",
        "## RMSD cross-dock top-1 (con số phán quyết)", "",
        "| Nhóm | n | % RMSD < 2 Å | RMSD trung vị |", "| --- | --- | --- | --- |",
    ]
    for name, st in (payload.get("cross_dock") or {}).items():
        lines.append(
            f"| {name} | {st.get('n', 0)} | {st.get('pass_fraction', 0):.1%} | "
            f"{st.get('median_rmsd', float('nan')):.2f} |"
        )
    lines += [
        "", "## RMSD self-dock (cận trên)", "",
        "Self-dock hỏng nghĩa là lỗi ở thiết lập docking, không phải độ khó bài toán.", "",
        "| Nhóm | n | % RMSD < 2 Å |", "| --- | --- | --- |",
    ]
    for name, st in (payload.get("self_dock") or {}).items():
        lines.append(f"| {name} | {st.get('n', 0)} | {st.get('pass_fraction', 0):.1%} |")
    lines += ["", "## Tiêu chí chọn trạng thái — chọn bằng DỮ LIỆU", ""]
    acc = payload.get("criterion_accuracy") or {}
    if acc:
        lines += ["| Tiêu chí | type I | type II | chung |", "| --- | --- | --- | --- |"]
        for crit, per in acc.items():
            lines.append(
                f"| `{crit}` | {per.get('type_I', {}).get('accuracy', '—')} | "
                f"{per.get('type_II', {}).get('accuracy', '—')} | "
                f"{per.get('overall', {}).get('accuracy', '—')} |"
            )
    else:
        lines.append("Chưa chạy.")
    lines += ["", "## Độ lệch hệ thống giữa hai nhánh", "",
              "```json", json.dumps(payload.get("branch_bias", {}), indent=2, ensure_ascii=False),
              "```", ""]
    if payload.get("notes"):
        lines += ["## Ghi chú", ""] + [f"- {n}" for n in payload["notes"]] + [""]
    path = REPORTS / "gate1.md"
    path.write_text("\n".join(lines))
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description="S3 — CỔNG 1 redock")
    ap.add_argument("--dry-run", action="store_true",
                    help="Chỉ kiểm tra điều kiện tiên quyết, không dock")
    args = ap.parse_args()

    cfg = C.load_config()
    thresholds = C.load_thresholds()
    notes = []

    # --- điều kiện tiên quyết -------------------------------------------------
    cocrystal_path = C.REPO_ROOT / "data" / "audit" / "cocrystal_set.csv"
    box_path = C.REPO_ROOT / "receptors" / "box.json"
    missing = [p for p in (cocrystal_path, box_path) if not p.exists()]
    if missing:
        print("THIẾU đầu vào:", file=sys.stderr)
        for p in missing:
            print(f"  {p}  (chạy S0 --cocrystals và S1 --box trước)", file=sys.stderr)
        return 1

    import pandas as pd
    cocrystals = pd.read_csv(cocrystal_path)
    box = json.loads(box_path.read_text())
    n_cc = cocrystals["mid"].nunique() if len(cocrystals) else 0
    print(f"co-crystal: {n_cc} chất")

    if not box.get("superposed"):
        print(f"\nDỪNG: {box['warning']}", file=sys.stderr)
        print("CỔNG 1 chạy trên hộp chưa superpose sẽ cho RMSD sai hệ thống.",
              file=sys.stderr)
        return 1

    if n_cc < thresholds["gate1"]["min_cocrystals_for_power"]:
        notes.append(
            f"Chỉ {n_cc} co-crystal, dưới ngưỡng {thresholds['gate1']['min_cocrystals_for_power']}: "
            f"CỔNG 1 KHÔNG đủ lực thống kê. Doc S3 cho phép phương án thay thế yếu hơn "
            f"(mở rộng sang kinase họ gần, hoặc đánh giá bằng tính nhất quán qua nhiều seed). "
            f"Tính nhất quán KHÔNG phải độ chính xác: một pose sai vẫn có thể lặp lại ổn định."
        )
        print(f"CẢNH BÁO: {notes[-1]}")

    try:
        engine, binary = DE.resolve_engine(cfg)
    except DE.EngineUnavailable as err:
        print(f"\nDỪNG: {err}", file=sys.stderr)
        return 1
    print(f"engine: {engine} ({binary})")
    missing_cols = sorted(
        set(DE.ENGINE_SCORE_COLUMNS["gnina"]) - set(DE.ENGINE_SCORE_COLUMNS[engine])
    )
    if missing_cols:
        notes.append(
            f"Engine `{engine}` không cung cấp {missing_cols}. Việc thứ hai của S3 "
            f"(so sánh CNNscore/CNNaffinity làm tiêu chí chọn trạng thái) KHÔNG chạy được. "
            f"Dự đoán 'CNNaffinity thiên về DFG-out' vẫn chưa kiểm định."
        )
        print(f"CẢNH BÁO: thiếu cột {missing_cols}")

    receptors = _selected_receptors()
    if not receptors:
        print("\nTHIẾU receptor .pdbqt. Chạy S1 --prepare (cần obabel/ADFR).",
              file=sys.stderr)
        if args.dry_run:
            print("(dry-run: bỏ qua)")
        else:
            return 1
    print(f"receptor: {len(receptors)} file .pdbqt")

    if args.dry_run:
        payload = {
            "git_sha": C.git_sha(), "engine": engine, "n_cocrystals": n_cc,
            "verdict": {"verdict": "chua_chay", "action": "dry-run"},
            "notes": notes,
        }
        print("\nĐã ghi", write_gate1_report(payload))
        return 0

    raise NotImplementedError(
        "Vòng lặp redock chưa nối. Cần theo thứ tự:\n"
        "  1. S1 --prepare  -> receptors/*/<pdb>.pdbqt (cần obabel hoặc ADFR)\n"
        "  2. S1 superpose  -> box.json có superposed=true\n"
        "  3. Cài gnina     -> để so sánh tiêu chí chọn trạng thái có ý nghĩa\n"
        "Khi đủ ba thứ đó, phần còn lại của module này là vòng lặp gọi "
        "docking_engine.run_docking() rồi symmetry_corrected_rmsd(), và các hàm "
        "thống kê/báo cáo ở trên đã sẵn sàng."
    )


def _selected_receptors() -> list[Path]:
    """Receptor đã chọn ở S1, đọc từ receptors/metadata.csv."""
    meta = C.REPO_ROOT / "receptors" / "metadata.csv"
    if not meta.exists():
        return []
    import pandas as pd
    df = pd.read_csv(meta)
    picked = df[df["selected"]] if "selected" in df else df
    out = []
    for _, row in picked.iterrows():
        sub = "dfg_in" if row["dfg_state"] == "DFG-in" else "dfg_out"
        p = C.REPO_ROOT / "receptors" / sub / f"{row['pdb_id']}.pdbqt"
        if p.exists():
            out.append(p)
    return out


if __name__ == "__main__":
    sys.exit(main())
