"""
S8 — Báo cáo và kỷ luật.

Giữ đúng khuôn của báo cáo v1, vì khuôn đó làm việc tốt:
  - Sổ giả thuyết tiếp tục đánh số từ H39, KHÔNG đánh số lại, để tham chiếu
    H1-H39 trong báo cáo cũ không đổi.
  - Phát biểu bị bác bỏ phải RÚT LẠI CÔNG KHAI, như H25 đã làm.
  - Thang ba mốc trên MỌI con số RMSE: hằng số, 2D, sàn nhiễu.
  - Script nằm trong repo, không nằm ở thư mục tạm.
  - KHÔNG để file báo cáo 0 byte. Một cấu hình chưa chạy thì GHI LÀ CHƯA CHẠY,
    không tạo file trống.
  - Test chỉ chạm MỘT LẦN, và chỉ sau khi S7 đã chốt phán quyết trên CV.
    Ghi vào reports/test_set_log.md.

Chạy:
  python src/s8_report.py --status          # trạng thái mọi stage
  python src/s8_report.py --hypotheses      # sổ giả thuyết
  python src/s8_report.py --check-empty     # bắt file báo cáo rỗng
  python src/s8_report.py --touch-test      # ghi nhận lần chạm test (CHỈ MỘT LẦN)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

REPORTS = C.REPO_ROOT / "reports"

# Sổ giả thuyết tiếp tục từ H39. Mỗi mệnh đề kèm phán quyết và mức bằng chứng.
HYPOTHESES = {
    "H39": {
        "statement": "Pose docking vào VEGFR2 đủ đúng để IFP mang tín hiệu "
                     "(cross-dock top-1 RMSD < 2 Å ở >= 50% số ca).",
        "tested_by": "S3 / CỔNG 1",
        "verdict": None,
        "evidence_level": None,
    },
    "H40": {
        "statement": "IFP mang thông tin mà đặc trưng 2D chưa có "
                     "(trung vị R² dự báo từ 2D < 0,7).",
        "tested_by": "S6 / CỔNG 2",
        "verdict": None,
        "evidence_level": None,
    },
    "H41": {
        "statement": "Thêm IFP vào baseline 2D hạ RMSE trên CV ít nhất 1/3 headroom.",
        "tested_by": "S7 nhánh B",
        "verdict": None,
        "evidence_level": None,
    },
    "H42": {
        "statement": "Mức gây hại của nhánh B (nếu có) là do PHA LOÃNG đặc trưng, "
                     "không phải do IFP vô ích (ΔD ≈ ΔB).",
        "tested_by": "S7 nhánh D, đại lượng ΔB − ΔD",
        "verdict": None,
        "evidence_level": None,
    },
    "H43": {
        "statement": "Phần IFP độc lập với 2D có mang tín hiệu dự đoán.",
        "tested_by": "S7 nhánh E",
        "verdict": None,
        "evidence_level": None,
    },
    "H44": {
        "statement": "Scalar GNINA số chiều thấp cho tín hiệu rõ hơn IFP đầy đủ "
                     "(ΔF < ΔB), tức tín hiệu có thật nhưng biểu diễn đầy đủ quá thưa.",
        "tested_by": "S7 nhánh F",
        "verdict": None,
        "evidence_level": None,
    },
    "H45": {
        "statement": "Lợi ích của IFP TẬP TRUNG ở scaffold xa train, không trải đều.",
        "tested_by": "S7 phân tầng theo Tanimoto",
        "verdict": None,
        "evidence_level": None,
        "note": "Lợi ích phẳng qua mọi tầng là dấu hiệu rò rỉ hoặc may mắn, "
                "không phải tín hiệu 3D thật.",
    },
    "H46": {
        "statement": "CNNaffinity thiên về DFG-out và strain thiên về DFG-in, "
                     "tức cả hai là CONFOUND chứ không phải bộ chọn trạng thái.",
        "tested_by": "S3 việc thứ hai",
        "verdict": None,
        "evidence_level": None,
        "note": "Dự đoán của tác giả doc, ghi ra để KIỂM ĐỊNH chứ không để tin.",
    },
}

# Các stage và đầu ra bắt buộc của chúng.
STAGE_OUTPUTS = {
    "S0": ["data/audit/audit.json", "data/audit/cocrystal_set.csv", "reports/leakage_report.md"],
    "S1": ["receptors/residue_map.csv", "receptors/metadata.csv", "receptors/box.json"],
    "S2": ["ligands/prepared.sdf", "ligands/prep_log.csv", "ligands/flags.csv"],
    "S3": ["reports/gate1.md"],
    "S4": ["docking/scores.parquet", "docking/failures.csv"],
    "S5": ["features/ifp_in.parquet", "features/ifp_out.parquet",
           "features/ifp_delta.parquet", "features/gnina_scalars.parquet",
           "features/provenance.csv"],
    "S6": ["reports/gate2.md"],
    "S7": ["reports/s7_results.md", "reports/predictions_oof.csv"],
}


def stage_status() -> dict:
    """Trạng thái từng stage: đầu ra nào đã có, file nào rỗng."""
    out = {}
    for stage, paths in STAGE_OUTPUTS.items():
        items = []
        for rel in paths:
            p = C.REPO_ROOT / rel
            items.append({
                "path": rel,
                "exists": p.exists(),
                "bytes": p.stat().st_size if p.exists() else 0,
                "empty": p.exists() and p.stat().st_size == 0,
            })
        done = sum(i["exists"] and not i["empty"] for i in items)
        out[stage] = {
            "outputs": items,
            "complete": done == len(items),
            "progress": f"{done}/{len(items)}",
        }
    return out


def check_empty_reports() -> list[str]:
    """Bắt file báo cáo 0 byte.

    Doc S8: "Bảng 29 của v1 liệt kê sáu file rỗng; một cấu hình chưa chạy thì
    ghi là chưa chạy, không tạo file trống."
    """
    bad = []
    for p in REPORTS.rglob("*"):
        if p.is_file() and p.stat().st_size == 0:
            bad.append(str(p.relative_to(C.REPO_ROOT)))
    return bad


def collect_verdicts() -> dict:
    """Đọc phán quyết từ các báo cáo cổng và S7, điền vào sổ giả thuyết."""
    verdicts = {}
    g1 = REPORTS / "gate1.md"
    if g1.exists():
        text = g1.read_text()
        for v in ("khong_dat", "dat_mot_phan", "dat", "chua_chay"):
            if f"**{v}**" in text:
                verdicts["H39"] = v
                break
    g2 = REPORTS / "gate2.md"
    if g2.exists():
        text = g2.read_text()
        for v in ("kenh_doc_lap", "pha_tron", "du_thua_con_duoi", "dung"):
            if f"**{v}**" in text:
                verdicts["H40"] = v
                break
    s7 = REPORTS / "s7_results.json"
    if s7.exists():
        data = json.loads(s7.read_text())
        r = data.get("results", {})
        for h, branch in (("H41", "B"), ("H43", "E"), ("H44", "F")):
            if branch in r and "verdict" in r[branch]:
                verdicts[h] = r[branch]["verdict"]
        if "dilution_corrected" in r:
            d = r["dilution_corrected"]
            verdicts["H42"] = (
                "xac_nhan" if abs(d["delta_B_minus_delta_D"]) < 0.01 else "bac_bo"
            )
        strat = r.get("stratified_B", {}).get("max_tanimoto_to_train", {})
        if strat:
            verdicts["H45"] = "bac_bo" if strat.get("flat_warning") else "xac_nhan"
    return verdicts


def write_hypothesis_log() -> Path:
    """reports/hypotheses.md — sổ giả thuyết, đánh số tiếp từ H39."""
    REPORTS.mkdir(parents=True, exist_ok=True)
    verdicts = collect_verdicts()
    lines = [
        "# Sổ giả thuyết (tiếp từ H39)", "",
        f"`git_sha`: {C.git_sha()}",
        f"Cập nhật: {datetime.now(timezone.utc).isoformat(timespec='seconds')}", "",
        "Đánh số tiếp từ báo cáo v1, KHÔNG đánh số lại, để tham chiếu H1–H39 trong",
        "báo cáo cũ không đổi. Phát biểu bị bác bỏ phải RÚT LẠI CÔNG KHAI.", "",
        "| Mã | Phát biểu | Kiểm bởi | Phán quyết |",
        "| --- | --- | --- | --- |",
    ]
    for code, h in HYPOTHESES.items():
        v = verdicts.get(code) or "chưa chạy"
        lines.append(f"| {code} | {h['statement']} | {h['tested_by']} | **{v}** |")
    notes = [(c, h["note"]) for c, h in HYPOTHESES.items() if h.get("note")]
    if notes:
        lines += ["", "## Ghi chú", ""] + [f"- **{c}**: {n}" for c, n in notes]
    lines.append("")
    path = REPORTS / "hypotheses.md"
    path.write_text("\n".join(lines))
    return path


def touch_test_set(reason: str) -> Path:
    """Ghi nhận lần chạm tập test. CHỈ ĐƯỢC MỘT LẦN, sau khi S7 chốt phán quyết.

    Doc S8: "Test chỉ chạm một lần, và chỉ sau khi S7 đã chốt phán quyết trên CV."
    """
    path = REPORTS / "test_set_log.md"
    if path.exists() and "## Lần chạm 1" in path.read_text():
        raise RuntimeError(
            f"Tập test ĐÃ bị chạm một lần rồi — xem {path}. Chạm lần thứ hai làm "
            f"hỏng tính một-lần của phép đo. Nếu thật sự cần, ghi lý do vào file đó "
            f"bằng tay và nêu rõ trong mục giới hạn của báo cáo."
        )
    s7 = REPORTS / "s7_results.json"
    if not s7.exists():
        raise RuntimeError("Chưa có reports/s7_results.json — S7 phải chốt phán quyết trước.")

    REPORTS.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([
        "# Nhật ký chạm tập test", "",
        "Tập test chỉ được chạm MỘT LẦN, sau khi S7 đã chốt phán quyết trên CV.", "",
        "## Lần chạm 1", "",
        f"- Thời điểm: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"- `git_sha`: {C.git_sha()}",
        f"- Lý do: {reason}",
        f"- Phán quyết S7 tại thời điểm chạm: xem `reports/s7_results.md`", "",
    ]))
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description="S8 — báo cáo và kỷ luật")
    ap.add_argument("--status", action="store_true", help="Trạng thái mọi stage")
    ap.add_argument("--hypotheses", action="store_true", help="Ghi sổ giả thuyết")
    ap.add_argument("--check-empty", action="store_true", help="Bắt file báo cáo rỗng")
    ap.add_argument("--touch-test", metavar="LÝ_DO", help="Ghi nhận lần chạm test")
    args = ap.parse_args()
    if not any([args.status, args.hypotheses, args.check_empty, args.touch_test]):
        args.status = True

    if args.status:
        print("Trạng thái pipeline:\n")
        for stage, st in stage_status().items():
            mark = "x" if st["complete"] else " "
            print(f"  [{mark}] {stage}  {st['progress']}")
            for item in st["outputs"]:
                if not item["exists"]:
                    print(f"        thiếu  {item['path']}")
                elif item["empty"]:
                    print(f"        RỖNG   {item['path']}  <-- doc S8 cấm file 0 byte")

    if args.check_empty:
        bad = check_empty_reports()
        if bad:
            print("\nFile báo cáo RỖNG (doc S8 cấm):", file=sys.stderr)
            for b in bad:
                print(f"  {b}", file=sys.stderr)
            return 1
        print("\nKhông có file báo cáo rỗng.")

    if args.hypotheses:
        print("\nĐã ghi", write_hypothesis_log())

    if args.touch_test:
        print("\nĐã ghi", touch_test_set(args.touch_test))

    return 0


if __name__ == "__main__":
    sys.exit(main())
