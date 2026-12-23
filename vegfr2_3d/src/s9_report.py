"""
S9 — Báo cáo và kỷ luật.

Giữ đúng khuôn của báo cáo v1, vì khuôn đó làm việc tốt:
  - Sổ giả thuyết tiếp tục đánh số từ H39, KHÔNG đánh số lại, để tham chiếu
    H1-H39 trong báo cáo cũ không đổi.
  - Phát biểu bị bác bỏ phải RÚT LẠI CÔNG KHAI, như H25 đã làm.
  - Thang ba mốc trên MỌI con số RMSE: hằng số, 2D, sàn nhiễu.
  - Script nằm trong repo, không nằm ở thư mục tạm.
  - KHÔNG để file báo cáo 0 byte. Một cấu hình chưa chạy thì GHI LÀ CHƯA CHẠY,
    không tạo file trống.
  - Test chỉ chạm MỘT LẦN, và chỉ sau khi S8 đã chốt phán quyết trên CV.
    Ghi vào reports/test_set_log.md.

Chạy:
  python src/s9_report.py --status          # trạng thái mọi stage
  python src/s9_report.py --hypotheses      # sổ giả thuyết
  python src/s9_report.py --check-empty     # bắt file báo cáo rỗng
  python src/s9_report.py --touch-test      # ghi nhận lần chạm test (CHỈ MỘT LẦN)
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
        "tested_by": "S7 họ A nhánh B -> S8",
        "verdict": None,
        "evidence_level": None,
    },
    "H42": {
        "statement": "Mức gây hại của nhánh B (nếu có) là do PHA LOÃNG đặc trưng, "
                     "không phải do IFP vô ích (ΔD ≈ ΔB).",
        "tested_by": "S7 họ A nhánh D -> S8, đại lượng ΔB − ΔD",
        "verdict": None,
        "evidence_level": None,
    },
    "H43": {
        "statement": "Phần IFP độc lập với 2D có mang tín hiệu dự đoán.",
        "tested_by": "S7 họ A nhánh E -> S8",
        "verdict": None,
        "evidence_level": None,
    },
    "H44": {
        "statement": "Scalar GNINA số chiều thấp cho tín hiệu rõ hơn IFP đầy đủ "
                     "(ΔF < ΔB), tức tín hiệu có thật nhưng biểu diễn đầy đủ quá thưa.",
        "tested_by": "S7 họ A nhánh F -> S8",
        "verdict": None,
        "evidence_level": None,
    },
    "H45": {
        "statement": "Lợi ích của IFP TẬP TRUNG ở scaffold xa train, không trải đều.",
        "tested_by": "S8 phân tầng theo Tanimoto",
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
    # --- họ B, thêm theo mục S7 và S7b của doc ------------------------------
    "H47": {
        "statement": "GNINA zero-shot kèm hiệu chỉnh tuyến tính hai tham số (B1) "
                     "vượt baseline 2D.",
        "tested_by": "S7 họ B cấu hình B1 -> S8",
        "verdict": None,
        "evidence_level": None,
        "note": "Hầu như không ai báo mốc này. Không có nó thì mọi con số "
                "transfer learning phía sau không có gì để so.",
    },
    "H48": {
        "statement": "Đầu hồi quy mới trên embedding đóng băng (B2) vượt mốc B1.",
        "tested_by": "S7 họ B cấu hình B2, cổng thứ tự -> S8",
        "verdict": None,
        "evidence_level": None,
        "note": "Doc S7: nếu B2 và B3 không vượt được hai tham số của B1 thì mọi "
                "thứ phía sau là công vô ích.",
    },
    "H49": {
        "statement": "Fine-tune khối conv cuối (B3) KHÔNG lặp lại thất bại của "
                     "ResNet-18 trên cùng 7.444 mẫu.",
        "tested_by": "S7 họ B cấu hình B3 -> S8",
        "verdict": None,
        "evidence_level": None,
        "note": "B3 về cấu trúc là ĐÚNG thí nghiệm đã cho train 0,342 so với val "
                "0,827. Khác biệt có lợi duy nhất: backbone đúng miền. Rủi ro cỡ "
                "mẫu thì y hệt — vì vậy B3 có điều kiện chạy, không chạy mặc định.",
    },
    "H50": {
        "statement": "B1 trông tốt bất thường trên nhóm chất mà GNINA đã thấy nhãn "
                     "ái lực lúc huấn luyện (giao với PDBbind).",
        "tested_by": "S7 họ B, tách nhóm rò rỉ theo leakage_report.md của S0",
        "verdict": None,
        "evidence_level": None,
        "note": "Nếu xác nhận, con số B1 dùng để so với họ A là số KHÔNG CÓ nhóm giao.",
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
    "S7a": ["reports/predictions_oof_a.csv", "reports/s7_model_a.json"],
    "S7b": ["reports/s7_model_b.json"],
    "S8": ["reports/s8_results.md", "reports/predictions_oof.csv"],
    "S9": ["reports/hypotheses.md"],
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

    Doc S9: "Bảng 29 của v1 liệt kê sáu file rỗng; một cấu hình chưa chạy thì
    ghi là chưa chạy, không tạo file trống."
    """
    bad = []
    for p in REPORTS.rglob("*"):
        if p.is_file() and p.stat().st_size == 0:
            bad.append(str(p.relative_to(C.REPO_ROOT)))
    return bad


def collect_verdicts() -> dict:
    """Đọc phán quyết từ báo cáo cổng, từ S8 và từ họ B, điền vào sổ giả thuyết."""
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

    s8 = REPORTS / "s8_results.json"
    if s8.exists():
        data = json.loads(s8.read_text())
        r = data.get("results", {})
        for h, key in (("H41", "B"), ("H43", "E"), ("H44", "F"), ("H47", "B1")):
            if key in r and "verdict" in r[key]:
                verdicts[h] = r[key]["verdict"]
        if "dilution_corrected" in r:
            d = r["dilution_corrected"]
            verdicts["H42"] = (
                "xac_nhan" if abs(d["delta_B_minus_delta_D"]) < 0.01 else "bac_bo"
            )
        strat = r.get("B", {}).get("stratified", {}).get("max_tanimoto_to_train", {})
        if strat:
            verdicts["H45"] = "bac_bo" if strat.get("flat_warning") else "xac_nhan"
        if "B2" in r and "beats_b1_benchmark" in r["B2"]:
            verdicts["H48"] = "xac_nhan" if r["B2"]["beats_b1_benchmark"] else "bac_bo"
        if "B3" in r and "beats_b1_benchmark" in r["B3"]:
            verdicts["H49"] = "xac_nhan" if r["B3"]["beats_b1_benchmark"] else "bac_bo"

    # Rò rỉ B1: so RMSE trên nhóm giao với phần còn lại (doc S7b).
    sb = REPORTS / "s7_model_b.json"
    if sb.exists():
        b1 = json.loads(sb.read_text()).get("configs", {}).get("B1", {})
        ls = b1.get("leakage_split")
        if ls:
            verdicts["H50"] = (
                "xac_nhan" if ls["rmse_on_leaked"] < ls["rmse_excluding_leaked"] - 0.05
                else "bac_bo"
            )
    return verdicts


def family_b_status() -> dict:
    """Cấu hình nào của họ B đã chạy, cấu hình nào chưa và vì sao.

    Doc S9 cấm file báo cáo rỗng: "một cấu hình chưa chạy thì GHI LÀ CHƯA CHẠY".
    Hàm này là chỗ ghi điều đó cho họ B.
    """
    path = REPORTS / "s7_model_b.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text()).get("configs", {})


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

    status = family_b_status()
    if status:
        lines += ["", "## Họ B — cấu hình nào đã chạy", "",
                  "| Cấu hình | Trạng thái | Lý do nếu chưa chạy |",
                  "| --- | --- | --- |"]
        for code, st in status.items():
            lines.append(f"| {code} | {st.get('state', '?')} | {st.get('reason', '—')} |")

    notes = [(c, h["note"]) for c, h in HYPOTHESES.items() if h.get("note")]
    if notes:
        lines += ["", "## Ghi chú", ""] + [f"- **{c}**: {n}" for c, n in notes]
    lines.append("")
    path = REPORTS / "hypotheses.md"
    path.write_text("\n".join(lines))
    return path


def touch_test_set(reason: str) -> Path:
    """Ghi nhận lần chạm tập test. CHỈ ĐƯỢC MỘT LẦN, sau khi S8 chốt phán quyết.

    Doc S9: "Test chỉ chạm một lần, và chỉ sau khi S8 đã chốt phán quyết trên CV."
    """
    path = REPORTS / "test_set_log.md"
    if path.exists() and "## Lần chạm 1" in path.read_text():
        raise RuntimeError(
            f"Tập test ĐÃ bị chạm một lần rồi — xem {path}. Chạm lần thứ hai làm "
            f"hỏng tính một-lần của phép đo. Nếu thật sự cần, ghi lý do vào file đó "
            f"bằng tay và nêu rõ trong mục giới hạn của báo cáo."
        )
    s8 = REPORTS / "s8_results.json"
    if not s8.exists():
        raise RuntimeError("Chưa có reports/s8_results.json — S8 phải chốt phán quyết trước.")

    REPORTS.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([
        "# Nhật ký chạm tập test", "",
        "Tập test chỉ được chạm MỘT LẦN, sau khi S8 đã chốt phán quyết trên CV.", "",
        "## Lần chạm 1", "",
        f"- Thời điểm: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"- `git_sha`: {C.git_sha()}",
        f"- Lý do: {reason}",
        "- Phán quyết S8 tại thời điểm chạm: xem `reports/s8_results.md`", "",
    ]))
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description="S9 — báo cáo và kỷ luật")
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
            print(f"  [{mark}] {stage:<4} {st['progress']}")
            for item in st["outputs"]:
                if not item["exists"]:
                    print(f"        thiếu  {item['path']}")
                elif item["empty"]:
                    print(f"        RỖNG   {item['path']}  <-- doc S9 cấm file 0 byte")
        for code, b in family_b_status().items():
            if b.get("state") != "da_chay":
                print(f"        họ B {code}: chưa chạy — {b.get('reason', '?')}")

    if args.check_empty:
        bad = check_empty_reports()
        if bad:
            print("\nFile báo cáo RỖNG (doc S9 cấm):", file=sys.stderr)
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
