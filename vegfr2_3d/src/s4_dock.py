"""
S4 — Docking sản xuất. Giai đoạn tốn kém nhất, CHỈ chạy sau khi CỔNG 1 đạt.

NGUYÊN TẮC TRUNG TÂM (doc S4): dock vào CẢ HAI trạng thái cho MỌI ligand, không
chọn trước. Protein là hằng số qua 9.306 dòng; đại lượng biến thiên theo ligand
không phải nhánh thắng mà là CHÊNH LỆCH giữa hai nhánh. Chọn nhánh thắng rồi bỏ
nhánh thua là xóa đúng cột mang thông tin, biến một đặc trưng thành một bước
tiền xử lý mất mát. Việc chọn là việc của mô hình ở S7.

CHÍNH SÁCH THIẾU DỮ LIỆU — chốt TRƯỚC khi chạy (doc S4):
  Chất không dock được KHÔNG thiếu ngẫu nhiên: phân tử lớn, nhiều liên kết quay,
  hoặc không vừa hộp sẽ hỏng nhiều hơn. Loại chúng khỏi tập đánh giá là thay đổi
  tập đánh giá giữa nhánh 2D và nhánh 3D, và phép so sánh MẤT HIỆU LỰC.

  Bắt buộc: MỌI nhánh ở S7 đánh giá trên CÙNG MỘT tập phân tử. Chất không dock
  được thì điền đặc trưng 3D bằng giá trị thiếu và thêm cột cờ `dock_failed`.
  HistGBM xử lý được giá trị thiếu nguyên bản. Báo thêm kết quả trên tập con dock
  được, nhưng con số PHÁN QUYẾT lấy trên toàn tập.
  tests/test_same_subset.py khẳng định điều này.

Chi phí: 9.306 chất x ~6 receptor ~ 56.000 lần dock. Chạy thử pilot_n_ligands
trước để ước lượng. Nếu quá nặng, GIẢM SỐ RECEPTOR xuống 2 mỗi trạng thái TRƯỚC
khi giảm exhaustiveness.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import docking_engine as DE  # noqa: E402

DOCK_DIR = C.REPO_ROOT / "docking"
POSE_DIR = DOCK_DIR / "poses"


def check_gate1_passed() -> tuple[bool, str]:
    """S4 từ chối chạy khi CỔNG 1 chưa đạt. Cổng là cổng, không phải gợi ý."""
    report = C.REPO_ROOT / "reports" / "gate1.md"
    if not report.exists():
        return False, "Chưa có reports/gate1.md — chạy S3 trước."
    text = report.read_text()
    for verdict, ok in (("**khong_dat**", False), ("**chua_chay**", False),
                        ("**dat_mot_phan**", True), ("**dat**", True)):
        if verdict in text:
            return ok, f"CỔNG 1: {verdict.strip('*')}"
    return False, "Không đọc được phán quyết trong reports/gate1.md"


def plan_jobs(ligand_sdf: Path, receptors: list[Path], limit: int | None = None) -> list[dict]:
    """Liệt kê mọi cặp (ligand, receptor) phải dock. Mỗi ligand x MỌI receptor."""
    from rdkit import Chem
    mids = []
    supplier = Chem.SDMolSupplier(str(ligand_sdf), removeHs=False)
    seen = set()
    for mol in supplier:
        if mol is None:
            continue
        mid = mol.GetProp("mid") if mol.HasProp("mid") else mol.GetProp("_Name")
        if mid not in seen:
            seen.add(mid)
            mids.append(mid)
    if limit:
        mids = mids[:limit]
    return [{"mid": m, "receptor": str(r)} for m in mids for r in receptors]


def estimate_runtime(n_jobs: int, seconds_per_job: float) -> dict:
    total = n_jobs * seconds_per_job
    return {
        "n_jobs": n_jobs,
        "seconds_per_job": round(seconds_per_job, 2),
        "total_hours_1cpu": round(total / 3600, 1),
        "total_hours_8cpu": round(total / 3600 / 8, 1),
        "advice": (
            "Nếu quá nặng: GIẢM SỐ RECEPTOR xuống 2 mỗi trạng thái TRƯỚC khi giảm "
            "exhaustiveness. Exhaustiveness thấp làm hỏng pose; ít receptor chỉ làm "
            "ensemble hẹp hơn, và điều đó ghi được vào mục giới hạn."
        ),
    }


def run_pilot(jobs: list[dict], box: dict, cfg: dict, engine: str, binary: str) -> dict:
    """Chạy thử trên pilot_n_ligands chất để ước lượng thời gian (doc S4 việc 3)."""
    n = cfg["docking"]["pilot_n_ligands"]
    sample = jobs[: n * 1]
    POSE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ok = 0
    for job in sample:
        out = POSE_DIR / "_pilot" / f"{job['mid']}_{Path(job['receptor']).stem}.sdf"
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = DE.build_command(
            engine, binary, Path(job["receptor"]),
            C.REPO_ROOT / "ligands" / "prepared.sdf", out, box, cfg,
        )
        success, _ = DE.run_docking(cmd)
        ok += success
    elapsed = time.time() - t0
    return {
        "n_sampled": len(sample),
        "n_success": ok,
        "elapsed_seconds": round(elapsed, 1),
        **estimate_runtime(len(jobs), elapsed / max(len(sample), 1)),
    }


def write_failures(failures: list[dict]) -> Path:
    """docking/failures.csv — ghi MỌI thất bại kèm lý do (doc S4 việc 4)."""
    import pandas as pd
    DOCK_DIR.mkdir(parents=True, exist_ok=True)
    path = DOCK_DIR / "failures.csv"
    pd.DataFrame(failures or [], columns=["mid", "receptor", "dfg_state", "reason", "stderr_tail"]
                 ).to_csv(path, index=False)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description="S4 — docking sản xuất")
    ap.add_argument("--pilot", action="store_true", help="Chỉ chạy thử ước lượng thời gian")
    ap.add_argument("--plan", action="store_true", help="Chỉ liệt kê công việc và chi phí")
    ap.add_argument("--limit", type=int, help="Giới hạn số ligand (gỡ lỗi)")
    ap.add_argument("--force", action="store_true", help="Bỏ qua kiểm tra CỔNG 1 (KHÔNG nên)")
    args = ap.parse_args()

    cfg = C.load_config()
    passed, msg = check_gate1_passed()
    print(msg)
    if not passed and not args.force:
        print("\nDỪNG: CỔNG 1 chưa đạt. S4 là giai đoạn tốn kém nhất và chỉ chạy "
              "sau khi CỔNG 1 đạt. Dùng --force để ghi đè (và ghi lý do vào báo cáo).",
              file=sys.stderr)
        return 1

    ligand_sdf = C.REPO_ROOT / "ligands" / "prepared.sdf"
    box_path = C.REPO_ROOT / "receptors" / "box.json"
    for p in (ligand_sdf, box_path):
        if not p.exists():
            print(f"THIẾU đầu vào: {p}", file=sys.stderr)
            return 1
    box = json.loads(box_path.read_text())

    receptors = _selected_receptors()
    jobs = plan_jobs(ligand_sdf, receptors or [Path("<chưa có receptor>")], args.limit)
    n_rec = max(len(receptors), 1)
    print(f"ligand: {len(jobs) // n_rec} | receptor: {len(receptors)} | "
          f"tổng lần dock: {len(jobs)}")

    if args.plan:
        est = estimate_runtime(len(jobs), 20.0)  # 20 s/lần là ước lượng thô
        print(json.dumps(est, indent=2, ensure_ascii=False))
        return 0

    try:
        engine, binary = DE.resolve_engine(cfg)
    except DE.EngineUnavailable as err:
        print(f"DỪNG: {err}", file=sys.stderr)
        return 1

    if not receptors:
        print("THIẾU receptor .pdbqt — chạy S1 --prepare.", file=sys.stderr)
        return 1

    if args.pilot:
        stats = run_pilot(jobs, box, cfg, engine, binary)
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        (DOCK_DIR / "pilot_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
        return 0

    raise NotImplementedError(
        "Vòng lặp sản xuất chưa nối — cần CỔNG 1 đạt và receptor .pdbqt.\n"
        "Khi chạy, module phải ghi:\n"
        "  docking/poses/<mid>/<receptor>.sdf   (giữ top_k_poses mỗi cặp)\n"
        "  docking/scores.parquet                (mỗi dòng = một pose: mid, receptor,\n"
        "                                         dfg_state, rank, các cột điểm số)\n"
        "  docking/failures.csv                  (MỌI thất bại kèm lý do)\n"
        "và KHÔNG được loại chất hỏng khỏi tập: điền thiếu + cờ dock_failed."
    )


def _selected_receptors() -> list[Path]:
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
