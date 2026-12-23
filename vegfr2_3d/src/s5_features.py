"""
S5 — Trích xuất đặc trưng. Ba nhóm, vai trò khác hẳn nhau.

Thứ tự ưu tiên của doc NGƯỢC với trực giác thông thường:
  IFP trước, scalar GNINA sau, embedding penultimate của CNN KHÔNG dùng.

Nhóm 1 — interaction fingerprint. Đặc trưng có cơ hội thật, và lý do phát biểu
  được chính xác: 471 descriptor 3D vòng trước là tóm tắt BẤT BIẾN XOAY của ligand
  TỰ DO, tức nén phân tử thành vector trong hệ quy chiếu của CHÍNH NÓ. IFP nằm
  trong HỆ QUY CHIẾU CỦA PROTEIN, có mốc ngoài. Hai ligand khác scaffold hoàn toàn
  nhưng chiếm cùng back pocket sẽ có vector gần giống nhau. Morgan fingerprint
  không làm được điều đó VỀ MẶT XÂY DỰNG. Với 2.420 scaffold singleton trên
  scaffold split, đây đúng là chỗ 2D yếu nhất.

Nhóm 2 — scalar GNINA. Số chiều thấp nên KHÔNG THỂ gây pha loãng. Đó là lý do nó
  thành một nhánh riêng (F) ở S7 và là phép dò NHẠY NHẤT.

Nhóm 3 — strain. CHỈ LÀM QC. Không làm đặc trưng, không làm tiêu chí chọn nhánh.
  Ba lý do ở doc S5. Nếu CỔNG 1 cho thấy strain chọn đúng trạng thái tốt hơn
  CNNscore thì SỬA mục này và ghi rõ là đã sửa theo dữ liệu.

Đầu ra: features/ifp_in.parquet, ifp_out.parquet, ifp_delta.parquet,
        gnina_scalars.parquet, qc_strain.csv, provenance.csv
S7 đọc provenance.csv để lắp các nhánh.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import docking_engine as DE  # noqa: E402

FEATURE_DIR = C.REPO_ROOT / "features"


def ifp_column_name(interaction: str, uniprot_resnum: int, resname: str = "") -> str:
    """Tên cột IFP theo numbering UNIPROT, không theo numbering từng file PDB.

    Doc S1 bẫy lớn nhất + S5 nhóm 1: "Cột phải đánh chỉ số theo numbering UniProt
    từ residue_map.csv, không theo numbering của từng file PDB." Nếu hai receptor
    trong cùng ensemble đánh số lệch nhau, cùng một cột mang hai ý nghĩa khác nhau
    và đặc trưng thành rác MÀ KHÔNG BÁO LỖI.
    """
    tag = f"{resname}{uniprot_resnum}" if resname else str(uniprot_resnum)
    return f"ifp_{interaction}_{tag}"


def load_residue_map() -> dict:
    """{(pdb_id, chain): offset} để đổi author numbering sang UniProt."""
    path = C.REPO_ROOT / "receptors" / "offsets.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Thiếu {path}. Chạy S1 --residue-map trước. Không có bảng này thì cột "
            f"IFP không đổi được sang numbering UniProt, và đặc trưng sẽ là rác."
        )
    import pandas as pd
    df = pd.read_csv(path)
    return {
        (r["pdb_id"], r["chain"]): int(r["offset"])
        for _, r in df.iterrows() if r["status"] == "ok"
    }


def aggregate_over_poses(pose_fps, method: str, weights=None):
    """Tầng 1: gộp qua pose TRONG CÙNG một receptor.

    method='max'   -> tương tác xuất hiện ở BẤT KỲ pose hợp lý nào (doc S5).
    method='cnnscore_weighted_mean' -> bản trung bình có trọng số, để SO SÁNH.
    """
    import numpy as np
    arr = np.asarray(pose_fps, dtype=float)
    if arr.size == 0:
        return None
    if method == "max":
        return arr.max(axis=0)
    if method == "cnnscore_weighted_mean":
        w = np.asarray(weights, dtype=float) if weights is not None else np.ones(len(arr))
        w = np.clip(w, 0, None)
        return (arr * w[:, None]).sum(axis=0) / w.sum() if w.sum() > 0 else arr.mean(axis=0)
    raise ValueError(f"method lạ: {method}")


def aggregate_over_receptors(receptor_fps):
    """Tầng 2: gộp qua receptor TRONG CÙNG một trạng thái — lấy trung bình.

    Cho ra giá trị liên tục 0..1, đọc là TỶ LỆ RECEPTOR trong ensemble thấy tương
    tác đó. Đây đồng thời là thước đo ĐỘ BỀN của tương tác (doc S5 nhóm 1).
    """
    import numpy as np
    arr = np.asarray(receptor_fps, dtype=float)
    return arr.mean(axis=0) if arr.size else None


def compute_ifp_delta(ifp_in, ifp_out):
    """IFP_delta = IFP_out − IFP_in. GIỮ CẢ BA khối (in, out, delta)."""
    import numpy as np
    return np.asarray(ifp_out, float) - np.asarray(ifp_in, float)


def build_gnina_scalars(scores_df, cfg: dict, branch_bias: float | None = None):
    """Nhóm 2: scalar mỗi trạng thái + chênh lệch + cờ nhánh thắng + biên thắng.

    TRỪ ĐỘ LỆCH HỆ THỐNG giữa hai nhánh TRƯỚC khi tính chênh lệch, dùng con số đo
    ở CỔNG 1 (doc S5 nhóm 2). Không trừ thì ΔCNNaffinity mang theo một hằng số
    cộng thêm và cờ nhánh thắng gần như luôn chỉ về một phía.
    """
    import numpy as np
    import pandas as pd

    cols = DE.available_score_columns(cfg)
    if not cols:
        raise RuntimeError("Không xác định được engine — không biết có cột điểm số nào.")

    out = {}
    for col in cols:
        for state, tag in (("DFG-in", "in"), ("DFG-out", "out")):
            sub = scores_df[scores_df["dfg_state"] == state]
            # max qua pose VÀ qua receptor, theo doc S5 nhóm 2.
            out[f"{col}_{tag}"] = sub.groupby("mid")[col].max()

        s_in = out[f"{col}_in"]
        s_out = out[f"{col}_out"]
        if branch_bias is not None:
            s_out = s_out - branch_bias          # trừ độ lệch hệ thống
            out[f"{col}_out"] = s_out
        out[f"{col}_delta"] = s_out - s_in
        out[f"{col}_wins_out"] = (s_out > s_in).astype(float)
        out[f"{col}_margin"] = (s_out - s_in).abs()

    df = pd.DataFrame(out)
    df.attrs["branch_bias_applied"] = branch_bias
    df.attrs["n_columns"] = df.shape[1]
    df.attrs["engine_columns"] = cols
    return df


def qc_strain(poses, cfg: dict):
    """Nhóm 3: strain CHỈ làm bộ lọc chất lượng.

    Pose có strain vượt ngưỡng thì BỎ và lấy pose kế tiếp; ghi số pose bị bỏ.
    KHÔNG xuất thành cột đặc trưng và KHÔNG dùng làm tiêu chí chọn nhánh.
    """
    cutoff = cfg["features"]["strain"]["max_strain_kcal"]
    assert cfg["features"]["strain"]["role"] == "qc_only", (
        "config đặt strain.role khác qc_only. Doc S5 nhóm 3 nêu ba lý do không dùng "
        "strain làm đặc trưng hay bộ chọn. Chỉ đổi sau khi CỔNG 1 cho thấy strain "
        "chọn đúng trạng thái tốt hơn CNNscore, VÀ ghi rõ là đã sửa theo dữ liệu."
    )
    raise NotImplementedError(
        f"Cần PoseCheck. Logic: tính strain mỗi pose, bỏ pose > {cutoff} kcal/mol, "
        f"lấy pose kế tiếp, ghi số pose bị bỏ vào features/qc_strain.csv."
    )


def write_provenance(blocks: dict) -> Path:
    """features/provenance.csv — mỗi cột thuộc nhóm nào và được tính thế nào.

    S7 ĐỌC file này để lắp các nhánh. Không có nó, việc nhánh nào gồm cột nào trở
    thành tri thức ngầm nằm trong đầu người chạy.
    """
    import pandas as pd
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for block, info in blocks.items():
        for col in info["columns"]:
            rows.append({
                "column": col,
                "block": block,
                "group": info["group"],
                "how": info["how"],
                "used_in_branches": ";".join(info["branches"]),
            })
    path = FEATURE_DIR / "provenance.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description="S5 — trích xuất đặc trưng")
    ap.add_argument("--check", action="store_true", help="Chỉ kiểm tra điều kiện tiên quyết")
    args = ap.parse_args()

    cfg = C.load_config()
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)

    print("Điều kiện tiên quyết:")
    scores = C.REPO_ROOT / "docking" / "scores.parquet"
    offsets = C.REPO_ROOT / "receptors" / "offsets.csv"
    for p in (scores, offsets):
        print(f"  {'có   ' if p.exists() else 'THIẾU'} {p.relative_to(C.REPO_ROOT)}")

    try:
        import prolif  # noqa: F401
        print(f"  có    prolif (env: {sys.prefix.split('/')[-1]})")
    except ImportError:
        print("  THIẾU prolif — chạy module này bằng env Dynamic_protein:")
        print("        /opt/anaconda3/envs/Dynamic_protein/bin/python src/s5_features.py")

    cols = DE.available_score_columns(cfg)
    print(f"  cột điểm số engine: {cols or 'KHÔNG CÓ ENGINE'}")
    gnina_cols = DE.ENGINE_SCORE_COLUMNS["gnina"]
    if set(cols) != set(gnina_cols):
        print(f"  CẢNH BÁO: thiếu {sorted(set(gnina_cols) - set(cols))} -> nhánh F "
              f"sẽ chỉ có ~{len(cols) * 4} cột thay vì 12 như doc dự kiến")

    bias = cfg["features"].get("branch_bias_correction")
    print(f"  hiệu chỉnh độ lệch nhánh: {bias if bias is not None else 'CHƯA CÓ (chạy S3 trước)'}")

    if args.check:
        return 0
    if not scores.exists():
        print("\nDỪNG: chưa có docking/scores.parquet. Chạy S4 trước.", file=sys.stderr)
        return 1

    raise NotImplementedError(
        "Tính IFP chưa nối. Thứ tự bắt buộc:\n"
        "  1. Đọc docking/poses/<mid>/<receptor>.sdf + receptor .pdbqt\n"
        "  2. prolif.Fingerprint(cfg.features.ifp.interactions).run()\n"
        "  3. ĐỔI numbering residue sang UniProt qua receptors/offsets.csv\n"
        "     -> dùng ifp_column_name(), KHÔNG dùng số residue của file PDB\n"
        "  4. aggregate_over_poses(method='max')      # tầng 1\n"
        "  5. aggregate_over_receptors()              # tầng 2\n"
        "  6. compute_ifp_delta()                     # giữ cả ba khối\n"
        "  7. write_provenance()\n"
        "KHÔNG cắt cột tần suất thấp ở đây: doc S5 yêu cầu cắt BÊN TRONG từng fold "
        "CV ở S7, không cắt một lần trên toàn tập."
    )


if __name__ == "__main__":
    sys.exit(main())
