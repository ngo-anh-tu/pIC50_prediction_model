"""
Lớp trừu tượng bộ docking, dùng chung bởi S3 (redock) và S4 (sản xuất).

Vì sao tách riêng: doc giả định GNINA, nhưng GNINA cung cấp `CNNscore`,
`CNNaffinity`, `CNNvariance` còn Vina chỉ cho một điểm số. Nếu S3 và S4 tự gọi
binary thì khi đổi engine, hai module lệch nhau mà không báo lỗi — cùng loại lỗi
âm thầm mà doc cảnh báo cho numbering residue.

TRẠNG THÁI MÁY HIỆN TẠI: chỉ có `vina`. KHÔNG có `gnina`/`smina`.
Hệ quả, phải ghi vào báo cáo:
  - Nhánh F của S7 ("2D + 12 scalar GNINA", phép dò NHẠY NHẤT) mất phần lớn cột.
    Với Vina chỉ còn ~4 cột: vina_in, vina_out, delta, cờ nhánh thắng.
  - CỔNG 1 không so sánh được `CNNscore`/`CNNaffinity` làm tiêu chí chọn trạng thái,
    chỉ còn Vina score và strain.
  - Phân tích rò rỉ GNINA ở S0 thành vô nghĩa (không dùng GNINA thì không rò rỉ
    qua GNINA) — nhưng cũng mất luôn kênh đặc trưng mạnh nhất.

Cài GNINA: https://github.com/gnina/gnina  (hoặc `conda install -c conda-forge smina`
cho smina, vốn có hàm chấm điểm tùy biến nhưng KHÔNG có CNN).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

# Cột điểm số mỗi engine cung cấp. S5 đọc bảng này để biết nhánh F có bao nhiêu cột.
ENGINE_SCORE_COLUMNS = {
    "gnina": ["CNNscore", "CNNaffinity", "CNNvariance", "vina_affinity"],
    "smina": ["vina_affinity"],
    "vina": ["vina_affinity"],
}


@dataclass
class Pose:
    mid: int
    receptor: str
    dfg_state: str
    rank: int
    scores: dict
    sdf_path: str | None = None


class EngineUnavailable(RuntimeError):
    pass


def resolve_engine(cfg: dict) -> tuple[str, str]:
    """Trả về (tên engine, đường dẫn binary). Ưu tiên cfg.docking.engine.

    Không im lặng rơi về fallback: in cảnh báo nêu rõ hệ quả lên nhánh F,
    để việc mất cột không bị phát hiện muộn ở S7.
    """
    primary = cfg["docking"]["engine"]
    fallback = cfg["docking"].get("engine_fallback")

    path = shutil.which(primary)
    if path:
        return primary, path

    if fallback and (path := shutil.which(fallback)):
        print(
            f"CẢNH BÁO: không tìm thấy `{primary}`, dùng `{fallback}`.\n"
            f"  Cột mất: {sorted(set(ENGINE_SCORE_COLUMNS.get(primary, [])) - set(ENGINE_SCORE_COLUMNS.get(fallback, [])))}\n"
            f"  Hệ quả: nhánh F của S7 (phép dò nhạy nhất) còn rất ít cột.\n"
            f"  Ghi việc này vào reports/ trước khi diễn giải kết quả S7.",
            file=sys.stderr,
        )
        return fallback, path

    raise EngineUnavailable(
        f"Không tìm thấy `{primary}` lẫn `{fallback}`.\n"
        f"  GNINA: https://github.com/gnina/gnina\n"
        f"  smina: conda install -c conda-forge smina\n"
        f"  vina : conda install -c conda-forge autodock-vina"
    )


def available_score_columns(cfg: dict) -> list[str]:
    """Cột điểm số thực sự lấy được trên máy này."""
    try:
        name, _ = resolve_engine(cfg)
    except EngineUnavailable:
        return []
    return ENGINE_SCORE_COLUMNS.get(name, [])


def build_command(
    engine: str, binary: str, receptor: Path, ligand: Path, out_sdf: Path,
    box: dict, cfg: dict, seed: int | None = None,
) -> list[str]:
    """Dựng lệnh docking. Seed và exhaustiveness cố định, lấy từ cấu hình."""
    d = cfg["docking"]
    cx, cy, cz = box["center"]
    sx, sy, sz = box["size"]
    cmd = [
        binary,
        "--receptor", str(receptor),
        "--ligand", str(ligand),
        "--center_x", str(cx), "--center_y", str(cy), "--center_z", str(cz),
        "--size_x", str(sx), "--size_y", str(sy), "--size_z", str(sz),
        "--exhaustiveness", str(d["exhaustiveness"]),
        "--num_modes", str(d["num_modes"]),
        "--seed", str(seed if seed is not None else d["seed"]),
        "--out", str(out_sdf),
    ]
    if engine == "gnina":
        # cnn_scoring=rescore: dock bằng Vina rồi chấm lại bằng CNN. Nhanh hơn
        # cnn_scoring=all và đủ cho mục đích lấy CNNscore/CNNaffinity mỗi pose.
        cmd += ["--cnn_scoring", "rescore", "--cpu", "1"]
    return cmd


def run_docking(cmd: list[str], timeout: int = 1800) -> tuple[bool, str]:
    """Chạy một lệnh docking. Trả về (thành công, stdout+stderr)."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode == 0, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return False, f"timeout sau {timeout}s"
    except Exception as err:
        return False, f"{type(err).__name__}: {err}"


def parse_scores(sdf_path: Path, engine: str) -> list[dict]:
    """Đọc điểm số từng pose ra khỏi file SDF mà engine ghi.

    GNINA ghi các tag <CNNscore>, <CNNaffinity>, <CNNvariance>, <minimizedAffinity>.
    Vina/smina ghi <minimizedAffinity> hoặc REMARK trong PDBQT.
    """
    if not sdf_path.exists():
        return []
    tag_map = {
        "CNNscore": "CNNscore",
        "CNNaffinity": "CNNaffinity",
        "CNNvariance": "CNNvariance",
        "minimizedAffinity": "vina_affinity",
        "CNN_VS": "CNN_VS",
    }
    poses, current, pending_tag = [], {}, None
    for line in sdf_path.read_text(errors="replace").splitlines():
        line = line.strip()
        if line.startswith("> <") and line.endswith(">"):
            pending_tag = line[3:-1]
            continue
        if pending_tag:
            key = tag_map.get(pending_tag)
            if key:
                try:
                    current[key] = float(line)
                except ValueError:
                    pass
            pending_tag = None
            continue
        if line == "$$$$":
            poses.append(current)
            current = {}
    if current:
        poses.append(current)
    return poses


def engine_status_report(cfg: dict) -> str:
    """Báo cáo ngắn về engine, ghi vào reports/engine_status.md."""
    lines = ["# Trạng thái bộ docking", ""]
    for name in ("gnina", "smina", "vina"):
        path = shutil.which(name)
        lines.append(f"- `{name}`: {path or '**chưa cài**'}")
    try:
        name, path = resolve_engine(cfg)
        cols = ENGINE_SCORE_COLUMNS[name]
        lines += [
            "", f"Engine sẽ dùng: **{name}** (`{path}`)",
            f"Cột điểm số lấy được: {', '.join(cols)}", "",
        ]
        missing = sorted(set(ENGINE_SCORE_COLUMNS["gnina"]) - set(cols))
        if missing:
            lines += [
                "## Cột bị thiếu", "",
                f"Thiếu: {', '.join(missing)}", "",
                "Hệ quả: nhánh F của S7 là phép dò NHẠY NHẤT theo thiết kế vì số chiều",
                "thấp nên không gây pha loãng. Thiếu các cột CNN thì nhánh F chỉ còn",
                "điểm Vina, và kết luận về nhánh F không nói được gì về GNINA.", "",
            ]
    except EngineUnavailable as err:
        lines += ["", f"**Không có engine nào.** {err}", ""]
    return "\n".join(lines)
