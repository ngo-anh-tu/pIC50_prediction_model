"""
Tải cấu trúc protein từ RCSB PDB theo PDB ID.

API dùng:
  - File cấu trúc : https://files.rcsb.org/download/{ID}.pdb   (hoặc .cif)
  - Metadata      : https://data.rcsb.org/rest/v1/core/entry/{ID}

Chỉ dùng thư viện chuẩn của Python (không cần cài requests).

Cách chạy:
  python Data/protein_extraction.py 4ASD
  python Data/protein_extraction.py 4ASD 3VHE 4AGD --out Data/pdb_files
  python Data/protein_extraction.py --file ids.txt          # mỗi dòng 1 ID
  python Data/protein_extraction.py 4V6X --format cif       # cấu trúc lớn không có file .pdb

Dùng trong code / notebook:
  from protein_extraction import download_structure, get_entry_info
  path = download_structure("4ASD", out_dir="pdb_files")
  info = get_entry_info("4ASD")
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DOWNLOAD_URL = "https://files.rcsb.org/download/{pdb_id}.{ext}"
ENTRY_API_URL = "https://data.rcsb.org/rest/v1/core/entry/{pdb_id}"

# Mặc định ghi vào data/raw/pdb của repo, là nơi S1 đọc cấu trúc thô.
# Script nằm ở src/receptor_tools/ nên phải lùi hai cấp.
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "pdb"
USER_AGENT = "pdb-downloader/1.0 (python-urllib)"

# 4 ký tự kiểu "4ASD", hoặc ID mở rộng kiểu "pdb_00004asd".
# Kiểm tra ID để tránh ghép chuỗi lạ vào URL và tên file.
_PDB_ID_RE = re.compile(r"^(?:[0-9][A-Za-z0-9]{3}|pdb_[0-9]{4}[A-Za-z0-9]{4})$")

# Mã HTTP đáng để thử lại: quá tải hoặc lỗi tạm thời phía server.
_RETRY_STATUS = {429, 500, 502, 503, 504}


class PDBNotFoundError(Exception):
    """RCSB không có ID này, hoặc không có file ở định dạng được yêu cầu."""


def normalize_pdb_id(pdb_id: str) -> str:
    pdb_id = pdb_id.strip()
    if not _PDB_ID_RE.match(pdb_id):
        raise ValueError(f"PDB ID không hợp lệ: {pdb_id!r} (ví dụ hợp lệ: 4ASD)")
    return pdb_id.upper() if len(pdb_id) == 4 else pdb_id.lower()


def _http_get(url: str, timeout: float = 30, retries: int = 3) -> bytes:
    """GET có thử lại với backoff. Lỗi 404 được báo ngay, không thử lại."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as err:
            if err.code == 404:
                raise PDBNotFoundError(url) from err
            if err.code not in _RETRY_STATUS or attempt == retries:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries:
                raise
        time.sleep(2 ** attempt)  # 2s, 4s, ...
    raise RuntimeError("unreachable")


def get_entry_info(pdb_id: str) -> dict:
    """Lấy metadata tóm tắt của một entry: tiêu đề, phương pháp, độ phân giải, ngày công bố."""
    pdb_id = normalize_pdb_id(pdb_id)
    data = json.loads(_http_get(ENTRY_API_URL.format(pdb_id=pdb_id)))
    entry_info = data.get("rcsb_entry_info", {})
    resolution = entry_info.get("resolution_combined") or [None]
    return {
        "pdb_id": pdb_id,
        "title": data.get("struct", {}).get("title"),
        "method": entry_info.get("experimental_method"),
        "resolution_A": resolution[0],
        "release_date": data.get("rcsb_accession_info", {}).get("initial_release_date", "")[:10],
        "protein_entities": entry_info.get("polymer_entity_count_protein"),
    }


def download_structure(
    pdb_id: str,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    file_format: str = "pdb",
    overwrite: bool = False,
) -> Path:
    """
    Tải file cấu trúc của `pdb_id` về `out_dir` và trả về đường dẫn file.

    file_format: "pdb" hoặc "cif". Các cấu trúc rất lớn (ví dụ ribosome) không có
    file .pdb trên RCSB, chỉ có .cif; khi đó hàm báo lỗi và gợi ý dùng "cif".
    """
    pdb_id = normalize_pdb_id(pdb_id)
    if file_format not in ("pdb", "cif"):
        raise ValueError("file_format phải là 'pdb' hoặc 'cif'")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{pdb_id}.{file_format}"

    if out_path.exists() and out_path.stat().st_size > 0 and not overwrite:
        print(f"[skip] {out_path.name} đã có sẵn")
        return out_path

    url = DOWNLOAD_URL.format(pdb_id=pdb_id, ext=file_format)
    try:
        content = _http_get(url)
    except PDBNotFoundError:
        # Phân biệt "ID không tồn tại" với "có ID nhưng không có file định dạng này".
        try:
            get_entry_info(pdb_id)
        except PDBNotFoundError:
            raise PDBNotFoundError(f"{pdb_id}: không tồn tại trên RCSB") from None
        hint = " — thử --format cif" if file_format == "pdb" else ""
        raise PDBNotFoundError(
            f"{pdb_id}: entry có tồn tại nhưng không có file .{file_format}{hint}"
        ) from None

    _check_content(pdb_id, content, file_format)

    # Ghi ra file tạm rồi đổi tên, để lỗi giữa chừng không để lại file hỏng.
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    tmp_path.write_bytes(content)
    tmp_path.replace(out_path)

    print(f"[ok]   {out_path}  ({len(content) / 1024:.0f} KB)")
    return out_path


def _check_content(pdb_id: str, content: bytes, file_format: str) -> None:
    text = content[:200_000].decode("utf-8", errors="replace")
    if file_format == "pdb":
        ok = "ATOM  " in text or "HETATM" in text
    else:
        ok = text.lstrip().startswith("data_")
    if not ok:
        raise ValueError(f"{pdb_id}: nội dung tải về không giống file .{file_format}")


def download_many(
    pdb_ids: list[str],
    out_dir: str | Path = DEFAULT_OUT_DIR,
    file_format: str = "pdb",
    overwrite: bool = False,
    with_info: bool = True,
) -> dict[str, Path]:
    """Tải nhiều ID; ID lỗi được báo ra và bỏ qua, không làm dừng cả lô."""
    downloaded: dict[str, Path] = {}
    failed: dict[str, str] = {}

    for raw_id in _unique_ids(pdb_ids):
        try:
            path = download_structure(raw_id, out_dir, file_format, overwrite)
            downloaded[normalize_pdb_id(raw_id)] = path
            if with_info:
                info = get_entry_info(raw_id)
                res = f"{info['resolution_A']} Å" if info["resolution_A"] else "n/a"
                print(f"       {info['method']}, {res}, {info['release_date']} — {info['title']}")
        except (PDBNotFoundError, ValueError) as err:
            failed[raw_id] = str(err)
            print(f"[fail] {err}", file=sys.stderr)
        except (urllib.error.URLError, TimeoutError) as err:
            failed[raw_id] = f"lỗi mạng: {err}"
            print(f"[fail] {raw_id}: lỗi mạng: {err}", file=sys.stderr)

    print(f"\nXong: {len(downloaded)} thành công, {len(failed)} lỗi.")
    return downloaded


def _unique_ids(pdb_ids: list[str]) -> list[str]:
    """Bỏ ID rỗng và ID trùng (không phân biệt hoa/thường), giữ thứ tự ban đầu."""
    seen: dict[str, str] = {}
    for raw in pdb_ids:
        raw = raw.strip()
        if raw and raw.upper() not in seen:
            seen[raw.upper()] = raw
    return list(seen.values())


def _read_ids_file(path: str) -> list[str]:
    ids = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0]  # cho phép ghi chú sau dấu #
        ids.extend(re.split(r"[,\s]+", line.strip()))
    return [i for i in ids if i]


def main() -> int:
    parser = argparse.ArgumentParser(description="Tải file cấu trúc protein từ RCSB PDB theo ID.")
    parser.add_argument("ids", nargs="*", help="Một hoặc nhiều PDB ID, ví dụ 4ASD 3VHE")
    parser.add_argument("--file", help="File text chứa danh sách ID (cách nhau bởi xuống dòng, dấu phẩy hoặc khoảng trắng)")
    parser.add_argument("--out", default=str(DEFAULT_OUT_DIR), help=f"Thư mục lưu (mặc định: {DEFAULT_OUT_DIR})")
    parser.add_argument("--format", choices=["pdb", "cif"], default="pdb", help="Định dạng file (mặc định: pdb)")
    parser.add_argument("--overwrite", action="store_true", help="Tải lại kể cả khi file đã có")
    parser.add_argument("--no-info", action="store_true", help="Không lấy metadata (tiêu đề, độ phân giải)")
    args = parser.parse_args()

    ids = list(args.ids)
    if args.file:
        ids += _read_ids_file(args.file)
    if not ids:
        parser.error("cần ít nhất một PDB ID (hoặc dùng --file)")

    downloaded = download_many(ids, args.out, args.format, args.overwrite, not args.no_info)
    return 0 if len(downloaded) == len(_unique_ids(ids)) else 1


if __name__ == "__main__":
    sys.exit(main())
