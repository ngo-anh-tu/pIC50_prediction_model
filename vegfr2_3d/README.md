# Pipeline 3D protein-context cho pIC50 VEGFR2

Khung mã cho câu hỏi kiểm định: **ngữ cảnh protein 3D — pose docking vào VEGFR2 và
interaction fingerprint — có bổ sung tín hiệu dự đoán pIC50 vượt ECFP4 cộng
descriptor 2D hay không.**

Đặc tả đầy đủ ở `../Pipeline 3D protein-context cho pIC50 VEGFR2.md`. README này
chỉ nói **luồng dữ liệu**: module nào đọc gì, ghi gì, và chặn ở đâu.

## Headroom — đại lượng chi phối toàn bộ thiết kế

| Mốc | Val RMSE | CV RMSE |
| --- | --- | --- |
| Hằng số | 1,1043 | — |
| CNN ResNet-18 ảnh 3D | 0,8117 | — |
| **ECFP4 + 2D, HistGBM** (phải vượt) | 0,7220 | 0,7809 |
| **Sàn nhiễu σ** (không thể vượt) | 0,683 | 0,683 |

Trên CV còn **0,098 RMSE**. Mọi ngưỡng định nghĩa theo *tỷ lệ headroom*, không
theo ý nghĩa thống kê. `common.three_point_scale()` đảm bảo không báo cáo nào in
một RMSE trần trụi.

## Luồng dữ liệu

Mỗi stage **chỉ đọc đầu ra của stage trước** và ghi `MANIFEST.json` vào thư mục
đầu ra của nó, kèm `git_sha`, digest từng file đầu vào, và bản sao cấu hình. Khi
một con số trông lạ, truy ngược được về đúng file và đúng commit sinh ra nó.

```
data/raw/                     ĐẦU VÀO, không module nào ghi vào đây
  split_all.csv               9.306 chất: smiles, label (pIC50), scaffold, split
  replicates.xlsx             5.385 phép đo / 2.207 chất  (CHƯA CÓ -> S0 không tính lại σ)
  pdb/*.pdb                   42 cấu trúc VEGFR2 tải từ RCSB
        │
        ▼
S0  src/s0_audit.py                     →  data/audit/
        │  σ, headroom, ngưỡng, co-crystal, rò rỉ GNINA, trùng lặp
        │  GHI config/thresholds.yaml  ← COMMIT TRƯỚC KHI CHẠY S7
        ▼
S1  src/s1_prep_receptors.py            →  receptors/
        │  residue_map.csv   ánh xạ author numbering → UniProt  ← BẪY LỚN NHẤT
        │  metadata.csv      trạng thái DFG đo bằng hình học + lý do loại từng cấu trúc
        │  box.json          hộp docking, dùng chung mọi receptor
        │  {dfg_in,dfg_out}/*.pdbqt
        ▼
S2  src/s2_prep_ligands.py              →  ligands/
        │  prepared.sdf, prep_log.csv, flags.csv
        ▼
S3  src/s3_redock_gate.py               →  reports/gate1.md     ╔═══ CỔNG 1 ═══╗
        │  RMSD redock trên co-crystal                          ║ < 50% → DỪNG ║
        │  + chọn tiêu chí pose BẰNG DỮ LIỆU                     ╚══════════════╝
        │  + đo độ lệch hệ thống giữa hai nhánh → S5 trừ đi
        ▼
S4  src/s4_dock.py                      →  docking/
        │  poses/<mid>/<receptor>.sdf, scores.parquet, failures.csv
        │  DOCK CẢ HAI TRẠNG THÁI cho MỌI ligand, không chọn trước
        ▼
S5  src/s5_features.py                  →  features/
        │  ifp_in / ifp_out / ifp_delta .parquet   ← cột đánh số theo UNIPROT
        │  gnina_scalars.parquet, qc_strain.csv, provenance.csv
        ▼
S6  src/s6_redundancy_gate.py           →  reports/gate2.md     ╔═══ CỔNG 2 ═══╗
        │  R² dự báo từng cột IFP từ 2D                          ║ R²>0,7 → DỪNG║
        ▼                                                        ╚══════════════╝
S7  src/s7_evaluate.py                  →  reports/s7_results.md
        │  sáu nhánh A–F trên CV, bootstrap theo CỤM SCAFFOLD
        │  predictions_oof.csv
        ▼
S8  src/s8_report.py                    →  reports/hypotheses.md, test_set_log.md
```

### Vì sao tách thư mục như vậy

| Thư mục | Ai ghi | Ai đọc | Vai trò |
| --- | --- | --- | --- |
| `data/raw/` | *không ai* | S0, S1, S2 | Đầu vào bất biến |
| `data/audit/` | S0 | S3, S6, S7 | Ngưỡng và kiểm kê |
| `receptors/` | S1 | S3, S4, S5 | Protein — hằng số qua 9.306 dòng |
| `ligands/` | S2 | S3, S4 | Phân tử đã chuẩn bị |
| `docking/` | S4 | S5 | Pose thô, nặng, dùng một lần |
| `features/` | S5 | S6, S7 | Ma trận đặc trưng + provenance |
| `reports/` | S3, S6, S7, S8 | người đọc | Phán quyết, kèm `git_sha` |
| `config/` | S0 (chỉ ngưỡng) | tất cả | Hợp đồng chung |
| `src/` | người | — | Mã; `common.py` giữ phần dùng chung |
| `tests/` | người | `make check` | Ba khẳng định chống lỗi âm thầm |

Tách `docking/` khỏi `features/` vì pose thô rất nặng và chỉ dùng một lần, còn
ma trận đặc trưng thì đọc đi đọc lại ở S6 và S7. `clean-derived` xóa được
`features/` mà giữ `docking/`, nên sửa cách gộp IFP không phải dock lại.

## Ba chỗ có thể sai mà KHÔNG BÁO LỖI

Doc gọi tên loại lỗi này. Pipeline chống lại bằng mã, không bằng kỷ luật:

1. **Numbering residue lệch giữa các receptor.** Cùng một cột IFP mang hai ý
   nghĩa. → `S1` dò offset bằng hai phương pháp độc lập (motif + sequence
   identity) và bắt chúng phải trùng; `tests/test_residue_map.py` khẳng định mọi
   landmark ánh xạ về một số UniProt duy nhất.
2. **Nhánh 2D và nhánh 3D đánh giá trên tập phân tử khác nhau.** Chất dock hỏng
   không thiếu ngẫu nhiên. → `S4` điền NaN + cờ `dock_failed` thay vì loại bỏ;
   `tests/test_same_subset.py` khẳng định mọi nhánh phủ cùng tập mid.
3. **Scaffold vắt qua fold.** RMSE của CV lạc quan giả tạo, mà ngưỡng lại suy từ
   chính RMSE đó. → `common.make_cv_folds()` là bộ chia DUY NHẤT;
   `tests/test_no_fold_leak.py` khẳng định không scaffold nào ở hai fold.

`common.py` giữ hàm chuẩn hóa phân tử và bộ chia CV. Hai thứ đó mà lệch giữa các
module thì sai sẽ lặng lẽ — nên **mọi module gọi chung một hàm**, không tự dựng lại.

## Bắt đầu

```bash
make help       # danh sách lệnh
make status     # stage nào đã xong
make check      # test + bắt file báo cáo rỗng — CHẠY TRƯỚC MỌI COMMIT
make s0         # kiểm toán
```

Xem `ENVIRONMENTS.md` cho env của từng module và trạng thái công cụ ngoài
(**`gnina` và `obabel` chưa cài** — ảnh hưởng tới nhánh F và tới S1).
