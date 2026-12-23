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
S7a src/s7_model_a.py                   →  reports/predictions_oof_a.csv
        │  HỌ A: sáu cấu hình đặc trưng A–F -> HistGBM
        │  KHÔNG kế thừa đầu hồi quy GNINA, chỉ dùng số của nó làm cột
        │
S7b src/s7_model_b.py                   →  reports/predictions_oof_b.csv
        │  HỌ B: B1 -> B2 -> B3, ĐÚNG THỨ TỰ, mỗi cái phải vượt cái trước
        │  B1 = zero-shot + 2 tham số  ← MỐC PHẢI VƯỢT CỦA CẢ HỌ
        │  B3 chỉ chạy KHI B2 thắng B1
        │        │
        ▼        ▼
S8  src/s8_evaluate.py                  →  reports/s8_results.md
        │  Δ + CI cho cả hai họ trên CÙNG fold, bootstrap theo CỤM SCAFFOLD
        │  phân tầng, chỉ số phụ, predictions_oof.csv
        ▼
S9  src/s9_report.py                    →  reports/hypotheses.md, test_set_log.md
    src/s9_infer.py                     →  models/, dự đoán cho chất mới
```

S7 **không phán quyết gì**. Hai họ chỉ sinh dự đoán out-of-fold trên cùng khung CV;
mọi phép so sánh nằm ở S8. Tách như vậy vì CV tốn hàng chục phút còn phân tích thì
chạy đi chạy lại — một lỗi ở bước phân tích không được phép đòi chạy lại CV.

### Vì sao tách thư mục như vậy

| Thư mục | Ai ghi | Ai đọc | Vai trò |
| --- | --- | --- | --- |
| `data/raw/` | *không ai* | S0, S1, S2 | Đầu vào bất biến |
| `data/audit/` | S0 | S3, S6, S7 | Ngưỡng và kiểm kê |
| `receptors/` | S1 | S3, S4, S5 | Protein — hằng số qua 9.306 dòng |
| `ligands/` | S2 | S3, S4 | Phân tử đã chuẩn bị |
| `docking/` | S4 | S5 | Pose thô, nặng, dùng một lần |
| `features/` | S5 | S6, S7 | Ma trận đặc trưng + provenance |
| `models/` | S9 | S9 | Mô hình đem dùng, fit trên TOÀN BỘ train |
| `reports/` | S3, S6, S7, S8, S9 | người đọc | Phán quyết, kèm `git_sha` |
| `config/` | S0 (chỉ ngưỡng) | tất cả | Hợp đồng chung |
| `src/` | người | — | Mã; `common.py` giữ phần dùng chung |
| `tests/` | người | `make check` | Khẳng định chống lỗi âm thầm |

Tách `docking/` khỏi `features/` vì pose thô rất nặng và chỉ dùng một lần, còn
ma trận đặc trưng thì đọc đi đọc lại ở S6 và S7. `clean-derived` xóa được
`features/` mà giữ `docking/`, nên sửa cách gộp IFP không phải dock lại.

## Từng file trong `src/` ghi ra cái gì

Mỗi module là một CLI chạy độc lập, chỉ đọc đầu ra của stage trước.

| File | Làm gì | Ghi ra |
| --- | --- | --- |
| `s0_audit.py` | σ sàn nhiễu, baseline 2D, suy ngưỡng, kiểm kê co-crystal, rò rỉ GNINA, trùng lặp vắt split | `data/audit/audit.json`, `cocrystal_set.csv`, `reports/leakage_report.md`, ghi đè khối `decision` của `thresholds.yaml` |
| `s1_prep_receptors.py` | Chọn ensemble hai trạng thái DFG, dò offset numbering → UniProt, dựng hộp docking | `receptors/residue_map.csv`, `offsets.csv`, `metadata.csv`, `box.json`, `{dfg_in,dfg_out}/*.pdbqt` |
| `s2_prep_ligands.py` | Chuẩn hóa, tautomer, protonation, conformer, cờ PAINS | `ligands/prepared.sdf`, `prep_log.csv`, `flags.csv`, `prep_stats.json` |
| `s3_redock_gate.py` | **CỔNG 1**: RMSD redock có hiệu chỉnh đối xứng, chọn tiêu chí pose bằng dữ liệu, đo độ lệch hai nhánh | `reports/gate1.md` — **phán quyết** `dat` / `dat_mot_phan` / `khong_dat` |
| `s4_dock.py` | Docking sản xuất cả hai trạng thái, pilot ước lượng thời gian | `docking/poses/<mid>/*.sdf`, `scores.parquet`, `failures.csv`, `pilot_stats.json` |
| `s5_features.py` | IFP theo numbering UniProt, scalar GNINA, QC strain | `features/ifp_{in,out,delta}.parquet`, `gnina_scalars.parquet`, `qc_strain.csv`, `provenance.csv` |
| `s6_redundancy_gate.py` | **CỔNG 2**: R² dự báo từng cột IFP từ 2D trên holdout scaffold | `reports/gate2.md`, `features/gate2_r2.json` — **phán quyết** 4 mức |
| `s7_model_a.py` | Họ A: sáu cấu hình đặc trưng A–F → HistGBM, 3 seed, 5 fold | `reports/predictions_oof_a.csv`, `s7_model_a.json` (RMSE thô + `fold_fingerprint`) |
| `s7_model_b.py` | Họ B: B1 → B2 → B3 kèm cổng thứ tự | `reports/predictions_oof_b.csv`, `s7_model_b.json` (trạng thái + lý do từng cấu hình) |
| `s8_evaluate.py` | Δ + CI bootstrap cụm scaffold, ΔB − ΔD, phân tầng, chỉ số phụ | `reports/s8_results.md`, `s8_results.json`, `predictions_oof.csv` — **phán quyết** |
| `s9_report.py` | Sổ giả thuyết H39–H50, trạng thái stage, bắt file 0 byte, ghi nhận chạm test | `reports/hypotheses.md`, `test_set_log.md` |
| `s9_infer.py` | Dự đoán chất mới, miền áp dụng, kiểm tra đóng gói, chi phí mỗi chất | `models/production_a.joblib`, CSV dự đoán (pIC50 ± bất định, Tanimoto, cờ) |

### File dùng chung — không chạy độc lập

| File | Làm gì | Trả về |
| --- | --- | --- |
| `common.py` | Hợp đồng chung: chuẩn hóa phân tử, `load_train_frame()`, bộ chia CV, bootstrap cụm, metrics, thang ba mốc, manifest | `StandardResult`, `TrainFrame` (+ `fold_fingerprint`), `BootstrapResult`, `MANIFEST.json` |
| `docking_engine.py` | Lớp trừu tượng engine: dò gnina/smina/vina, dựng lệnh, đọc điểm số từ SDF | `(tên engine, binary)`, `Pose`, list dict điểm số, `reports/engine_status.md` |
| `receptor_tools/dfg_state.py` | Phân loại DFG-in/out bằng hình học Dunbrack 2019, đối chiếu KLIFS | dict `{dfg_state, d1, d2, offset, klifs}` mỗi file PDB |
| `receptor_tools/fetch_rcsb.py` | Tải cấu trúc + metadata từ RCSB, có retry và kiểm tra nội dung | file `.pdb` trong `data/raw/pdb/`, dict thông tin entry |

**Hai mắt xích quan trọng nhất.** `common.load_train_frame()` là nguồn fold **duy
nhất** cho cả hai họ ở S7 và cho S8 — lệch chỗ này thì bảng kết quả vẫn in ra đẹp
nhưng hai cột Δ đo hai đại lượng khác nhau. `features/provenance.csv` của S5 là thứ
cố định thứ tự cột IFP, cả lúc huấn luyện lẫn lúc suy luận.

## Hai họ mô hình, khác nhau về bản chất

Không phải hai bộ siêu tham số. Họ A **dùng các số đầu ra của GNINA làm cột đặc
trưng**; họ B **kế thừa chính đầu hồi quy của GNINA**.

| | Đầu vào | Tham số học | Chạy được trên máy này |
| --- | --- | --- | --- |
| A (nhánh A–F) | vector phẳng -> HistGBM | ~10³ nút cây | có |
| B1 | `CNNaffinity` -> hồi quy tuyến tính | **2** | khi có `gnina_scalars.parquet` |
| B2 | embedding áp chót, backbone đóng băng | 10³–10⁵ | đầu hồi quy có; trích xuất cần GPU |
| B3 | voxel grid, unfreeze conv cuối | 10⁶ | **không** — cần GPU NVIDIA |

**B1 là mốc phải vượt của cả họ B.** Nếu B2 và B3 không vượt được hai tham số đó
thì mọi thứ phía sau là công vô ích. Hầu như không ai báo mốc này, và đó là lý do
nhiều báo cáo transfer learning trông đẹp hơn thực chất. Thứ tự B1 → B2 → B3 là
**chốt cứng trong mã** (`s7_model_b.ordering_gate`), không phải lời khuyên: B3 chỉ
chạy khi B2 thật sự thắng B1.

**B3 là đúng thí nghiệm đã thất bại với ResNet-18** — 3D CNN hàng triệu tham số
trên 7.444 mẫu, train 0,342 so với val 0,827. Khác biệt có lợi duy nhất: backbone
GNINA học trên phức protein-ligand nên đặc trưng khởi đầu đúng miền. Rủi ro cỡ mẫu
thì y hệt.

Sáu nhánh của họ A **không phải sáu ứng viên ngang hàng**: chỉ A, B, F là mô hình
đem dùng được; C, D, E là công cụ chẩn đoán trả lời câu hỏi *vì sao*. Bảng S8 tách
hai nhóm đó ra. Sáu ứng viên thật: **A, B, F, B1, B2, B3**.

### Gộp pose cho embedding của B2 khác với IFP

Tầng pose của embedding lấy **`mean`** (`family_b.pose_aggregate`), trong khi IFP ở
S5 lấy `max`. Doc S7 mục B2 ghi rõ khác biệt này. Ba lý do:

1. **Đẳng thức, không phải ưu tiên.** Đầu hồi quy của B2 là PCA cộng ridge, cả hai
   đều affine. Trung bình embedding rồi dự đoán **bằng đúng** dự đoán từng pose rồi
   trung bình — tức chính quy tắc suy luận mà S7b đặt ra cho họ B. `max` không giao
   hoán với bất cứ gì. (Đẳng thức này mất nếu đổi đầu hồi quy sang MLP.)
2. **`max` nhét một confound vào đặc trưng.** Kỳ vọng của max tăng theo *số* pose,
   mà số pose sống sót sau lọc strain khác nhau giữa các chất và tương quan với độ
   linh động phân tử — đúng confound mà Bảng 21 vòng trước đã phải xử lý.
3. **Nhiễu.** `max` do một pose cực trị quyết định, nên một pose xấu lọt qua lọc
   strain là đủ kéo cả vector đi.

`max` chỉ đúng khi mỗi chiều là một chỉ báo nhị phân — đó là IFP, và IFP đã trả lời
câu hỏi "có với tới túi allosteric không" ở nhánh B rồi.

Quy tắc đang dùng được ghi vào `reports/s7_model_b.json` mỗi lần chạy, và
`features/emb_pooled.npz` mang theo quy tắc đã dùng để sinh ra nó: nạp một file gộp
bằng `max` trong khi config khai `mean` là **lỗi cứng**, không phải cảnh báo. File
đó thường sinh ở máy có GPU rồi chép về, nên đây là tình huống thực tế.

## Bốn chỗ có thể sai mà KHÔNG BÁO LỖI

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
4. **Hai họ mô hình chia fold khác nhau.** Nguy hiểm hơn ba lỗi trên vì nó không
   làm hỏng hàng nào: bảng S8 vẫn in ra đẹp, chỉ là hai cột Δ đo hai đại lượng
   khác nhau. → cả hai họ lấy tập train và fold từ `common.load_train_frame()`,
   mỗi họ ghi `fold_fingerprint` vào file meta, `S8` và
   `tests/test_same_subset.py` bắt hai số đó phải trùng.

`common.py` giữ hàm chuẩn hóa phân tử và bộ chia CV. Hai thứ đó mà lệch giữa các
module thì sai sẽ lặng lẽ — nên **mọi module gọi chung một hàm**, không tự dựng lại.

## Bắt đầu

```bash
make help       # danh sách lệnh
make status     # stage nào đã xong
make check      # test + bắt file báo cáo rỗng — CHẠY TRƯỚC MỌI COMMIT
make s0         # kiểm toán
make infer      # điều kiện của đường suy luận + miền áp dụng
```

Xem `ENVIRONMENTS.md` cho env của từng module và trạng thái công cụ ngoài.
Tóm tắt: **`gnina`, `obabel` và `molgrid` chưa dùng được trên máy này** — ảnh
hưởng tới S1, tới nhánh F của họ A, và tới **cả ba cấu hình của họ B**.
