# Môi trường chạy

Các module cần thư viện khác nhau, và không env nào có đủ. Chạy nhầm env thì
module báo lỗi rõ ràng (`common._require_rdkit()`), không chạy sai lặng lẽ.

| Module | Env | Lý do |
| --- | --- | --- |
| S0, S1, S2, S6, S7, S8 | `CNN_molecular_model` | rdkit 2026.09, sklearn, pandas, pyarrow |
| S5 (IFP) | `Dynamic_protein` | prolif 2.2.3 + MDAnalysis + Biopython |
| S1 superpose | `Dynamic_protein` | Biopython (`Bio.PDB.Superimposer`) |
| S3, S4 | bất kỳ env nào ở trên | chỉ gọi binary docking |

```bash
PY_RDKIT=/opt/anaconda3/envs/CNN_molecular_model/bin/python
PY_PROLIF=/opt/anaconda3/envs/Dynamic_protein/bin/python
```

`make` đã gắn sẵn đường dẫn này.

## Công cụ ngoài — TRẠNG THÁI HIỆN TẠI

| Công cụ | Trạng thái | Cần cho | Hệ quả nếu thiếu |
| --- | --- | --- | --- |
| `vina` | **có** (`/usr/local/bin/vina`) | S3, S4 | — |
| `gnina` | **KHÔNG CHẠY ĐƯỢC TRÊN MÁY NÀY** | S3, S4, S5 nhóm 2 | **Nhánh F mất phần lớn cột** |
| `smina` | chưa cài | thay thế vina | — |
| `obabel` | chưa cài | S1 xuất `.pdbqt` | **S1 không hoàn tất được** |
| `pdb2pqr` | chưa cài | S1 thêm hydro pH 7,4 | S1 không hoàn tất được |
| PoseCheck | **có** (env `Dynamic_protein`) | S5 nhóm 3 (QC strain) | — |

### `gnina` không phải chuyện cài đặt — là chuyện kiến trúc

Máy này là **Apple M2 Pro (arm64), GPU Apple, không có CUDA**. README của GNINA ghi
rõ **bắt buộc CUDA >= 12.0** và `nvcc` phải có trong PATH; hướng dẫn cài chỉ có
Ubuntu 22.04 và WSL2; binary dựng sẵn chỉ cho Linux x86_64. GPU Apple không hỗ trợ
CUDA. Bản port aarch64 duy nhất đang tồn tại (`LeLabs-GNINA-arm64`) là cho NVIDIA
DGX Spark — ARM **kèm GPU NVIDIA** — nên không dùng được ở đây.

Docker image chính thức là `linux/amd64`: trên arm64 phải chạy qua giả lập, không
có GPU, và với 55.836 lần dock thì không khả thi.

**Ba lựa chọn, phải chọn trước khi chạy S4:**

1. **Chuyển S4 sang máy Linux có GPU NVIDIA** (server phòng lab hoặc cloud). Chỉ
   cần chuyển S4; S0-S2 và S5-S8 vẫn chạy ở máy này. Giữ nguyên thiết kế của doc.
2. **Dùng `smina`** (build được trên macOS, là fork của Vina, có hàm chấm điểm tùy
   biến nhưng **không có CNN**). Nhánh F mất ý nghĩa ban đầu.
3. **Bỏ nhánh F**, ghi rõ trong mục giới hạn rằng pipeline không kiểm định được
   kênh scalar CNN. Năm nhánh còn lại vẫn trả lời được câu hỏi chính.

Lựa chọn 1 giữ được thiết kế; 2 và 3 thu hẹp phạm vi kết luận và phải ghi vào báo
cáo cuối.

### Thiếu `gnina` ảnh hưởng gì

Doc thiết kế **nhánh F** là *phép dò nhạy nhất* vì 8–12 scalar GNINA số chiều
thấp nên không thể gây pha loãng đặc trưng. Những scalar đó là `CNNscore`,
`CNNaffinity`, `CNNvariance`. Chỉ có `vina` thì nhánh F còn khoảng 5 cột dẫn
xuất từ một điểm số duy nhất, và:

- Kết luận về nhánh F **không nói được gì về GNINA**.
- Việc thứ hai của **S3** (so sánh `CNNscore`/`CNNaffinity` làm tiêu chí chọn
  trạng thái DFG) không chạy được. Dự đoán *"CNNaffinity thiên về DFG-out"*
  (H46) vẫn chưa kiểm định.
- Phân tích **rò rỉ GNINA** ở S0 thành vô nghĩa theo một nghĩa (không dùng GNINA
  thì không rò rỉ qua GNINA) nhưng cũng mất luôn kênh đặc trưng mạnh nhất.

Cài: <https://github.com/gnina/gnina>

### Cài phần còn thiếu

```bash
# Chạy được trên macOS arm64:
conda install -c conda-forge openbabel          # obabel  -> S1 xuất .pdbqt
pip install pdb2pqr                             # hydro theo pH 7,4
pip install meeko                               # thay obabel, xuất pdbqt từ Python

# KHÔNG chạy được trên máy này (cần CUDA):
# gnina  -> xem mục kiến trúc ở trên
```

Chạy `python src/s3_redock_gate.py --dry-run` để xem trạng thái engine bất cứ lúc nào.
