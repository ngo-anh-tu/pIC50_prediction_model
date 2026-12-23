# Sổ giả thuyết (tiếp từ H39)

`git_sha`: 8794a7c-dirty
Cập nhật: 2026-12-22T19:26:00+00:00

Đánh số tiếp từ báo cáo v1, KHÔNG đánh số lại, để tham chiếu H1–H39 trong
báo cáo cũ không đổi. Phát biểu bị bác bỏ phải RÚT LẠI CÔNG KHAI.

| Mã | Phát biểu | Kiểm bởi | Phán quyết |
| --- | --- | --- | --- |
| H39 | Pose docking vào VEGFR2 đủ đúng để IFP mang tín hiệu (cross-dock top-1 RMSD < 2 Å ở >= 50% số ca). | S3 / CỔNG 1 | **chưa chạy** |
| H40 | IFP mang thông tin mà đặc trưng 2D chưa có (trung vị R² dự báo từ 2D < 0,7). | S6 / CỔNG 2 | **chưa chạy** |
| H41 | Thêm IFP vào baseline 2D hạ RMSE trên CV ít nhất 1/3 headroom. | S7 nhánh B | **chưa chạy** |
| H42 | Mức gây hại của nhánh B (nếu có) là do PHA LOÃNG đặc trưng, không phải do IFP vô ích (ΔD ≈ ΔB). | S7 nhánh D, đại lượng ΔB − ΔD | **chưa chạy** |
| H43 | Phần IFP độc lập với 2D có mang tín hiệu dự đoán. | S7 nhánh E | **chưa chạy** |
| H44 | Scalar GNINA số chiều thấp cho tín hiệu rõ hơn IFP đầy đủ (ΔF < ΔB), tức tín hiệu có thật nhưng biểu diễn đầy đủ quá thưa. | S7 nhánh F | **chưa chạy** |
| H45 | Lợi ích của IFP TẬP TRUNG ở scaffold xa train, không trải đều. | S7 phân tầng theo Tanimoto | **chưa chạy** |
| H46 | CNNaffinity thiên về DFG-out và strain thiên về DFG-in, tức cả hai là CONFOUND chứ không phải bộ chọn trạng thái. | S3 việc thứ hai | **chưa chạy** |

## Ghi chú

- **H45**: Lợi ích phẳng qua mọi tầng là dấu hiệu rò rỉ hoặc may mắn, không phải tín hiệu 3D thật.
- **H46**: Dự đoán của tác giả doc, ghi ra để KIỂM ĐỊNH chứ không để tin.
