# Sổ giả thuyết (tiếp từ H39)

`git_sha`: b2dd35b-dirty
Cập nhật: 2026-12-23T10:44:10+00:00

Đánh số tiếp từ báo cáo v1, KHÔNG đánh số lại, để tham chiếu H1–H39 trong
báo cáo cũ không đổi. Phát biểu bị bác bỏ phải RÚT LẠI CÔNG KHAI.

| Mã | Phát biểu | Kiểm bởi | Phán quyết |
| --- | --- | --- | --- |
| H39 | Pose docking vào VEGFR2 đủ đúng để IFP mang tín hiệu (cross-dock top-1 RMSD < 2 Å ở >= 50% số ca). | S3 / CỔNG 1 | **chưa chạy** |
| H40 | IFP mang thông tin mà đặc trưng 2D chưa có (trung vị R² dự báo từ 2D < 0,7). | S6 / CỔNG 2 | **chưa chạy** |
| H41 | Thêm IFP vào baseline 2D hạ RMSE trên CV ít nhất 1/3 headroom. | S7 họ A nhánh B -> S8 | **chưa chạy** |
| H42 | Mức gây hại của nhánh B (nếu có) là do PHA LOÃNG đặc trưng, không phải do IFP vô ích (ΔD ≈ ΔB). | S7 họ A nhánh D -> S8, đại lượng ΔB − ΔD | **chưa chạy** |
| H43 | Phần IFP độc lập với 2D có mang tín hiệu dự đoán. | S7 họ A nhánh E -> S8 | **chưa chạy** |
| H44 | Scalar GNINA số chiều thấp cho tín hiệu rõ hơn IFP đầy đủ (ΔF < ΔB), tức tín hiệu có thật nhưng biểu diễn đầy đủ quá thưa. | S7 họ A nhánh F -> S8 | **chưa chạy** |
| H45 | Lợi ích của IFP TẬP TRUNG ở scaffold xa train, không trải đều. | S8 phân tầng theo Tanimoto | **chưa chạy** |
| H46 | CNNaffinity thiên về DFG-out và strain thiên về DFG-in, tức cả hai là CONFOUND chứ không phải bộ chọn trạng thái. | S3 việc thứ hai | **chưa chạy** |
| H47 | GNINA zero-shot kèm hiệu chỉnh tuyến tính hai tham số (B1) vượt baseline 2D. | S7 họ B cấu hình B1 -> S8 | **chưa chạy** |
| H48 | Đầu hồi quy mới trên embedding đóng băng (B2) vượt mốc B1. | S7 họ B cấu hình B2, cổng thứ tự -> S8 | **chưa chạy** |
| H49 | Fine-tune khối conv cuối (B3) KHÔNG lặp lại thất bại của ResNet-18 trên cùng 7.444 mẫu. | S7 họ B cấu hình B3 -> S8 | **chưa chạy** |
| H50 | B1 trông tốt bất thường trên nhóm chất mà GNINA đã thấy nhãn ái lực lúc huấn luyện (giao với PDBbind). | S7 họ B, tách nhóm rò rỉ theo leakage_report.md của S0 | **chưa chạy** |

## Ghi chú

- **H45**: Lợi ích phẳng qua mọi tầng là dấu hiệu rò rỉ hoặc may mắn, không phải tín hiệu 3D thật.
- **H46**: Dự đoán của tác giả doc, ghi ra để KIỂM ĐỊNH chứ không để tin.
- **H47**: Hầu như không ai báo mốc này. Không có nó thì mọi con số transfer learning phía sau không có gì để so.
- **H48**: Doc S7: nếu B2 và B3 không vượt được hai tham số của B1 thì mọi thứ phía sau là công vô ích.
- **H49**: B3 về cấu trúc là ĐÚNG thí nghiệm đã cho train 0,342 so với val 0,827. Khác biệt có lợi duy nhất: backbone đúng miền. Rủi ro cỡ mẫu thì y hệt — vì vậy B3 có điều kiện chạy, không chạy mặc định.
- **H50**: Nếu xác nhận, con số B1 dùng để so với họ A là số KHÔNG CÓ nhóm giao.
