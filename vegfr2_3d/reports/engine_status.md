# Trạng thái bộ docking

- `gnina`: **chưa cài**
- `smina`: **chưa cài**
- `vina`: /usr/local/bin/vina

Engine sẽ dùng: **vina** (`/usr/local/bin/vina`)
Cột điểm số lấy được: vina_affinity

## Cột bị thiếu

Thiếu: CNNaffinity, CNNscore, CNNvariance

Hệ quả: nhánh F của S7 là phép dò NHẠY NHẤT theo thiết kế vì số chiều
thấp nên không gây pha loãng. Thiếu các cột CNN thì nhánh F chỉ còn
điểm Vina, và kết luận về nhánh F không nói được gì về GNINA.
