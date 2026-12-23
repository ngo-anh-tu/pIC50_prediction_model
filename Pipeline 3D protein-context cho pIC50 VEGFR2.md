# Pipeline 3D protein-context cho pIC50 VEGFR2

Dec 23, 2026 · @Ngô Anh Tú

## Mục tiêu và trần hiệu năng

Câu hỏi kiểm định: ngữ cảnh protein 3D — pose docking vào VEGFR2 và interaction fingerprint — có bổ sung tín hiệu dự đoán pIC50 vượt ECFP4 cộng descriptor 2D hay không. Đây là lỗ hổng mà phép đo 3D ligand-only trước đó để ngỏ, không phải việc chạy lại cùng một giả thuyết.

Mọi con số RMSE phải đọc trên thang ba mốc dưới đây. Baseline hằng số là cận trên vô nghĩa; sàn nhiễu nhãn là cận dưới không thể vượt.

| Mốc | Val RMSE | CV RMSE (train, n=7.444) | Ghi chú |
| --- | --- | --- | --- |
| Hằng số | 1,1043 | — | Luôn đoán trung bình train |
| CNN ResNet-18 ảnh 3D | 0,8117 | — | Kết quả âm đã xác lập |
| ECFP4 + 2D, HistGBM | 0,7220 | 0,7809 | Baseline phải vượt |
| Sàn nhiễu σ | 0,683 | 0,683 | σ\_pooled từ 2.207 chất có phép đo lặp |

**Headroom khả dụng là đại lượng chi phối toàn bộ thiết kế.** Trên val chỉ còn 0,722 − 0,683 = **0,039 RMSE**. Trên CV còn 0,7809 − 0,683 = **0,098 RMSE**. Pearson của baseline là 0,743 trên trần lý thuyết r\_max ≈ 0,784, tức đã lấy khoảng 95% tương quan khả thi.

Hệ quả thứ nhất: **phép đo chính chạy trên CV trong train, không chạy trên val.** Val có headroom hẹp hơn hai lần rưỡi, chỉ 930 phân tử, và đã bị truy vấn ba lần cho cùng một phép so sánh 3D ở vòng trước. CV cho n = 7.444, nhiều headroom hơn, và chưa bị tiêu hao.

Hệ quả thứ hai: **ngưỡng −0,05 của vòng trước không dùng lại được.** Trên val nó lớn hơn toàn bộ headroom khả dụng, nên một mô hình oracle cũng không đạt. Ngưỡng mới định nghĩa theo tỷ lệ headroom và chốt trước khi chạy:

| Phán quyết | Điều kiện trên CV |
| --- | --- |
| Thành công | Δ ≤ −0,033 (chiếm ≥ 1/3 headroom) và CI 95% không chứa 0 |
| Tín hiệu yếu | Δ < 0 và CI 95% không chứa 0, nhưng Δ > −0,033 |
| Null | CI 95% chứa 0 |
| Gây hại | Δ > 0 và CI 95% không chứa 0 |

Trong đó Δ = RMSE(nhánh có 3D) − RMSE(nhánh 2D), âm nghĩa là 3D có lợi. Ngưỡng này được ghi vào `config/thresholds.yaml` và commit **trước** khi chạy S7.

## Nguyên tắc thiết kế

Pipeline này kế thừa kỷ luật của vòng kiểm toán trước và thêm bốn điều mà vòng trước thiếu.

**Giữ lại từ vòng trước.** Chốt ngưỡng trước khi chạy. Thí nghiệm rẻ trước thí nghiệm đắt. Không chạm test cho bất kỳ phân tích mới nào. Sổ giả thuyết ghi cả phát biểu bị rút lại. Mọi RMSE đọc trên thang ba mốc.

**Bốn điều mới, mỗi điều sửa một giới hạn đã ghi trong báo cáo v1.**

1. **Nhánh đối chứng pha loãng.** Vòng trước không phân biệt được “3D vô ích” với “nhồi 471 cột dense cạnh 2.048 bit thưa làm hỏng việc lấy mẫu đặc trưng của GBM”. Lần này có nhánh IFP đã xáo trộn hàng: cùng số chiều, cùng phân phối biên, không còn tín hiệu. Hiệu số giữa nhánh thật và nhánh xáo là ước lượng tín hiệu đã trừ pha loãng.
2. **Nhánh phần dư.** Giới hạn số 10 của báo cáo v1 ghi rằng kết luận “phần độc lập không mang tín hiệu” là suy luận gián tiếp, chưa có phép đo trực tiếp. Lần này có nhánh đưa riêng phần dư của IFP sau khi đã hồi quy khỏi 2D.
3. **Bootstrap theo cụm scaffold.** Giới hạn số 5 ghi rằng bootstrap ghép cặp ở Mục 10 lấy mẫu theo phân tử nên CI có thể quá hẹp khi nhiều chất chung scaffold. Lần này bootstrap lấy mẫu theo scaffold.
4. **Nhánh scalar số chiều thấp.** Tám scalar của GNINA không thể gây pha loãng. Đây là phép dò nhạy nhất: nếu kênh 3D có bất kỳ tín hiệu nào, nó hiện ở đây trước khi hiện ở IFP đầy đủ.

## Hai cổng dừng sớm

Hai cổng đặt trước giai đoạn tốn kém nhất. Mỗi cổng có ngưỡng chốt trước và quyền kết thúc dự án.

| Cổng | Ở đâu | Đo gì | Dừng khi |
| --- | --- | --- | --- |
| CỔNG 1 | S3, trước docking sản xuất | RMSD redock trên co-crystal VEGFR2 | Dưới 50% số ca đạt RMSD top-1 < 2 Å khi cross-dock |
| CỔNG 2 | S6, trước đánh giá đầy đủ | R² dự báo từng cột IFP từ đặc trưng 2D | Trung vị R² > 0,7 và dưới 10% số cột có R² < 0,4 |

CỔNG 1 hỏi: pose có đúng không. Nếu sai, mọi IFP phía sau là nhiễu có cấu trúc, và chi phí để biết điều đó là một ngày thay vì vài ngày.

CỔNG 2 hỏi: IFP có mang thông tin mà 2D chưa có không. Vòng trước đo đại lượng này cho 471 descriptor 3D và được trung vị R² = 0,68, tức hai phần ba phương sai suy được từ topology. Nếu IFP cũng rơi vào ngưỡng đó, kết quả null sẽ lặp lại và nên dừng.

Mỗi cổng ghi phán quyết vào `reports/gate1.md` và `reports/gate2.md` kèm `git_sha`, kể cả khi phán quyết là dừng. Một cổng không đạt vẫn là kết quả có giá trị công bố.

## Sơ đồ pipeline và cấu trúc repo

*Diagram: Hai cổng dừng sớm trước khi tốn vài ngày CPU (pipeline 3D VEGFR2 · 9 module, 2 cổng dừng)*

+ S0 · Kiểm toán và ngưỡng
+ S1 · Receptor hai trạng thái
+ S2 · Chuẩn bị ligand
+ S3 · CỔNG 1 redock
+ S4 · Docking hai nhánh
+ S5 · IFP và scalar GNINA
+ S6 · CỔNG 2 dư thừa
+ S7 · Sáu nhánh trên CV
+ S8 · Báo cáo
+ Dừng · gate1.md
+ Dừng · gate2.md
+ S0 · Kiểm toán và ngưỡng → S1 · Receptor hai trạng thái
+ S1 · Receptor hai trạng thái → S2 · Chuẩn bị ligand
+ S2 · Chuẩn bị ligand → S3 · CỔNG 1 redock
+ S3 · CỔNG 1 redock → S4 · Docking hai nhánh: đạt
+ S4 · Docking hai nhánh → S5 · IFP và scalar GNINA
+ S5 · IFP và scalar GNINA → S6 · CỔNG 2 dư thừa
+ S6 · CỔNG 2 dư thừa → S7 · Sáu nhánh trên CV: đạt
+ S7 · Sáu nhánh trên CV → S8 · Báo cáo
+ S3 · CỔNG 1 redock → Dừng · gate1.md: không đạt
+ S6 · CỔNG 2 dư thừa → Dừng · gate2.md: không đạt

Cả hai cổng đặt trước giai đoạn tốn kém đứng ngay sau nó: CỔNG 1 chặn trước docking sản xuất, CỔNG 2 chặn trước đánh giá đầy đủ. Một cổng không đạt vẫn ghi báo cáo và vẫn là kết quả có giá trị.

```text
vegfr2_3d/
  config/
    pipeline.yaml        receptor, exhaustiveness, ngưỡng strain, cờ giữ nước
    thresholds.yaml      ngưỡng phán quyết, commit trước khi chạy S7
  src/
    common.py            chuẩn hóa, scaffold, splitter CV, bootstrap cụm, metrics
    s0_audit.py          sigma, headroom, co-crystal, rò rỉ GNINA
    s1_prep_receptors.py ensemble hai trạng thái, residue_map
    s2_prep_ligands.py   tautomer, protonation, conformer, cờ PAINS
    s3_redock_gate.py    CỔNG 1
    s4_dock.py           docking sản xuất, failures.csv
    s5_features.py       IFP, scalar, strain QC, provenance
    s6_redundancy_gate.py CỔNG 2
    s7_evaluate.py       sáu nhánh, CV, bootstrap, phân tầng
  tests/
    test_residue_map.py  hinge và gatekeeper cùng số UniProt mọi receptor
    test_same_subset.py  mọi nhánh S7 cùng tập mid
    test_no_fold_leak.py không scaffold nào nằm ở hai fold
  reports/
    gate1.md gate2.md s7_results.md test_set_log.md
```

`common.py` giữ mọi thứ dùng chung giữa các module, nhất là hàm chuẩn hóa phân tử và bộ chia CV. Hai thứ đó mà lệch giữa các module thì sai sẽ lặng lẽ, không báo lỗi.

## S0 — Kiểm toán, sàn nhiễu, ngưỡng và rò rỉ

Module này không dock gì cả. Nó sinh ra ba thứ mà mọi module sau phụ thuộc: ngưỡng phán quyết, danh sách co-crystal cho CỔNG 1, và báo cáo rò rỉ. Chạy trước tiên, mất vài giờ.

**Đầu vào.** File Excel gốc có phép đo lặp (5.385 phép đo trên 2.207 chất), `split_all.csv`, và danh sách cấu trúc VEGFR2 từ RCSB.

**Bốn việc phải làm.**

1. **Tính lại sàn nhiễu.** Nhóm phép đo theo InChIKey chuẩn hóa, không theo chuỗi SMILES thô như vòng trước. Tính cả σ\_pooled và σ\_pairwise, ghi cả hai. Vòng trước được 0,683 và 0,604; nếu nhóm theo InChIKey cho con số khác, dùng con số mới và ghi nhận chên lệch.
2. **Suy ra ngưỡng.** Chạy baseline 2D qua đúng khung CV của S7 để có RMSE\_2D\_CV. Tính headroom = RMSE\_2D\_CV − σ. Ghi ngưỡng = −1/3 × headroom vào `config/thresholds.yaml`, commit ngay. Ngưỡng là số suy ra từ dữ liệu, không phải số đoán.
3. **Kiểm kê co-crystal.** Truy RCSB theo UniProt P35968 lấy mọi cấu trúc VEGFR2 có ligand. Với mỗi ligand, lấy SMILES từ PDB chemical component dictionary, chuẩn hóa, đổi sang InChIKey, giao với 9.306 chất. Kết quả là `cocrystal_set.csv` với các cột: mid, PDB ID, ligand code, độ phân giải, trạng thái DFG, split gốc.
4. **Kiểm tra rò rỉ GNINA.** VEGFR2 gần như chắc chắn có trong CrossDocked2020, tập huấn luyện của GNINA CNN. Lấy danh sách ligand VEGFR2 trong PDBbind và CrossDocked, giao với 9.306 chất. Mỗi chất nằm trong phần giao là một chất mà `CNNaffinity` **đã nhìn thấy nhãn ái lực** lúc GNINA huấn luyện. Ghi số lượng và phân bố theo fold CV.

**Đầu ra.** `audit.json` (σ, headroom, ngưỡng, các số đếm), `cocrystal_set.csv`, `leakage_report.md`, `config/thresholds.yaml`.

**Bẫy cần tránh.**

- **Ghép InChIKey phải báo cả hai mức.** Khóa đầy đủ phân biệt lập thể; khối đầu tiên chỉ là kết nối. Ghép lỏng theo khối đầu sẽ bắt nhầm đồng phân, ghép chặt sẽ bỏ sót chất chỉ khác muối hoặc trạng thái proton. Báo cả hai con số, dùng con số chặt cho CỔNG 1 và con số lỏng cho báo cáo rò rỉ.
- **Chuẩn hóa phải dùng chung một hàm với S2.** Nếu S0 chuẩn hóa khác S2, danh sách co-crystal sẽ không khớp với ligand thực sự đem dock. Đặt hàm chuẩn hóa ở `src/common.py` và gọi từ cả hai.
- **Sàn nhiễu là ước lượng có giả định.** Nó đo trên 23,5% số chất có phép đo lặp và giả định nhiễu đồng nhất. Bảng 11 của báo cáo v1 cho thấy chất đo nhiều lần lại dễ dự đoán hơn, tức giả định này không chặt. Ghi rõ trong `audit.json` rằng ngưỡng phụ thuộc vào σ.
- **Đừng tính ngưỡng từ RMSE trên val.** Headroom trên val là 0,039; trên CV là 0,098. Hai con số khác nhau vì CV khó hơn. Ngưỡng phải tính trên cùng phép đo sẽ dùng để phán quyết.

## S1 — Chuẩn bị receptor hai trạng thái

Mục tiêu là hai **ensemble** receptor, không phải hai cấu trúc. Một cấu trúc cho mỗi trạng thái là quá ít: trong DFG-in còn tách αC-in và αC-out, và rotamer của gatekeeper cùng DFG-Phe thay đổi đáng kể giữa các phức. Dock cứng vào một cấu hình side chain duy nhất cho 3.521 scaffold sẽ cho pose recovery kém.

**Tiêu chí chọn cấu trúc.** Tối thiểu ba cấu trúc mỗi trạng thái, lọc theo:

- Độ phân giải ≤ 2,5 Å, không thiếu residue trong pocket và activation loop quanh DFG.
- Trạng thái DFG xác định được bằng phép đo hình học, không theo nhãn trong bài báo. Dùng khoảng cách Phe của DFG tới αC-Glu và tới K868, hoặc một bộ phân loại có sẵn như KLIFS. Ghi giá trị đo được vào metadata.
- Đa dạng rotamer: chọn các cấu trúc khác nhau ở gatekeeper và vòng DFG, không chọn ba bản sao gần trùng.
- **Ưu tiên cấu trúc có ligand KHÔNG nằm trong 9.306 chất.** Nếu receptor được lấy từ phức của chính một chất trong tập, pocket đã được “đúc” quanh chất đó và nó sẽ được lợi không công bằng. Nếu không tránh được, đánh dấu các chất đó và báo kết quả có và không có chúng.

Các PDB ID cụ thể phải tra và xác minh từ RCSB, đừng lấy từ trí nhớ. Họ sorafenib và regorafenib cho trạng thái DFG-out, họ anilinoquinazolin và axitinib cho DFG-in, nhưng mã cụ thể phải kiểm tra lại từng cái.

**Việc phải làm.**

1. Tải cấu trúc, giữ một chain, bỏ ligand và ion không liên quan.
2. **Quyết định về nước: bỏ hết ở nhánh chính.** Giữ nước bảo tồn là một biến tự do nữa và không có cách chọn khách quan khi receptor đến từ nhiều phức khác nhau. Ghi quyết định này vào cấu hình.
3. Thêm hydro ở pH 7,4, tối ưu mạng H-bond, giữ backbone cố định.
4. **Superpose toàn bộ receptor về một hệ quy chiếu chung**, căn theo bộ residue pocket ổn định (sheet β của N-lobe và hinge), không căn toàn protein.
5. **Dựng bảng ánh xạ numbering về UniProt P35968.** Đây là bước quan trọng nhất của cả module.
6. Định nghĩa hộp docking một lần trong hệ quy chiếu chung, dùng chung cho mọi receptor, đủ rộng để chứa cả back pocket của DFG-out.

**Đầu ra.** `receptors/{dfg_in,dfg_out}/<pdb>.pdbqt`, `receptors/residue_map.csv` (PDB numbering → UniProt numbering cho từng cấu trúc), `receptors/box.json`, `receptors/metadata.csv`.

**Bẫy lớn nhất: numbering residue.** Mỗi PDB entry đánh số residue khác nhau và có residue thiếu khác nhau. IFP là vector có chỉ số là residue; nếu hai receptor trong cùng một ensemble đánh số lệch nhau, cùng một cột IFP sẽ mang hai ý nghĩa khác nhau và đặc trưng trở thành rác mà **không báo lỗi**. Toàn bộ IFP phải viết trong numbering UniProt, không phải numbering của từng file. Viết một test khẳng định rằng residue hinge và gatekeeper ánh xạ về cùng một số UniProt ở mọi receptor, và cho nó chạy cùng `make check`.

## S2 — Chuẩn bị ligand

**Đầu vào.** 9.306 SMILES từ `split_all.csv`.

**Việc phải làm.**

1. **Chuẩn hóa** bằng đúng hàm dùng ở S0: bóc muối, trung hòa điện tích không cần thiết, chuẩn hóa nhóm chức.
2. **Chuẩn hóa tautomer.** Dùng một bộ quy tắc cố định và ghi phiên bản.
3. **Gán trạng thái proton ở pH 7,4.** Giữ một microstate trội cho mỗi chất ở nhánh chính.
4. **Giữ nguyên lập thể như SMILES gốc ghi.** Tập có 75 cặp enantiomer; không được tự ý bỏ hay sinh thêm tâm bất đối. Chất có tâm bất đối không xác định thì sinh cả hai và đánh dấu, hoặc loại ra; chọn một trong hai và ghi vào cấu hình.
5. **Sinh conformer** bằng ETKDG rồi tối ưu MMFF. Sinh nhiều conformer khởi đầu cho mỗi chất và để bộ docking tự tìm; không đưa một conformer duy nhất như vòng trước.
6. **Lọc PAINS và đánh dấu nhãn đáng ngờ**, tiếp việc số 3 trong lộ trình v1: các ca flavylium và thuốc nhuộm azo, nhãn mặc định 525 và 10.500 nM, nhãn chặn ở pIC50 = 9,00. **Đánh dấu, không xóa**, và báo kết quả S7 cả khi có và khi loại chúng.

**Đầu ra.** `ligands/prepared.sdf` hoặc một file mỗi chất, `ligands/prep_log.csv` ghi mỗi chất đã qua những biến đổi gì và thất bại ở bước nào nếu có, `ligands/flags.csv` (PAINS, nhãn mặc định, loại thể không xác định).

**Bẫy cần tránh.**

- **Tautomer đi thẳng vào IFP.** Các dị vòng bám hinge của kinase inhibitor thường có tautomer mược, và chọn tautomer nào quyết định nguyên tử nào là donor và nguyên tử nào là acceptor. Đó chính là cái mà IFP đang mã hóa. Một quy tắc tautomer khác sẽ cho một ma trận IFP khác; nên bộ quy tắc và phiên bản thư viện phải ghi vào `audit.json`, và không được đổi giữa chừng.
- **Thất bại chuẩn bị không ngẫu nhiên.** Phân tử lớn, nhiều liên kết quay, hoặc hóa học lạ sẽ hỏng nhiều hơn. Nếu lặng lẽ bỏ chúng, tập đánh giá bị lệch theo một hướng có hệ thống. Ghi tất cả vào `prep_log.csv` và xử lý theo chính sách thiếu dữ liệu ở S4.
- **Đừng dùng một conformer.** Đó chính là giới hạn đã làm hẹp kết luận của vòng trước. Ở đây conformer chỉ là điểm khởi đầu cho sampling, nên để bộ docking làm việc của nó.

## S3 — CỔNG 1: kiểm định redock

Module này trả lời câu hỏi mà toàn bộ phần còn lại của pipeline giả định là đúng: **pose có đúng không.** Nó cũng là nơi duy nhất có ground truth, nên là nơi duy nhất chọn được tiêu chí pose một cách có căn cứ.

**Đầu vào.** `cocrystal_set.csv` từ S0, receptor từ S1, ligand từ S2.

**Hai phép đo, không phải một.**

- **Self-dock.** Dock lại ligand vào chính receptor nó được kết tinh cùng. Đây là **cận trên**: nếu self-dock đã hỏng thì lỗi nằm ở thiết lập docking, không phải ở độ khó của bài toán.
- **Cross-dock.** Dock ligand vào ensemble receptor đã chọn ở S1, loại trừ receptor gốc của chính nó. Đây là **điều kiện thực tế** và là con số dùng để phán quyết, vì 9.306 chất sản xuất đều ở tình huống cross-dock.

**Chỉ số.** RMSD có hiệu chỉnh đối xứng, báo cả top-1 và top-3. Phân tầng theo type I và type II, vì hai nhóm này có độ khó khác hẳn nhau và một con số gộp sẽ che mất việc một nhóm hỏng hoàn toàn.

**Phán quyết, chốt trước khi chạy.**

| Điều kiện trên cross-dock top-1 | Hành động |
| --- | --- |
| ≥ 50% số ca có RMSD < 2 Å, cả hai nhóm type | Đi tiếp S4 |
| ≥ 50% toàn bộ nhưng một nhóm type dưới 30% | Đi tiếp, nhưng chỉ dùng nhánh đạt, và ghi rõ phạm vi kết luận bị thu hẹp |
| < 50% | **Dừng.** Viết `reports/gate1.md` và kết thúc hướng này |

**Việc thứ hai, quan trọng không kém: chọn tiêu chí pose bằng dữ liệu.**

Trên chính tập co-crystal này, với mỗi ligand đã biết trạng thái DFG thật, đo xem tiêu chí nào chọn đúng trạng thái: `CNNscore`, `CNNaffinity`, Vina score, hay strain của PoseCheck. Báo tỷ lệ chọn đúng của từng tiêu chí, phân tầng theo type.

Dự đoán của tôi, ghi ra để kiểm định chứ không để tin: `CNNaffinity` sẽ thiên về DFG-out vì pocket sâu hơn và kín hơn cho điểm tiếp xúc cao hơn; strain sẽ thiên về DFG-in vì conformation duỗi dài qua gatekeeper vốn căng hơn conformation gấp gọn. Nếu đúng, cả hai đều là confound chứ không phải bộ chọn, và phải đo độ lệch hệ thống đó để trừ ở S5.

**Đầu ra.** `reports/gate1.md` với bảng RMSD phân tầng, bảng độ chính xác của từng tiêu chí chọn, độ lệch hệ thống giữa hai nhánh, và phán quyết kèm `git_sha`.

**Nếu có dưới 20 co-crystal.** Cổng không đủ lực thống kê. Khi đó dùng phương án thay thế yếu hơn: mở rộng sang co-crystal của các kinase họ gần với ligand tương tự, hoặc đánh giá bằng tính nhất quán: dock mỗi ligand nhiều seed và đo độ phân tán của pose. **Ghi rõ đây là phép thay thế**: tính nhất quán không phải độ chính xác, một pose sai vẫn có thể lặp lại ổn định qua mọi seed.

## S4 — Docking sản xuất

Đây là giai đoạn tốn kém nhất và chỉ chạy sau khi CỔNG 1 đạt.

**Nguyên tắc trung tâm: dock vào cả hai trạng thái cho mọi ligand, không chọn trước.** Protein là hằng số qua 9.306 dòng. Đại lượng biến thiên theo ligand không phải nhánh thắng mà là **chênh lệch giữa hai nhánh**. Nếu chọn nhánh thắng rồi bỏ nhánh thua, bạn xóa đúng cột mang thông tin và biến một đặc trưng thành một bước tiền xử lý mất mát. Việc chọn là việc của mô hình ở S7, không phải của pipeline ở đây.

**Việc phải làm.**

1. Dock mỗi ligand vào **từng receptor** của cả hai ensemble.
2. Giữ **top-k pose** mỗi cặp ligand-receptor, k khoảng 5. Không chỉ giữ pose tốt nhất: S5 cần nhiều pose để tổng hợp có trọng số.
3. Cố định seed và exhaustiveness, ghi vào cấu hình. Chạy thử trên 200 chất để ước lượng thời gian trước khi phóng toàn tập.
4. Ghi **mọi thất bại** kèm lý do vào `docking/failures.csv`.

**Chi phí.** 9.306 chất × khoảng 6 receptor là khoảng 56.000 lần dock. Ước lượng từ chạy thử rồi quyết định exhaustiveness và số receptor. Nếu quá nặng, giảm số receptor xuống 2 mỗi trạng thái trước khi giảm exhaustiveness.

**Đầu ra.** `docking/poses/<mid>/<receptor>.sdf` hoặc một kho gom, `docking/scores.parquet` với mỗi dòng là một pose: mid, receptor, trạng thái DFG, thứ hạng pose, `CNNscore`, `CNNaffinity`, `CNNvariance`, Vina. `docking/failures.csv`.

**Chính sách thiếu dữ liệu — phải chốt trước khi chạy.**

Một số chất sẽ không dock được, và **chúng không thiếu ngẫu nhiên**: phân tử lớn, nhiều liên kết quay, hoặc không vừa hộp sẽ hỏng nhiều hơn. Nếu loại chúng khỏi tập đánh giá, bạn đã thay đổi tập đánh giá giữa nhánh 2D và nhánh 3D, và phép so sánh mất hiệu lực.

Chính sách bắt buộc: **mọi nhánh ở S7 đánh giá trên cùng một tập phân tử.** Với chất không dock được, điền đặc trưng 3D bằng giá trị thiếu và thêm một cột cờ nhị phân `dock_failed`. HistGBM xử lý được giá trị thiếu nguyên bản. Báo thêm kết quả trên tập con dock được, nhưng con số phán quyết lấy trên toàn tập.

Nếu tỷ lệ thất bại vượt 5%, dừng và xem lại S2: thường đó là lỗi chuẩn bị ligand hoặc hộp docking quá nhỏ, không phải tính chất của dữ liệu.

## S5 — Trích xuất đặc trưng

Ba nhóm đặc trưng, với vai trò khác hẳn nhau. Thứ tự ưu tiên của tôi ngược với trực giác thông thường: **IFP trước, scalar GNINA sau, embedding penultimate của CNN không dùng.**

### Nhóm 1: interaction fingerprint

Đây là đặc trưng có cơ hội thật, và lý do có thể phát biểu chính xác: 471 descriptor 3D của vòng trước là **tóm tắt bất biến xoay của ligand tự do**, tức nén phân tử thành vector trong hệ quy chiếu của chính nó. IFP nằm trong **hệ quy chiếu của protein**, có mốc ngoài. Hai ligand khác scaffold hoàn toàn nhưng chiếm cùng back pocket sẽ có vector gần giống nhau. Morgan fingerprint không làm được điều đó về mặt xây dựng. Với 2.420 scaffold singleton trên scaffold split, đây đúng là chỗ 2D yếu nhất.

Tính IFP cho từng pose, rồi gộp hai tầng:

1. **Gộp qua pose trong cùng một receptor**: lấy max qua top-k pose, nghĩa là tương tác xuất hiện ở bất kỳ pose hợp lý nào. Ghi thêm bản trung bình có trọng số theo `CNNscore` để so.
2. **Gộp qua receptor trong cùng một trạng thái**: lấy trung bình, cho ra giá trị liên tục từ 0 đến 1 đọc là tỷ lệ receptor trong ensemble thấy tương tác đó. Đây đồng thời là thước đo độ bền của tương tác.

Kết quả là ba khối: `IFP_in`, `IFP_out`, và `IFP_delta = IFP_out − IFP_in`. **Giữ cả ba.** Cột phải đánh chỉ số theo numbering UniProt từ `residue_map.csv`, không theo numbering của từng file PDB.

Cắt cột gần như hằng số theo ngưỡng tần suất, nhưng **cắt bên trong từng fold CV**, không cắt một lần trên toàn tập.

### Nhóm 2: scalar GNINA

Mỗi trạng thái cho `CNNaffinity` (max qua pose và receptor), `CNNscore`, `CNNvariance`, Vina. Cộng chênh lệch giữa hai trạng thái, cờ nhánh thắng, và biên thắng. Tổng khoảng 10 đến 12 cột.

**Trừ độ lệch hệ thống giữa hai nhánh trước khi tính chênh lệch**, dùng con số đo được ở CỔNG 1. Pocket DFG-out sâu hơn và kín hơn nên hàm chấm điểm dựa trên tiếp xúc có xu hướng cho điểm cao hơn bất kể sự thật. Không trừ thì `IFP_delta` và `ΔCNNaffinity` mang theo một hằng số cộng thêm và cờ nhánh thắng gần như luôn chỉ về một phía.

Nhóm này số chiều thấp nên **không thể gây pha loãng đặc trưng**. Đó là lý do nó thành một nhánh riêng ở S7 và là phép dò nhạy nhất.

### Nhóm 3: strain, chỉ làm QC

**PoseCheck dùng làm bộ lọc chất lượng, không làm đặc trưng và không làm tiêu chí chọn nhánh.** Pose có strain vượt ngưỡng thì bỏ và lấy pose kế tiếp; ghi số pose bị bỏ.

Ba lý do không dùng nó làm đặc trưng hay bộ chọn:

- Strain tương quan mạnh với kích thước và số liên kết quay, hai thứ đã nằm trong 217 descriptor 2D của baseline. Phần lớn phương sai của nó rơi vào đúng nhóm dư thừa mà Mục 10.6 đã đo.
- Dùng strain để chọn giữa hai trạng thái là confound có hệ thống: conformation duỗi dài qua gatekeeper vào back pocket vốn căng hơn conformation gấp gọn ở DFG-in, nên tiêu chí strain thấp sẽ **gán nhầm gần như toàn bộ nhóm type II**.
- PoseCheck được thiết kế để bắt artifact hình học của mô hình sinh. Pose từ GNINA sinh từ conformer hợp lệ và đã được minimize, nên strain bệnh lý hiếm xuất hiện và phổ giá trị mang ít thông tin phân biệt.

Nếu CỔNG 1 cho thấy strain thực sự chọn đúng trạng thái tốt hơn `CNNscore`, hãy sửa mục này và ghi rõ là đã sửa theo dữ liệu.

**Đầu ra.** `features/ifp_in.parquet`, `features/ifp_out.parquet`, `features/ifp_delta.parquet`, `features/gnina_scalars.parquet`, `features/qc_strain.csv`, và `features/provenance.csv` ghi mỗi cột thuộc nhóm nào và được tính thế nào. S7 đọc file provenance để lắp các nhánh.

## S6 — CỔNG 2: sàng dư thừa

Phép thử rẻ nhất trong cả pipeline, và bạn đã có sẵn script. `redundancy.py` của vòng trước dự báo từng cột 3D từ đặc trưng 2D với holdout theo scaffold và được trung vị R² = 0,68. **Chạy đúng logic đó trên các cột IFP.**

Câu hỏi: IFP có mang thông tin mà topology chưa có không. Nếu không, kết quả null sẽ lặp lại và không cần chạy tiếp.

**Việc phải làm.** Tách 20% scaffold trong train làm holdout. Dự báo từng cột IFP từ ma trận 2D bằng Ridge trên toàn bộ cột, rồi HistGBM trên một mẫu cột trải đều theo thứ hạng R² của Ridge để bắt phần phi tuyến. Ridge là cận dưới, GBM là con số dùng để phán quyết. **Không chạm val và test.**

Với IFP, hãy tăng số cột chạy GBM lên so với 15 cột của vòng trước; giới hạn số 1 trong Mục 10.6 đã ghi nhận 15 cột là bất định lấy mẫu. Số cột IFP sau khi cắt thường chỉ vài trăm, nên chạy hết là khả thi.

**Báo hai con số, không phải một.** Trung vị R² nói mức dư thừa trung bình. Tỷ lệ cột có R² < 0,4 nói có bao nhiêu cột thực sự độc lập. Một kênh có trung vị cao nhưng đuôi độc lập dày vẫn có thể hữu ích qua nhánh phần dư ở S7.

**Phán quyết, chốt trước khi chạy.**

| Điều kiện | Hành động |
| --- | --- |
| Trung vị R² < 0,4 | Kênh độc lập rõ. Chạy toàn bộ S7 |
| Trung vị 0,4 đến 0,7 | Pha trộn. Chạy S7, nhấn mạnh nhánh phần dư và nhánh scalar |
| Trung vị > 0,7 và ≥ 10% số cột có R² < 0,4 | Dư thừa cao nhưng còn đuôi. Chỉ chạy nhánh phần dư và nhánh scalar |
| Trung vị > 0,7 và < 10% số cột có R² < 0,4 | **Dừng.** IFP dư thừa với topology y như WHIM và RDF |

**Đầu ra.** `reports/gate2.md` với phân bố R², hai con số trên, danh sách cột độc lập nhất kèm diễn giải sinh học của chúng, và phán quyết kèm `git_sha`.

Danh sách cột độc lập nhất đáng đọc bằng mắt thường. Nếu chúng là tiếp xúc với back pocket sau gatekeeper, đó là dấu hiệu tích cực vì đó là thứ phân biệt type I với type II mà 2D không nắm được. Nếu chúng là các cột tần suất thấp ở rìa pocket, nhiều khả năng đó chỉ là nhiễu pose.

## S7 — Khung đánh giá và sáu nhánh

Đây là module quyết định câu trả lời. Thiết kế sáu nhánh, không phải hai, vì “2D so với 2D cộng 3D” không phân biệt được **3D vô ích** với **3D hữu ích nhưng bị pha loãng**. Vòng trước vướng đúng chỗ đó và đã ghi lại trong giới hạn số 6.

| Nhánh | Đặc trưng | Nhánh này trả lời điều gì |
| --- | --- | --- |
| A | 2D (ECFP4 + descriptor) | Baseline. Mọi Δ đo so với nhánh này |
| B | 2D + IFP\_in + IFP\_out + IFP\_delta | Câu hỏi chính |
| C | Chỉ IFP | IFP tự nó mạnh đến đâu, không dựa vào 2D |
| D | 2D + IFP đã xáo trộn hàng | Đối chứng pha loãng |
| E | 2D + phần dư của IFP sau khi hồi quy khỏi 2D | Phần độc lập có tín hiệu không |
| F | 2D + 12 scalar GNINA | Phép dò nhạy nhất, không pha loãng |

**Cách đọc.** ΔB là con số thô. **ΔB − ΔD là ước lượng tín hiệu đã trừ pha loãng**, và đây mới là đại lượng cần diễn giải. Nếu ΔD ≈ ΔB ≈ +0,02, toàn bộ mức gây hại là pha loãng và kết luận đúng là “3D trung tính, nhồi vào GBM thì hại”, khác hẳn “3D vô ích”. Nếu ΔF < 0 trong khi ΔB > 0, tín hiệu có thật nhưng biểu diễn đầy đủ quá thưa để khai thác.

**Khung CV.** 5-fold GroupKFold nhóm theo scaffold Murcko có chirality, **chỉ trên 7.444 chất train**. Siêu tham số GBM giữ nguyên qua mọi nhánh. Ba seed mô hình, fold cố định. Dự đoán out-of-fold cho cả 7.444 chất. Val và test không chạm.

**Bootstrap.** Ghép cặp, 2.000 lần, **lấy mẫu theo cụm scaffold chứ không theo phân tử**. Giới hạn số 5 của báo cáo v1 ghi rằng bootstrap theo phân tử coi 81 chất urea gần trùng nhau là 81 quan sát độc lập, nên CI quá hẹp. Lấy mẫu theo scaffold sửa điều đó và sẽ cho CI rộng hơn; đó là CI đúng.

**Rò rỉ bên trong fold.** Ba thứ phải fit **bên trong từng fold train**, không fit một lần trên toàn tập: ngưỡng cắt cột IFP tần suất thấp, mô hình Ridge sinh phần dư cho nhánh E, và mọi chuẩn hóa. Nhánh D xáo trộn một lần toàn cục với seed cố định, trước CV, vì mục đích là phá tương ứng chất với IFP ở mọi nơi.

**Phân tầng — phần quan trọng nhất của việc đọc kết quả.**

Giả thuyết IFP đưa ra một **dự đoán kiểm định được**: lợi ích phải **tập trung vào scaffold lạ**, không trải đều. Lý do: IFP transfer qua scaffold còn fingerprint 2D thì không. Nên phải báo Δ theo ba tầng:

- **Theo Tanimoto lớn nhất tới train**, chia ngũ phân vị. Lợi ích phải nằm ở nhóm xa nhất.
- **Theo nhóm cơ chế**: họ diaryl urea so với họ anilinoquinazolin so với phần còn lại. Lợi ích dự kiến nằm ở nhóm thiểu số.
- **Theo số liên kết quay**, để so sánh được với Bảng 21 của vòng trước.

**Nếu lợi ích trải đều qua mọi tầng, hãy nghi ngờ nó.** Một tín hiệu 3D thật có hình dạng; một lợi ích phẳng thường là rò rỉ hoặc may mắn.

**Chỉ số phụ: xếp hạng.** Báo thêm Spearman và enrichment ở top 1% và 5%. Sàn nhiễu ảnh hưởng tới tương quan thứ hạng nhẹ hơn tới RMSE, và nếu mục đích thực tế là chọn hợp chất thì đây mới là chỉ số đúng. 3D có thể thắng ở đây ngay cả khi RMSE không nhúc nhích. **Ghi rõ đây là chỉ số phụ và ngưỡng cho nó, trước khi chạy**, nếu không nó thành phép thử thứ hai làm phình sai số loại một.

**Đầu ra.** `reports/s7_results.md` với bảng Δ và CI cho sáu nhánh, bảng phân tầng, `predictions_oof.csv`, và phán quyết đối chiếu với `config/thresholds.yaml`.

## S8 — Báo cáo và kỷ luật

Giữ đúng khuôn của báo cáo v1, vì khuôn đó làm việc tốt.

- **Sổ giả thuyết** tiếp tục đánh số từ H39, không đánh số lại, để tham chiếu H1–H39 trong báo cáo cũ không đổi. Mỗi mệnh đề kèm phán quyết và mức bằng chứng.
- **Phát biểu bị bác bỏ phải rút lại công khai**, như H25 đã làm.
- **Thang ba mốc** trên mọi con số RMSE: hằng số, 2D, sàn nhiễu.
- **Script nằm trong repo**, không nằm ở thư mục tạm. Phụ lục B của v1 ghi nhận các script phân tích chưa thuộc repo nên chưa tái lập được; đừng lặp lại điều đó.
- **Không để file báo cáo 0 byte.** Bảng 29 của v1 liệt kê sáu file rỗng; một cấu hình chưa chạy thì ghi là chưa chạy, không tạo file trống.
- **Test chỉ chạm một lần**, và chỉ sau khi S7 đã chốt phán quyết trên CV. Ghi vào `reports/test_set_log.md`.

Thêm một test kiểu `make check` cho pipeline này: khẳng định residue hinge và gatekeeper ánh xạ về cùng số UniProt ở mọi receptor; khẳng định mọi nhánh S7 đánh giá trên cùng tập mid; khẳng định không có scaffold nào nằm ở hai fold.

## Nhánh song song: hạ sàn nhiễu

Theo bảng công việc của chính báo cáo v1, mục số 9 là huấn luyện có trọng số theo 1/σ² hoặc chỉ giữ chất có nhiều phép đo, với ghi chú: **cách duy nhất tạo headroom thật dưới sàn 0,68**.

Đó là mục duy nhất trong cả bảng tác động lên **sàn**. Mọi mục khác, kể cả toàn bộ pipeline này, tranh giành trong khoảng 0,098 phía trên sàn.

Lý do nó còn dư địa: 77% số chất chỉ có một phép đo nên mang trọn σ, còn 2.207 chất có từ hai phép đo trở lên thì nhiễu đã giảm theo căn bậc hai số phép đo. Hai phương án:

1. **Trọng số 1/σ² theo từng chất** trong hàm mất mát, với σᵢ = σ/√nᵢ. Giữ toàn bộ dữ liệu, chỉ đổi trọng số.
2. **Tập đánh giá sạch**: giữ nguyên train, nhưng báo thêm chỉ số trên tập con có ≥ 2 phép đo. Sàn trên tập con này thấp hơn nên headroom rộng hơn và mọi so sánh mô hình dễ nhìn thấy hơn.

**Khuyến nghị về thứ tự: chạy nhánh này trước S4.** Chi phí thấp, không cần docking, và nó đổi con số mà toàn bộ ngưỡng của S0 dựa vào. Nếu sàn hạ được xuống khoảng 0,55 thì headroom thành khoảng 0,23 và dự án docking mới có đất để chứng minh điều gì đó. Chạy docking trên headroom 0,098 là đặt một phép đo vài ngày CPU vào một cửa sổ rất hẹp.

Nếu chạy nhánh này, **tính lại ngưỡng ở S0 trước khi chạy S7**, vì ngưỡng định nghĩa theo tỷ lệ headroom.

## Rủi ro và điều có thể vô hiệu hóa kết luận

Ghi sẵn ở đây để đưa vào mục giới hạn của báo cáo cuối, xếp theo mức tác động.

1. **Rò rỉ nhãn qua GNINA.** VEGFR2 gần như chắc có trong CrossDocked2020. Với chất vừa nằm trong 9.306 vừa nằm trong PDBbind, `CNNaffinity` đã thấy nhãn ái lực lúc huấn luyện. Nếu phần giao rơi không đều vào các fold, Δ của nhánh F bị nhiễm. **Giảm thiểu**: báo kết quả có và không có nhóm giao.
2. **Pose sai biến IFP thành nhiễu có cấu trúc.** Nguy hiểm hơn nhiễu trắng vì mô hình sẽ học nó. CỔNG 1 là biện pháp duy nhất, và nó chỉ đo trên nhóm co-crystal, vốn thiên về chất dễ kết tinh và được nghiên cứu kỹ. Tỷ lệ pose đúng trên 9.306 chất thực tế **thấp hơn** con số của CỔNG 1.
3. **Một target, một hệ receptor.** Mọi kết luận chỉ nói về VEGFR2 với bộ cấu trúc đã chọn. Không suy rộng sang kinase khác, và không suy rộng sang bộ cấu trúc khác của chính VEGFR2.
4. **Sàn nhiễu là ước lượng có giả định.** Mọi ngưỡng và mọi phát biểu về headroom phụ thuộc vào σ = 0,683, đo trên 23,5% số chất và giả định nhiễu đồng nhất. Bảng 11 của v1 cho thấy giả định này không chặt.
5. **Tautomer và protonation là lựa chọn, không phải sự thật.** Chúng quyết định trực tiếp cột donor và acceptor của IFP. Một bộ quy tắc khác cho một ma trận khác và có thể cho kết luận khác.
6. **Thiếu dữ liệu không ngẫu nhiên.** Chất dock hỏng lệch về phía lớn và linh động. Chính sách ở S4 xử lý được việc so sánh, nhưng không xử lý được việc kết luận yếu hơn trên nhóm đó.
7. **Headroom hẹp làm mọi hiệu ứng nhỏ trở nên khó diễn giải.** Với 0,098 khả dụng trên CV, một Δ = −0,01 có ý nghĩa thống kê nhưng gần như vô nghĩa thực tiễn. Đó lý do ngưỡng định nghĩa theo tỷ lệ headroom chứ không theo ý nghĩa thống kê.

## Nếu kết quả lại là null

Đó vẫn là đóng góp công bố được, và **mạnh hơn vòng trước**, vì nó đóng đúng lỗ hổng mà Mục 10.10 của báo cáo v1 đang để ngỏ.

“3D một conformer của ligand tự do không giúp” là một phát biểu hẹp. “Kể cả docking vào ensemble VEGFR2 hai trạng thái với interaction fingerprint cũng không giúp, pose đã được kiểm định bằng redock, và cơ chế đã đo” là một phát biểu tổng quát.

Thêm vào đó, nhánh D cho phép tách “3D vô ích” khỏi “3D bị pha loãng” — một phân biệt mà phần lớn bài báo trong lĩnh vực này không làm.
