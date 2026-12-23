# Pipeline 3D protein-context cho pIC50 VEGFR2.
#
# Mỗi stage có env riêng vì phụ thuộc khác nhau — xem ENVIRONMENTS.md.
# Luồng dữ liệu: mỗi stage CHỈ đọc đầu ra của stage trước, và ghi MANIFEST.json
# ghi lại đầu vào kèm digest. Xem README.md.

PY_RDKIT  := /opt/anaconda3/envs/CNN_molecular_model/bin/python
PY_PROLIF := /opt/anaconda3/envs/Dynamic_protein/bin/python

.PHONY: help check test s0 s1 s2 s3 s4 s5 s6 s7 s8 status clean-derived freeze

help:
	@echo "Pipeline 3D VEGFR2 — 9 module, 2 cổng dừng"
	@echo ""
	@echo "  make check     Chạy test + bắt file báo cáo rỗng  (CHẠY TRƯỚC MỌI COMMIT)"
	@echo "  make status    Trạng thái từng stage"
	@echo ""
	@echo "  make s0        Kiểm toán, sàn nhiễu, ngưỡng, rò rỉ"
	@echo "  make freeze    Suy ngưỡng + ghi vào config  (COMMIT trước khi chạy s7)"
	@echo "  make s1        Receptor hai trạng thái"
	@echo "  make s2        Chuẩn bị ligand"
	@echo "  make s3        CỔNG 1 redock        <-- có quyền kết thúc dự án"
	@echo "  make s4        Docking sản xuất     (chỉ sau khi CỔNG 1 đạt)"
	@echo "  make s5        IFP + scalar + QC strain"
	@echo "  make s6        CỔNG 2 dư thừa       <-- có quyền kết thúc dự án"
	@echo "  make s7        Sáu nhánh trên CV    (cần ngưỡng đã đóng băng)"
	@echo "  make s8        Báo cáo + sổ giả thuyết"

# `make check` — doc S8 yêu cầu ba khẳng định này chạy cùng nhau.
check:
	@echo "== test =="
	@$(PY_RDKIT) -m pytest tests/ -q
	@echo "== file báo cáo rỗng =="
	@$(PY_RDKIT) src/s8_report.py --check-empty

test:
	$(PY_RDKIT) -m pytest tests/ -v

s0:
	$(PY_RDKIT) src/s0_audit.py --all

freeze:
	$(PY_RDKIT) src/s0_audit.py --threshold --freeze
	@echo ""
	@echo "Giờ đặt provenance.frozen: true trong config/thresholds.yaml rồi:"
	@echo "    git add config/thresholds.yaml && git commit -m 'chot nguong truoc S7'"

s1:
	$(PY_RDKIT) src/s1_prep_receptors.py --all

s2:
	$(PY_RDKIT) src/s2_prep_ligands.py

s3:
	$(PY_RDKIT) src/s3_redock_gate.py

s4:
	$(PY_RDKIT) src/s4_dock.py

s5:
	$(PY_PROLIF) src/s5_features.py

s6:
	$(PY_RDKIT) src/s6_redundancy_gate.py

s7:
	$(PY_RDKIT) src/s7_evaluate.py

s8:
	$(PY_RDKIT) src/s8_report.py --status --hypotheses

status:
	@$(PY_RDKIT) src/s8_report.py --status

# Xóa đầu ra dẫn xuất, GIỮ data/raw và config.
clean-derived:
	rm -rf features/*.parquet docking/poses docking/*.parquet \
	       ligands/prepared.sdf reports/*.md reports/*.json \
	       receptors/dfg_in/* receptors/dfg_out/*
	@echo "Đã xóa đầu ra dẫn xuất. data/raw/ và config/ giữ nguyên."
