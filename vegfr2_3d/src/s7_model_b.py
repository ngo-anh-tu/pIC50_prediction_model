"""
S7 họ B — kế thừa đầu hồi quy GNINA.

Ba cấu hình, CHẠY ĐÚNG THỨ TỰ NÀY, mỗi cấu hình phải vượt cấu hình trước thì mới
chạy cái sau (doc S7, bảng họ B):

|    | Cấu hình                            | Backbone  | Tham số | Điều kiện chạy      |
| B1 | Zero-shot + hiệu chỉnh tuyến tính   | Đóng băng | 2       | Luôn chạy đầu tiên  |
| B2 | Thay đầu hồi quy, backbone đóng băng| Đóng băng | 10³-10⁵ | B1 đã có mốc        |
| B3 | Unfreeze khối conv cuối + đầu hồi quy| Một phần | 10⁶     | CHỈ KHI B2 THẮNG B1 |

B1 LÀ MỐC PHẢI VƯỢT CỦA CẢ HỌ. Doc: "nếu B2 và B3 không vượt được hai tham số này
thì mọi thứ phía sau là CÔNG VÔ ÍCH. Hầu như không ai báo mốc này, và đó là lý do
nhiều báo cáo transfer learning trông đẹp hơn thực chất." Vì vậy thứ tự ở đây là
một CHỐT CỨNG trong mã, không phải một lời khuyên trong tài liệu.

CẢNH BÁO VỀ B3, doc bắt đọc trước khi chạy: B3 về mặt cấu trúc là ĐÚNG THÍ NGHIỆM
ĐÃ THẤT BẠI VỚI RESNET-18 — một 3D CNN hàng triệu tham số huấn luyện trên 7.444
mẫu, đã cho train 0,342 so với val 0,827 và không sửa được bằng regularization.
Khác biệt có lợi: backbone GNINA huấn luyện trên phức protein-ligand chứ không
phải ảnh ImageNet, nên đặc trưng khởi đầu đúng miền. Nhưng RỦI RO CỠ MẪU THÌ Y HỆT.

TRẠNG THÁI TRÊN MÁY NÀY: `gnina` KHÔNG CHẠY ĐƯỢC (Apple M2 Pro, không CUDA) và
`molgrid` chưa có trong env nào — xem ENVIRONMENTS.md. Hệ quả theo từng cấu hình:
  B1  chạy được NGAY khi features/gnina_scalars.parquet có cột CNNaffinity, tức
      sau khi S4 chạy trên máy Linux có GPU NVIDIA và chép kết quả về.
  B2  cần embedding áp chót -> cần torch + molgrid + trọng số GNINA. Phần ĐẦU HỒI
      QUY (gộp pose, PCA, ridge) đã viết xong và chạy được; chỉ bước trích xuất
      embedding là chặn.
  B3  cần vòng huấn luyện trên GPU. Chặn, kèm công thức đầy đủ.
Không có cái nào tạo file rỗng: cấu hình chưa chạy thì ghi LÀ CHƯA CHẠY (doc S9).

Đầu ra: reports/predictions_oof_b.csv, reports/s7_model_b.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

REPORTS = C.REPO_ROOT / "reports"
FEATURE_DIR = C.REPO_ROOT / "features"
AUDIT_DIR = C.REPO_ROOT / "data" / "audit"
OOF_PATH = REPORTS / "predictions_oof_b.csv"
EMBEDDING_PATH = FEATURE_DIR / "emb_pooled.npz"

CONFIG_SPEC = {
    "B1": "Zero-shot + hiệu chỉnh tuyến tính — 2 tham số, backbone đóng băng",
    "B2": "Thay đầu hồi quy (PCA -> ridge), backbone đóng băng",
    "B3": "Unfreeze khối conv cuối + đầu hồi quy — CHỈ KHI B2 THẮNG B1",
}


# ===========================================================================
# Phụ thuộc ngoài — chặn rõ ràng, không chạy sai lặng lẽ
# ===========================================================================

def _require_torch():
    try:
        import torch  # noqa: F401
    except ImportError as err:
        raise RuntimeError(
            "Cấu hình này cần PyTorch. Env có torch trên máy này:\n"
            "  /opt/anaconda3/envs/CNN_molecular_model/bin/python  (torch 2.14)\n"
            "Xem ENVIRONMENTS.md."
        ) from err


def _require_molgrid():
    """libmolgrid: thư viện voxel hóa phức protein-ligand mà GNINA dùng.

    Doc S7b: "Dùng ĐÚNG kích thước grid và độ phân giải mà GNINA huấn luyện, nếu
    không TRỌNG SỐ PRETRAIN KHÔNG CÒN ĐÚNG NGHĨA." Tự viết hàm voxel hóa thay cho
    libmolgrid là cách chắc chắn nhất để vi phạm điều đó mà không báo lỗi, nên
    module này từ chối chạy thay vì tự dựng grid.
    """
    try:
        import molgrid  # noqa: F401
    except ImportError as err:
        raise RuntimeError(
            "Cấu hình này cần libmolgrid (gói `molgrid`), chưa có trong env nào trên\n"
            "máy này. libmolgrid build kèm CUDA và là cùng một ràng buộc kiến trúc\n"
            "đã chặn `gnina`: Apple M2 Pro không có CUDA.\n"
            "  -> B2 và B3 chạy trên máy Linux có GPU NVIDIA (xem ENVIRONMENTS.md,\n"
            "     lựa chọn 1: chuyển stage sang máy có GPU, giữ nguyên thiết kế).\n"
            "Phần ĐẦU HỒI QUY của B2 không cần molgrid và đã chạy được: nếu đã có\n"
            "features/emb_pooled.npz chép từ máy kia thì `--configs B2` chạy ngay."
        ) from err


def gnina_weights_path(cfg: dict) -> Path:
    """Trọng số GNINA đã pretrain. Không có thì B2/B3 vô nghĩa.

    B2 và B3 chỉ có lý do tồn tại vì backbone ĐÃ HỌC trên phức protein-ligand.
    Khởi tạo ngẫu nhiên rồi gọi nó là "kế thừa đầu hồi quy GNINA" là tự lừa mình.
    """
    rel = cfg.get("family_b", {}).get("gnina_weights", "data/raw/gnina_weights.pt")
    return C.REPO_ROOT / rel


# ===========================================================================
# B1 — zero-shot có hiệu chỉnh. HAI THAM SỐ. Mốc phải vượt của cả họ.
# ===========================================================================

def resolve_cnnaffinity(scalars, mode: str = "max_over_states"):
    """Lấy một cột CNNaffinity duy nhất cho B1, từ features/gnina_scalars.parquet.

    B1 phải có ĐÚNG HAI THAM SỐ (a, b), nên đầu vào phải là MỘT cột, không phải
    một bảng. S5 ghi CNNaffinity_in và CNNaffinity_out (mỗi cột đã là max qua pose
    và qua receptor trong cùng trạng thái).

    mode='max_over_states' lấy max(in, out): "ái lực tốt nhất mà GNINA tìm thấy ở
    bất kỳ trạng thái nào", đúng tinh thần zero-shot — không để B1 được lợi từ một
    lựa chọn trạng thái mà B1 không có quyền biết.

    Lấy riêng in hoặc out cũng được ('in' / 'out'), để so; nhưng CHỌN CÁI TỐT NHẤT
    TRONG BA RỒI BÁO LÀ MỐC thì mốc đó đã nhìn nhãn, và B2/B3 vượt nó thành vô nghĩa.
    """
    import numpy as np

    cols = {c: scalars[c].to_numpy(float) for c in scalars.columns}
    have_in = "CNNaffinity_in" in cols
    have_out = "CNNaffinity_out" in cols
    if not (have_in or have_out):
        raise RuntimeError(
            "features/gnina_scalars.parquet KHÔNG có cột CNNaffinity.\n"
            "CẢ HỌ B dựa trên đầu ra CNN của GNINA, nên không có cột này thì họ B\n"
            "không chạy được — khác với nhánh F của họ A, vốn còn hoạt động (yếu đi)\n"
            "với điểm Vina. Nguyên nhân gần như chắc chắn: S4 chạy bằng `vina` chứ\n"
            "không phải `gnina`. Xem reports/engine_status.md và ENVIRONMENTS.md."
        )
    if mode == "in":
        return cols["CNNaffinity_in"], "CNNaffinity_in"
    if mode == "out":
        return cols["CNNaffinity_out"], "CNNaffinity_out"
    if mode != "max_over_states":
        raise ValueError(f"mode lạ: {mode}")
    if have_in and have_out:
        x = np.fmax(cols["CNNaffinity_in"], cols["CNNaffinity_out"])
        return x, "max(CNNaffinity_in, CNNaffinity_out)"
    only = "CNNaffinity_in" if have_in else "CNNaffinity_out"
    return cols[only], only


def b1_calibrate(x, y, folds, n_splits: int):
    """pIC50 = a · CNNaffinity + b, HAI tham số, fit BÊN TRONG từng fold train.

    Doc S7: "CNNaffinity đã là thang pK; hồi quy tuyến tính trên train fold. Hai
    tham số, KHÔNG HUẤN LUYỆN MẠNG."

    Chất không dock được (x là NaN) được dự đoán bằng TRUNG BÌNH y của fold train
    — đúng những gì một mô hình hai tham số biết khi mất biến đầu vào. Không loại
    chúng: loại là đổi tập đánh giá, và test_same_subset.py sẽ bắt.

    Trả về (oof, [(a, b) mỗi fold], số chất thiếu x).
    """
    import numpy as np

    x = np.asarray(x, float)
    y = np.asarray(y, float)
    folds = np.asarray(folds, int)
    oof = np.full(len(y), np.nan)
    coefs = []

    for f in range(n_splits):
        tr, te = folds != f, folds == f
        ok_tr = tr & np.isfinite(x)
        if ok_tr.sum() < 2:
            raise RuntimeError(
                f"Fold {f}: chỉ {int(ok_tr.sum())} chất có CNNaffinity — không fit "
                f"nổi hai tham số. Kiểm tra docking/failures.csv."
            )
        a, b = np.polyfit(x[ok_tr], y[ok_tr], 1)
        coefs.append((float(a), float(b)))
        fallback = float(y[tr].mean())
        oof[te] = np.where(np.isfinite(x[te]), a * x[te] + b, fallback)

    return oof, coefs, int((~np.isfinite(x)).sum())


def leaked_mids() -> tuple[list[int], str]:
    """Chất mà GNINA ĐÃ THẤY NHÃN ái lực lúc huấn luyện, từ kiểm toán S0.

    Doc S7b: "Rủi ro rò rỉ ĐẶC BIỆT NGHIÊM TRỌNG VỚI B1. Cấu hình B1 CHÍNH LÀ đầu
    ra của GNINA. Với những chất vừa nằm trong 9.306 vừa nằm trong PDBbind, GNINA
    đã thấy nhãn ái lực của chính chúng. B1 sẽ trông TỐT BẤT THƯỜNG trên nhóm đó.
    BÁO KẾT QUẢ B1 CÓ VÀ KHÔNG CÓ NHÓM GIAO."
    """
    path = AUDIT_DIR / "audit.json"
    if not path.exists():
        return [], f"chưa có {path.relative_to(C.REPO_ROOT)} — chạy S0 --leakage"
    leak = json.loads(path.read_text()).get("gnina_leakage")
    if not leak:
        return [], "audit.json chưa có khối `gnina_leakage` — chạy S0 --leakage"
    mids = [int(m) for m in leak.get("leaked_mids", [])]
    status = leak.get("status", "?")
    note = f"{len(mids)} chất, trạng thái `{status}`"
    if status == "lower_bound_only":
        note += " — CẬN DƯỚI (chưa có danh sách PDBbind/CrossDocked), con số thật lớn hơn"
    return mids, note


# ===========================================================================
# B2 — đóng băng backbone, thay đầu hồi quy
# ===========================================================================

POSE_AGGREGATE_CHOICES = ("mean", "max")

# Khối này đi vào reports/s7_model_b.json mỗi lần chạy, vì nó là một chỗ pipeline
# CỐ Ý LÀM KHÁC doc và điều đó phải đọc được từ báo cáo chứ không chỉ từ mã nguồn.
POSE_AGGREGATE_DEVIATION = (
    "Doc S7 nói gộp pose 'đúng quy tắc của S5', tức max. Pipeline này mặc định "
    "`mean` CHO RIÊNG EMBEDDING (IFP vẫn dùng max như S5). Ba lý do: (1) với đầu "
    "hồi quy affine của B2, trung bình embedding rồi dự đoán BẰNG ĐÚNG dự đoán "
    "từng pose rồi trung bình — tức chính quy tắc suy luận của S7b; (2) kỳ vọng "
    "của max tăng theo SỐ POSE, mà số pose sống sót sau lọc strain khác nhau giữa "
    "các chất và tương quan với độ linh động phân tử, nên max nhét một confound "
    "vào đặc trưng; (3) max do một pose cực trị quyết định nên nhạy với pose xấu "
    "lọt qua lọc strain."
)


def resolve_pose_aggregate(cfg: dict) -> str:
    """Đọc family_b.pose_aggregate và kiểm tra giá trị. MỘT nguồn duy nhất.

    Có hàm này để khóa config không thành khóa chết: bước trích xuất embedding,
    phép kiểm tra lúc nạp lại, và khối meta ghi ra báo cáo đều hỏi cùng chỗ này.
    """
    value = cfg.get("family_b", {}).get("pose_aggregate", "mean")
    if value not in POSE_AGGREGATE_CHOICES:
        raise ValueError(
            f"family_b.pose_aggregate = {value!r} không hợp lệ. "
            f"Chọn một trong {POSE_AGGREGATE_CHOICES}."
        )
    return value


def pool_embeddings(per_receptor, pose_aggregate: str = "mean"):
    """Gộp embedding theo hai tầng của S5, với MỘT khác biệt cố ý ở tầng 1.

    Doc S7: "Mỗi ligand có nhiều embedding, một cho mỗi pose × receptor; gộp theo
    đúng quy tắc của S5, ra hai vector emb_in và emb_out, cộng hiệu của chúng."

    per_receptor: {receptor_id: mảng (n_pose, d)} của MỘT ligand ở MỘT trạng thái.
      Tầng 1 — gộp qua pose trong cùng receptor: MẶC ĐỊNH `mean`, xem dưới.
      Tầng 2 — gộp qua receptor trong cùng trạng thái: trung bình, đúng như S5.

    VÌ SAO TẦNG 1 KHÁC S5. `max` CÓ NGHĨA cho IFP: mỗi cột IFP là một chỉ báo nhị
    phân nên max đọc là "tương tác xuất hiện ở bất kỳ pose hợp lý nào". Với
    embedding CNN, mỗi chiều là một kích hoạt liên tục KHÔNG CÓ NGHĨA RIÊNG, nên
    max qua pose lắp các chiều từ những pose KHÁC NHAU thành một vector không ứng
    với pose nào có thật. Ba lý do cụ thể để dùng `mean`, xem
    POSE_AGGREGATE_DEVIATION ở trên; lý do thứ nhất là lý do mạnh nhất vì nó là
    một đẳng thức, không phải một ưu tiên.

    Đổi lại `max` bằng family_b.pose_aggregate nếu muốn đo cả hai — khi đó
    `mean` là nhánh chính và `max` là bản để so, và PHẢI SINH LẠI emb_pooled.npz
    chứ không gộp lại từ file cũ.
    """
    import numpy as np

    per_rec = []
    for arr in per_receptor.values():
        a = np.asarray(arr, float)
        if a.size == 0:
            continue
        a = a.reshape(1, -1) if a.ndim == 1 else a
        per_rec.append(a.max(axis=0) if pose_aggregate == "max" else a.mean(axis=0))
    if not per_rec:
        return None
    return np.mean(per_rec, axis=0)


def extract_penultimate_embeddings(cfg: dict, mids):
    """Lấy embedding áp chót của GNINA cho mọi pose × receptor. CHẶN: cần GPU.

    Doc S7: "Gắn FORWARD HOOK vào tầng NGAY TRƯỚC lớp affinity của GNINA để lấy
    embedding áp chót."

    Công thức đầy đủ, theo đúng thứ tự, để chạy trên máy Linux có GPU NVIDIA:
      1. Nạp trọng số GNINA đã pretrain (gnina_weights_path(cfg)). KHÔNG khởi tạo
         ngẫu nhiên: cả B2 lẫn B3 chỉ có lý do tồn tại vì backbone đã học trên phức
         protein-ligand.
      2. model.eval() và torch.no_grad() — B2 KHÔNG cập nhật backbone.
      3. Xác định lớp affinity đầu ra, lấy lớp ngay trước nó, gắn:
             feats = {}
             layer.register_forward_hook(
                 lambda m, i, o: feats.__setitem__("emb", o.detach().cpu()))
      4. Với mỗi (mid, receptor, pose): dựng voxel grid bằng molgrid.GridMaker với
         ĐÚNG kích thước và độ phân giải GNINA đã huấn luyện (doc S7b: sai thông số
         này thì trọng số pretrain không còn đúng nghĩa). KHÔNG xoay/tịnh tiến ngẫu
         nhiên ở đây — augmentation là chuyện của B3 lúc huấn luyện, còn B2 cần
         embedding xác định, chạy lại cho cùng một số.
      5. Gộp bằng pool_embeddings(..., pose_aggregate=<giá trị dưới đây>) cho từng
         trạng thái -> emb_in, emb_out. KHÔNG hard-code `max` hay `mean` ở đây:
         giá trị đến từ family_b.pose_aggregate, và bước 6 phải ghi nó vào file.
      6. Ghi features/emb_pooled.npz: mids, emb_in, emb_out (hàng căn theo mids),
         CỘNG `pose_aggregate` để lần nạp sau đối chiếu được với config.
         Chất dock hỏng -> hàng NaN, KHÔNG bỏ hàng (chính sách thiếu dữ liệu S4).
      7. Ghi thêm vào features/provenance.csv: khối emb_* thuộc nhóm nào, ai sinh.

    Sau bước 6, `--configs B2` chạy được mà không cần GPU: đầu hồi quy chỉ là PCA
    cộng ridge trên một ma trận dày.
    """
    _require_torch()
    _require_molgrid()
    pose_aggregate = resolve_pose_aggregate(cfg)
    print(f"  gộp pose tầng 1: {pose_aggregate}")
    if pose_aggregate != "mean":
        print(f"  CẢNH BÁO: khác mặc định. {POSE_AGGREGATE_DEVIATION}")
    weights = gnina_weights_path(cfg)
    if not weights.exists():
        raise FileNotFoundError(
            f"Thiếu trọng số GNINA: {weights}\n"
            f"Tải từ https://github.com/gnina/models (nhánh affinity, bản default2018 "
            f"hoặc dense) rồi đặt family_b.gnina_weights trong config/pipeline.yaml."
        )
    raise NotImplementedError(
        "Trích xuất embedding chưa nối — xem công thức 7 bước trong docstring của "
        "hàm này. Phải chạy trên máy có GPU NVIDIA; kết quả chép về dưới dạng "
        f"{EMBEDDING_PATH.relative_to(C.REPO_ROOT)}, gộp pose bằng "
        f"`{pose_aggregate}`."
    )


def load_pooled_embeddings(mids, cfg: dict):
    """Nạp features/emb_pooled.npz và căn theo mids. Trả về (emb_in, emb_out).

    BẮT file phải được sinh bằng ĐÚNG quy tắc gộp pose mà config đang khai báo.
    File này thường được sinh ở MÁY KHÁC (máy có GPU) rồi chép về, nên "config nói
    mean mà file làm bằng max" là tình huống thực tế, và nó sai lặng lẽ: ma trận
    vẫn đúng chiều, đầu hồi quy vẫn chạy, chỉ là đặc trưng mang độ chệch theo số
    pose mà không ai thấy.
    """
    import numpy as np

    if not EMBEDDING_PATH.exists():
        raise FileNotFoundError(
            f"Thiếu {EMBEDDING_PATH.relative_to(C.REPO_ROOT)}.\n"
            f"Sinh bằng `python src/s7_model_b.py --extract-embeddings` trên máy có "
            f"GPU NVIDIA, rồi chép file về đây."
        )
    data = np.load(EMBEDDING_PATH)
    for key in ("mids", "emb_in", "emb_out"):
        if key not in data:
            raise RuntimeError(f"{EMBEDDING_PATH.name} thiếu mảng `{key}`")

    expected = resolve_pose_aggregate(cfg)
    if "pose_aggregate" in data:
        actual = str(np.asarray(data["pose_aggregate"]).reshape(-1)[0])
        if actual != expected:
            raise RuntimeError(
                f"{EMBEDDING_PATH.name} được gộp pose bằng `{actual}` nhưng config "
                f"đang khai báo `{expected}`. Sinh lại file bằng quy tắc đang khai "
                f"báo, hoặc sửa family_b.pose_aggregate cho khớp file. KHÔNG gộp "
                f"lại từ file cũ: tầng 1 đã mất thông tin từng pose rồi."
            )
    else:
        print(f"  CẢNH BÁO: {EMBEDDING_PATH.name} không ghi `pose_aggregate` nên "
              f"KHÔNG kiểm tra được nó có khớp `{expected}` của config hay không.")
    index = {int(m): i for i, m in enumerate(data["mids"])}
    rows = [index.get(int(m)) for m in mids]
    d = data["emb_in"].shape[1]
    missing = sum(r is None for r in rows)

    def gather(name):
        src = data[name]
        out = np.full((len(mids), d), np.nan)
        for j, r in enumerate(rows):
            if r is not None:
                out[j] = src[r]
        return out

    if missing:
        print(f"  {missing}/{len(mids)} chất không có embedding -> hàng NaN "
              f"(chính sách thiếu dữ liệu S4, KHÔNG bỏ hàng)")
    return gather("emb_in"), gather("emb_out")


def fit_b2_head(emb_in, emb_out, y, folds, n_splits: int, cfg: dict, weights=None):
    """Đầu hồi quy mới trên embedding đóng băng: chuẩn hóa -> PCA -> ridge.

    Doc S7: "Đưa vào đầu hồi quy mới: GIẢM CHIỀU BẰNG PCA XUỐNG 32 ĐẾN 64 RỒI
    RIDGE, hoặc một MLP một lớp ẩn có dropout. Backbone không cập nhật, nên đây là
    cách 'mượn đầu hồi quy' AN TOÀN VỀ CỠ MẪU."

    Đầu vào là [emb_in | emb_out | emb_out − emb_in] — doc bảo giữ cả hiệu của
    chúng, cùng lý do như IFP_delta: hiệu là phép đọc trực tiếp "ligand này có với
    tới túi allosteric hay không".

    Chuẩn hóa, PCA và alpha của ridge đều FIT BÊN TRONG FOLD TRAIN (doc S8, rò rỉ
    bên trong fold: "mọi chuẩn hóa" nằm trong danh sách ba thứ phải fit trong fold).
    """
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler

    fb = cfg.get("family_b", {})
    n_components = int(fb.get("pca_components", 48))
    alphas = fb.get("ridge_alphas", [0.1, 1.0, 10.0, 100.0, 1000.0])

    X = np.hstack([emb_in, emb_out, emb_out - emb_in])
    y = np.asarray(y, float)
    folds = np.asarray(folds, int)
    oof = np.full(len(y), np.nan)
    chosen_alphas = []

    # Số chiều PCA phải GIỐNG NHAU ở mọi fold, nên suy từ fold train NHỎ NHẤT.
    # Để mỗi fold tự chọn k thì các fold chạy trên không gian khác nhau và dự đoán
    # out-of-fold ghép lại từ những mô hình không so được với nhau.
    smallest_train = min(int((folds != f).sum()) for f in range(n_splits))
    k = min(n_components, smallest_train - 1, X.shape[1])
    if k < 2:
        raise RuntimeError(f"Chỉ còn {k} chiều PCA — tập train quá nhỏ cho B2.")

    for f in range(n_splits):
        tr, te = folds != f, folds == f
        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()
        pca = PCA(n_components=k, random_state=cfg["evaluation"]["cv"]["fold_seed"])

        Ztr = pca.fit_transform(sc.fit_transform(imp.fit_transform(X[tr])))
        Zte = pca.transform(sc.transform(imp.transform(X[te])))

        ridge = RidgeCV(alphas=alphas)
        ridge.fit(Ztr, y[tr], sample_weight=None if weights is None else weights[tr])
        chosen_alphas.append(float(ridge.alpha_))
        oof[te] = ridge.predict(Zte)

    return oof, {"pca_components": k, "alphas_per_fold": chosen_alphas}


# ===========================================================================
# B3 — fine-tune khối conv cuối
# ===========================================================================

def select_checkpoint(history: list[dict], criterion: str = "macro_rmse",
                      last_k: int = 3) -> dict:
    """Chọn checkpoint. KHÔNG lấy epoch tốt nhất theo val RMSE tổng gộp.

    Doc S7b, nhắc lại Mục 5.6 của báo cáo v1: "tiêu chí chọn checkpoint theo val
    RMSE TỔNG GỘP BỊ NHIỄU CHI PHỐI — biên giữa epoch tốt nhất và epoch nhì chỉ
    0,001 đến 0,003 trong khi đổi thành phần một nhóm scaffold làm xê dịch 0,0315.
    Dùng MACRO-RMSE hoặc TRUNG BÌNH VÀI EPOCH CUỐI thay vì lấy epoch tốt nhất."

    history: [{"epoch": i, "val_rmse": .., "val_macro_rmse": ..}, ...]
    criterion: 'macro_rmse' -> epoch tốt nhất theo macro-RMSE
               'last_k_mean' -> trung bình trọng số của last_k epoch cuối
    """
    if not history:
        raise ValueError("history rỗng")
    if criterion == "last_k_mean":
        picked = history[-last_k:]
        return {"strategy": "last_k_mean", "epochs": [h["epoch"] for h in picked],
                "note": "trung bình trọng số của các epoch này, không lấy một epoch"}
    if criterion == "macro_rmse":
        best = min(history, key=lambda h: h["val_macro_rmse"])
        runner = sorted(history, key=lambda h: h["val_macro_rmse"])[1:2]
        margin = (runner[0]["val_macro_rmse"] - best["val_macro_rmse"]) if runner else None
        return {"strategy": "macro_rmse", "epoch": best["epoch"],
                "val_macro_rmse": best["val_macro_rmse"], "margin_to_runner_up": margin,
                "warning": (
                    "Biên tới epoch nhì < 0,005 — cùng mức nhiễu mà Mục 5.6 cảnh báo. "
                    "Cân nhắc last_k_mean." if margin is not None and margin < 0.005 else None
                )}
    raise ValueError(f"criterion lạ: {criterion}")


def finetune_b3(cfg: dict, tf, weights=None):
    """Fine-tune khối conv cuối + đầu hồi quy. CHẶN: cần GPU NVIDIA.

    Giao thức bắt buộc, doc S7b, theo đúng thứ tự:
      1. ĐẦU VÀO: voxel grid của phức protein-ligand, MỘT GRID CHO MỖI pose ×
         receptor. Một ligand do đó sinh ra NHIỀU MẪU huấn luyện, không phải một.
         Kích thước grid và độ phân giải: ĐÚNG như GNINA đã huấn luyện.
      2. LOSS: BỎ hinge loss gốc của GNINA, dùng HUBER trên y đã chuẩn hóa. Lý do:
         GNINA dùng hinge vì tập của nó chứa cả pose sai, nơi ái lực đúng không xác
         định, nên chỉ phạt khi dự đoán QUÁ CAO. Ở đây pose đã qua CỔNG 1 và QC
         strain, nhãn pIC50 xác định cho MỌI mẫu, nên phạt một phía là sai.
      3. LEARNING RATE PHÂN TẦNG: đầu hồi quy ~1e-4, backbone ~1e-5.
      4. AUGMENTATION, hai nguồn, cả hai miễn phí:
         - nhiều pose mỗi ligand (tự nhiên, CÓ NGHĨA VẬT LÝ, khác hẳn sinh ảnh giả)
         - xoay và tịnh tiến ngẫu nhiên của libmolgrid MỖI LẦN LẤY MẪU
      5. CHIA TẬP: early stopping trên fold validation BÊN TRONG từng fold CV,
         KHÔNG trên tập val chung. Val chung chỉ dùng một lần cuối; test không chạm.
      6. CHECKPOINT: select_checkpoint(), KHÔNG lấy epoch tốt nhất theo val RMSE gộp.
      7. SUY LUẬN: trung bình dự đoán qua MỌI pose và receptor của CÙNG MỘT trạng
         thái, rồi để đầu hồi quy gộp hai trạng thái. KHÔNG chọn một pose rồi bỏ
         phần còn lại (cùng lý do đã nêu ở S4).
      8. ENSEMBLE 3-5 SEED. Báo cáo v1: ba seed CNN tương quan 0,92-0,93 với nhau
         nên lợi ích ensemble NHỎ. Vẫn chạy, nhưng ĐỪNG KỲ VỌNG ENSEMBLE CỨU ĐƯỢC
         MỘT CẤU HÌNH YẾU.
      9. TRỌNG SỐ 1/σ² nếu nhánh hạ sàn nhiễu đã chạy — áp cho CẢ HAI HỌ, nếu không
         hai cột Δ trong bảng S8 đo hai đại lượng khác nhau.

    Trước khi viết vòng huấn luyện này, đọc lại cảnh báo đầu file: đây là đúng thí
    nghiệm đã thất bại với ResNet-18 trên cùng 7.444 mẫu.
    """
    _require_torch()
    _require_molgrid()
    raise NotImplementedError(
        "Vòng huấn luyện B3 chưa nối — xem giao thức 9 bước trong docstring của hàm "
        "này. Chỉ chạy sau khi CỔNG THỨ TỰ xác nhận B2 thắng B1."
    )


# ===========================================================================
# Cổng thứ tự giữa ba cấu hình
# ===========================================================================

def ordering_gate(rmse_by_config: dict, requested: list[str], cfg: dict,
                  oof: dict | None = None, scaffolds=None, y=None) -> tuple[list[str], list[str]]:
    """Lọc danh sách cấu hình theo điều kiện chạy của doc. Trả về (cho_phép, ghi_chú).

    - B1 luôn chạy đầu tiên.
    - B2 cần B1 đã có mốc.
    - B3 CHỈ KHI B2 THẮNG B1.

    "Thắng" ở doc là một câu, không phải một công thức. Mặc định của module này
    chặt hơn chữ nghĩa của doc MỘT BẬC: ngoài việc RMSE thấp hơn, còn đòi CI 95%
    bootstrap theo cụm scaffold của hiệu (B2 − B1) KHÔNG CHỨA 0. Lý do: B3 là thí
    nghiệm đã thất bại một lần với cùng cỡ mẫu, nên một chiến thắng nằm trong nhiễu
    không phải căn cứ để tiêu một vòng fine-tune. Đặt family_b.b3_requires_ci_excluding_zero
    về false trong config để quay lại đúng chữ nghĩa của doc — và nếu đặt thì GHI
    VÀO BÁO CÁO là đã nới điều kiện.
    """
    fb = cfg.get("family_b", {})
    strict = fb.get("b3_requires_ci_excluding_zero", True)
    allowed, notes = [], []

    if "B1" in requested:
        allowed.append("B1")
    if "B2" in requested:
        if "B1" in rmse_by_config:
            allowed.append("B2")
        else:
            notes.append("B2 BỊ CHẶN: B1 chưa có mốc. Chạy B1 trước (doc S7, bảng họ B).")
    if "B3" in requested:
        if "B1" not in rmse_by_config or "B2" not in rmse_by_config:
            notes.append("B3 BỊ CHẶN: cần cả B1 và B2 đã chạy xong.")
        elif rmse_by_config["B2"] >= rmse_by_config["B1"]:
            notes.append(
                f"B3 BỊ CHẶN: B2 KHÔNG thắng B1 "
                f"(RMSE B2 {rmse_by_config['B2']:.4f} >= B1 {rmse_by_config['B1']:.4f}). "
                f"Doc: 'nếu B2 và B3 không vượt được hai tham số này thì mọi thứ phía "
                f"sau là công vô ích'. Dừng ở đây là KẾT QUẢ, không phải thất bại."
            )
        elif strict and oof is not None:
            r = C.cluster_bootstrap_paired(
                y, oof["B2"], oof["B1"], scaffolds,
                n_resamples=cfg["evaluation"]["bootstrap"]["n_resamples"],
                seed=cfg["evaluation"]["cv"]["fold_seed"],
            )
            if r.excludes_zero:
                allowed.append("B3")
                notes.append(f"B3 được phép: B2 thắng B1, Δ = {r.delta:+.4f}, "
                             f"CI [{r.ci_low:+.4f}, {r.ci_high:+.4f}] không chứa 0.")
            else:
                notes.append(
                    f"B3 BỊ CHẶN: B2 thắng B1 về điểm ({r.delta:+.4f}) nhưng CI 95% "
                    f"[{r.ci_low:+.4f}, {r.ci_high:+.4f}] CHỨA 0 — chiến thắng nằm "
                    f"trong nhiễu. Nới bằng family_b.b3_requires_ci_excluding_zero: false, "
                    f"và nếu nới thì ghi vào báo cáo."
                )
        else:
            allowed.append("B3")
            notes.append("B3 được phép theo chữ nghĩa của doc (B2 thắng B1 về điểm); "
                         "điều kiện CI đã bị tắt trong config.")
    return allowed, notes


# ===========================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description="S7 họ B — kế thừa đầu hồi quy GNINA")
    ap.add_argument("--configs", default="B1,B2,B3",
                    help="Cấu hình cần chạy. Thứ tự B1 -> B2 -> B3 là bắt buộc.")
    ap.add_argument("--limit", type=int, help="Chỉ dùng N chất đầu (chạy thử)")
    ap.add_argument("--extract-embeddings", action="store_true",
                    help="Chỉ trích xuất embedding GNINA (cần GPU NVIDIA)")
    ap.add_argument("--check", action="store_true",
                    help="Chỉ kiểm tra điều kiện tiên quyết, không chạy")
    args = ap.parse_args()

    cfg = C.load_config()
    fb = cfg.get("family_b", {})
    try:
        pose_aggregate = resolve_pose_aggregate(cfg)
    except ValueError as err:
        print(err, file=sys.stderr)
        return 1
    requested = [c.strip().upper() for c in args.configs.split(",")]
    for c in requested:
        if c not in CONFIG_SPEC:
            print(f"Cấu hình lạ: {c}. Chọn trong {sorted(CONFIG_SPEC)}", file=sys.stderr)
            return 1

    # --- điều kiện tiên quyết -------------------------------------------------
    scalars_path = FEATURE_DIR / "gnina_scalars.parquet"
    print("Điều kiện tiên quyết:")
    print(f"  {'có   ' if scalars_path.exists() else 'THIẾU'} "
          f"{scalars_path.relative_to(C.REPO_ROOT)}        (B1)")
    print(f"  {'có   ' if EMBEDDING_PATH.exists() else 'THIẾU'} "
          f"{EMBEDDING_PATH.relative_to(C.REPO_ROOT)}            (B2)")
    weights = gnina_weights_path(cfg)
    print(f"  {'có   ' if weights.exists() else 'THIẾU'} "
          f"{weights.relative_to(C.REPO_ROOT) if weights.is_relative_to(C.REPO_ROOT) else weights}"
          f"   (B2 trích xuất, B3)")
    for mod, who in (("torch", "B2 trích xuất, B3"), ("molgrid", "B2 trích xuất, B3")):
        try:
            __import__(mod)
            print(f"  có    {mod:<22} ({who})")
        except ImportError:
            print(f"  THIẾU {mod:<22} ({who})")
    mids_leak, leak_note = leaked_mids()
    print(f"  rò rỉ GNINA: {leak_note}")
    print(f"  gộp pose tầng 1 (B2): {pose_aggregate}"
          + ("" if pose_aggregate == "mean" else "  <-- KHÁC mặc định, xem báo cáo"))

    if args.extract_embeddings:
        tf = C.load_train_frame(cfg, limit=args.limit)
        extract_penultimate_embeddings(cfg, tf.mids)
        return 0
    if args.check:
        return 0

    import numpy as np
    import pandas as pd

    tf = C.load_train_frame(cfg, limit=args.limit)
    y, folds = tf.as_arrays()
    print(f"\ntrain {len(tf)} chất, {tf.n_splits} fold, "
          f"fingerprint {tf.fold_fingerprint}")

    w, weight_note = C.load_inverse_variance_weights(tf.mids)
    print(f"trọng số: {weight_note}")

    oof: dict[str, "np.ndarray"] = {}
    rmse_by_config: dict[str, float] = {}
    status: dict[str, dict] = {c: {"spec": CONFIG_SPEC[c], "state": "chua_chay"}
                               for c in requested}
    notes: list[str] = []

    # --- B1 -------------------------------------------------------------------
    if "B1" in requested:
        print("\nB1 — zero-shot + hiệu chỉnh tuyến tính (2 tham số)")
        if not scalars_path.exists():
            status["B1"]["reason"] = f"thiếu {scalars_path.name}, chạy S5 trước"
            print(f"  CHƯA CHẠY: {status['B1']['reason']}")
        else:
            scalars = pd.read_parquet(scalars_path).reindex(tf.mids)
            try:
                x, x_name = resolve_cnnaffinity(
                    scalars, fb.get("b1_column", "max_over_states")
                )
            except RuntimeError as err:
                status["B1"]["reason"] = str(err).splitlines()[0]
                print(f"  CHƯA CHẠY: {err}")
            else:
                pred, coefs, n_missing = b1_calibrate(x, tf.y, tf.folds, tf.n_splits)
                oof["B1"] = pred
                rmse_by_config["B1"] = C.rmse(y, pred)
                status["B1"].update({
                    "state": "da_chay", "input_column": x_name,
                    "coefficients_per_fold": [{"a": round(a, 4), "b": round(b, 4)}
                                              for a, b in coefs],
                    "n_without_cnnaffinity": n_missing,
                    "rmse": round(rmse_by_config["B1"], 4),
                })
                print(f"  cột đầu vào: {x_name}")
                print(f"  a mỗi fold: {[round(a, 3) for a, _ in coefs]}")
                print(f"  RMSE = {C.three_point_scale(rmse_by_config['B1'])}")
                if n_missing:
                    print(f"  {n_missing} chất không có CNNaffinity -> dự đoán bằng "
                          f"trung bình fold train")

                # Doc S7b: báo B1 CÓ và KHÔNG CÓ nhóm giao PDBbind.
                if mids_leak:
                    m = np.isin(tf.mids, mids_leak)
                    if m.any() and (~m).any():
                        status["B1"]["leakage_split"] = {
                            "n_leaked": int(m.sum()),
                            "rmse_on_leaked": round(C.rmse(y[m], pred[m]), 4),
                            "rmse_excluding_leaked": round(C.rmse(y[~m], pred[~m]), 4),
                            "source": leak_note,
                        }
                        ls = status["B1"]["leakage_split"]
                        print(f"  rò rỉ: RMSE trên {ls['n_leaked']} chất nhóm giao "
                              f"{ls['rmse_on_leaked']:.4f} so với "
                              f"{ls['rmse_excluding_leaked']:.4f} ở phần còn lại")
                        if ls["rmse_on_leaked"] < ls["rmse_excluding_leaked"] - 0.05:
                            notes.append(
                                "B1 tốt hơn rõ rệt trên nhóm GNINA đã thấy nhãn — đúng "
                                "như doc S7b dự báo. Con số dùng để so với họ A là số "
                                "KHÔNG CÓ nhóm giao."
                            )

    # --- B2 -------------------------------------------------------------------
    allowed, gate_notes = ordering_gate(rmse_by_config, requested, cfg)
    notes += [n for n in gate_notes if n.startswith("B2")]
    if "B2" in requested:
        print("\nB2 — đóng băng backbone, thay đầu hồi quy")
        if "B2" not in allowed:
            status["B2"]["reason"] = next(
                (n for n in gate_notes if n.startswith("B2")), "bị cổng thứ tự chặn")
            print(f"  CHƯA CHẠY: {status['B2']['reason']}")
        else:
            try:
                emb_in, emb_out = load_pooled_embeddings(tf.mids, cfg)
            except (FileNotFoundError, RuntimeError) as err:
                status["B2"]["reason"] = str(err).splitlines()[0]
                print(f"  CHƯA CHẠY: {err}")
            else:
                pred, info = fit_b2_head(emb_in, emb_out, tf.y, tf.folds,
                                         tf.n_splits, cfg, weights=w)
                oof["B2"] = pred
                rmse_by_config["B2"] = C.rmse(y, pred)
                status["B2"].update({"state": "da_chay", "rmse": round(rmse_by_config["B2"], 4),
                                     "pose_aggregate": pose_aggregate, **info})
                print(f"  PCA {info['pca_components']} chiều, alpha mỗi fold "
                      f"{info['alphas_per_fold']}")
                print(f"  RMSE = {C.three_point_scale(rmse_by_config['B2'])}")
                delta = rmse_by_config["B2"] - rmse_by_config.get("B1", float("nan"))
                print(f"  so với mốc B1: {delta:+.4f} "
                      f"({'vượt' if delta < 0 else 'KHÔNG vượt'})")

    # --- B3 -------------------------------------------------------------------
    allowed, gate_notes = ordering_gate(
        rmse_by_config, requested, cfg, oof=oof,
        scaffolds=tf.scaffolds if "B2" in oof and "B1" in oof else None,
        y=y if "B2" in oof and "B1" in oof else None,
    )
    notes += [n for n in gate_notes if n.startswith("B3")]
    if "B3" in requested:
        print("\nB3 — fine-tune khối conv cuối")
        print("  CẢNH BÁO: B3 về cấu trúc là ĐÚNG thí nghiệm đã thất bại với "
              "ResNet-18 (train 0,342 / val 0,827 trên cùng 7.444 mẫu).")
        if "B3" not in allowed:
            status["B3"]["reason"] = next(
                (n for n in gate_notes if n.startswith("B3")), "bị cổng thứ tự chặn")
            print(f"  CHƯA CHẠY: {status['B3']['reason']}")
        else:
            try:
                finetune_b3(cfg, tf, weights=w)
            except (RuntimeError, NotImplementedError, FileNotFoundError) as err:
                status["B3"]["reason"] = str(err).splitlines()[0]
                print(f"  CHƯA CHẠY: {err}")

    # --- ghi ra ---------------------------------------------------------------
    REPORTS.mkdir(parents=True, exist_ok=True)
    if oof:
        out = pd.DataFrame({
            "mid": tf.mids, "y_true": tf.y, "fold": tf.folds, "scaffold": tf.scaffolds,
        })
        for c, p in oof.items():
            out[f"pred_{c}"] = p
        out.to_csv(OOF_PATH, index=False)
        print(f"\nđã ghi {OOF_PATH.relative_to(C.REPO_ROOT)} "
              f"({', '.join(sorted(oof))})")
    else:
        # Doc S9: "Một cấu hình chưa chạy thì GHI LÀ CHƯA CHẠY, KHÔNG TẠO FILE TRỐNG."
        print("\nKhông cấu hình nào chạy được — KHÔNG ghi predictions_oof_b.csv rỗng.")
        print("Trạng thái từng cấu hình nằm ở reports/s7_model_b.json.")

    meta = {
        "family": "B",
        "fold_fingerprint": tf.fold_fingerprint,
        "n_train": len(tf),
        "inverse_variance_weights": weight_note,
        "pose_aggregate": pose_aggregate,
        "pose_aggregate_deviation": POSE_AGGREGATE_DEVIATION,
        "configs": status,
        "ordering_notes": notes,
        "benchmark_rule": "B1 là mốc phải vượt của cả họ B (doc S7).",
    }
    (REPORTS / "s7_model_b.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    if notes:
        print("\nGhi chú:")
        for n in notes:
            print(f"  - {n}")
    C.write_manifest("S7_model_b", REPORTS, inputs=[FEATURE_DIR],
                     outputs=[OOF_PATH] if oof else [], extra=meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
