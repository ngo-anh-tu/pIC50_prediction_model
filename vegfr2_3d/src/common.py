"""
Mọi thứ dùng chung giữa các module S0-S9.

Doc, mục cấu trúc repo: "common.py giữ mọi thứ dùng chung giữa các module, nhất là
hàm chuẩn hóa phân tử và bộ chia CV. Hai thứ đó mà lệch giữa các module thì sai sẽ
lặng lẽ, không báo lỗi."

Vì vậy mọi module BẮT BUỘC gọi:
    - standardize_smiles()  thay vì tự chuẩn hóa      (S0 và S2 phải khớp nhau)
    - load_train_frame()    thay vì tự đọc split + tự chia fold
                            (S7 họ A, S7 họ B và S8 phải khớp NHAU TỪNG HÀNG)
    - make_cv_folds()       thay vì tự chia fold       (S0, S6, S7 phải khớp nhau)
    - murcko_scaffold()     thay vì tự tính scaffold
    - cluster_bootstrap_paired() cho mọi khoảng tin cậy
    - load_inverse_variance_weights() nếu dùng trọng số 1/σ², để HAI HỌ cùng dùng

Không import rdkit ở top-level: các module chỉ làm I/O hoặc thống kê vẫn chạy
được trong env không có rdkit. Hàm nào cần rdkit sẽ gọi _require_rdkit().
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "config"


# ===========================================================================
# Cấu hình và provenance
# ===========================================================================

def load_config(path: str | Path | None = None) -> dict:
    """Đọc config/pipeline.yaml. Mọi module đọc cấu hình qua đây."""
    import yaml
    path = Path(path) if path else CONFIG_DIR / "pipeline.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def load_thresholds(path: str | Path | None = None) -> dict:
    """Đọc config/thresholds.yaml."""
    import yaml
    path = Path(path) if path else CONFIG_DIR / "thresholds.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def require_frozen_thresholds() -> dict:
    """S8 gọi hàm này. Ngưỡng chưa đóng băng thì từ chối chạy.

    Doc: "Ngưỡng này được ghi vào config/thresholds.yaml và commit TRƯỚC khi chạy S8."
    Chốt này biến một kỷ luật quy trình thành một lỗi cứng.
    """
    thresholds = load_thresholds()
    if not thresholds.get("provenance", {}).get("frozen"):
        raise RuntimeError(
            "config/thresholds.yaml chưa đóng băng (provenance.frozen = false).\n"
            "Chạy S0 để suy ra ngưỡng từ dữ liệu, đặt frozen: true, rồi COMMIT "
            "trước khi chạy S8. Chốt ngưỡng sau khi nhìn kết quả là p-hacking."
        )
    return thresholds


def git_sha(short: bool = True) -> str:
    """SHA của commit hiện tại. Mọi báo cáo cổng phải ghi kèm số này."""
    try:
        args = ["git", "-C", str(REPO_ROOT), "rev-parse"]
        if short:
            args.append("--short")
        args.append("HEAD")
        sha = subprocess.run(args, capture_output=True, text=True, timeout=10)
        if sha.returncode != 0:
            return "NO_COMMIT"
        dirty = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10,
        )
        return sha.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:
        return "NO_GIT"


def file_digest(path: str | Path, n_bytes: int = 1 << 20) -> str:
    """SHA256 rút gọn của một file, để truy vết đầu vào của từng stage."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(n_bytes):
            h.update(chunk)
    return h.hexdigest()[:16]


def write_manifest(
    stage: str,
    out_dir: str | Path,
    inputs: Sequence[str | Path],
    outputs: Sequence[str | Path],
    extra: dict | None = None,
) -> Path:
    """Ghi MANIFEST.json cho một stage: ai sinh ra file này, từ đầu vào nào.

    Đây là cơ chế kiểm soát luồng dữ liệu. Mỗi thư mục stage tự khai báo
    đầu vào (kèm digest) và đầu ra, nên khi một con số ở báo cáo trông lạ,
    truy ngược được về đúng file và đúng commit đã sinh ra nó.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "stage": stage,
        "git_sha": git_sha(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV", "?"),
        "inputs": [
            {"path": str(p), "digest": file_digest(p) if Path(p).is_file() else None,
             "exists": Path(p).exists()}
            for p in inputs
        ],
        "outputs": [
            {"path": str(p), "digest": file_digest(p) if Path(p).is_file() else None,
             "exists": Path(p).exists()}
            for p in outputs
        ],
        "config_snapshot": load_config(),
        **(extra or {}),
    }
    path = out_dir / "MANIFEST.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str))
    return path


# ===========================================================================
# Chuẩn hóa phân tử — S0 và S2 PHẢI gọi chung hàm này
# ===========================================================================

def _require_rdkit():
    try:
        import rdkit  # noqa: F401
    except ImportError as err:
        raise RuntimeError(
            "Module này cần rdkit. Chạy bằng env có rdkit, ví dụ:\n"
            "  /opt/anaconda3/envs/CNN_molecular_model/bin/python ...\n"
            "Xem ENVIRONMENTS.md để biết env nào chạy module nào."
        ) from err


@dataclass
class StandardResult:
    """Kết quả chuẩn hóa một SMILES.

    inchikey_full  : khóa đầy đủ, PHÂN BIỆT lập thể -> ghép CHẶT, dùng cho CỔNG 1.
    inchikey_block1: khối đầu (14 ký tự), chỉ là kết nối -> ghép LỎNG, dùng cho
                     báo cáo rò rỉ.
    Doc S0 bẫy 1: phải báo CẢ HAI mức, vì ghép lỏng bắt nhầm đồng phân còn ghép
    chặt bỏ sót chất chỉ khác muối hoặc trạng thái proton.
    """
    smiles_input: str
    smiles_std: str | None = None
    inchikey_full: str | None = None
    inchikey_block1: str | None = None
    ok: bool = False
    error: str | None = None
    transforms: list[str] = field(default_factory=list)
    # Hai cờ cảnh báo, ghi ra ligands/prep_log.csv và đếm trong audit.json.
    # stereo_lost: lớp lập thể của InChIKey biến mất so với đầu vào -> vi phạm
    #   yêu cầu "giữ nguyên lập thể" của S2, phải điều tra chứ không bỏ qua.
    # tautomer_changed: skeleton đổi do chuẩn hóa tautomer -> cột donor/acceptor
    #   của IFP sẽ khác. Doc S2 bẫy 1.
    stereo_lost: bool = False
    tautomer_changed: bool = False


_STANDARDIZER_CACHE: dict[str, Any] = {}


def standardize_smiles(smiles: str, cfg: dict | None = None) -> StandardResult:
    """Chuẩn hóa một SMILES theo đúng cấu hình ligands.standardize.

    Các bước, theo doc S2 việc 1-2: bóc muối, trung hòa điện tích không cần thiết,
    chuẩn hóa nhóm chức, rồi chuẩn hóa tautomer.

    Lập thể được GIỮ NGUYÊN như SMILES gốc ghi (doc S2 việc 4: tập có 75 cặp
    enantiomer, không được tự ý bỏ hay sinh thêm tâm bất đối).
    """
    _require_rdkit()
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    cfg = cfg or load_config()
    std_cfg = cfg["ligands"]["standardize"]
    taut_cfg = cfg["ligands"]["tautomer"]
    result = StandardResult(smiles_input=smiles)

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        result.error = "SMILES không parse được"
        return result

    try:
        if std_cfg.get("normalize_groups", True):
            mol = rdMolStandardize.Normalize(mol)
            result.transforms.append("normalize")
        if std_cfg.get("strip_salts", True):
            before = Chem.MolToSmiles(mol)
            mol = rdMolStandardize.FragmentParent(mol)
            if Chem.MolToSmiles(mol) != before:
                result.transforms.append("strip_salts")
        if std_cfg.get("neutralize", True):
            before = Chem.MolToSmiles(mol)
            mol = rdMolStandardize.Uncharger().uncharge(mol)
            if Chem.MolToSmiles(mol) != before:
                result.transforms.append("neutralize")
        # Khóa lập thể TRƯỚC khi chuẩn hóa tautomer, để so sau.
        key_before = Chem.MolToInchiKey(mol)

        if taut_cfg.get("canonical_only", True):
            if "taut" not in _STANDARDIZER_CACHE:
                # MẶC ĐỊNH CỦA RDKIT BÓC LẬP THỂ: tautomerRemoveSp3Stereo = True.
                # Với tập có 75 cặp enantiomer, để mặc định thì hai enantiomer gộp
                # thành một InChIKey và phép ghép co-crystal ở S0 sai mà không báo lỗi.
                params = rdMolStandardize.CleanupParameters()
                params.tautomerRemoveSp3Stereo = not taut_cfg.get("preserve_sp3_stereo", True)
                params.tautomerRemoveBondStereo = not taut_cfg.get("preserve_bond_stereo", True)
                _STANDARDIZER_CACHE["taut"] = rdMolStandardize.TautomerEnumerator(params)
            mol = _STANDARDIZER_CACHE["taut"].Canonicalize(mol)
            result.transforms.append("canonical_tautomer")

        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)

        # So lớp lập thể và lớp skeleton của InChIKey trước/sau chuẩn hóa tautomer.
        key_after = Chem.MolToInchiKey(mol)
        if key_before and key_after:
            b, a = key_before.split("-"), key_after.split("-")
            # Khối 2 mang lập thể; "UHFFFAOYSA" nghĩa là không có thông tin lập thể.
            if b[1] != "UHFFFAOYSA" and a[1] == "UHFFFAOYSA":
                result.stereo_lost = True
                result.transforms.append("STEREO_LOST")
            if b[0] != a[0]:
                result.tautomer_changed = True
                result.transforms.append("tautomer_skeleton_changed")
        result.smiles_std = Chem.MolToSmiles(mol)
        key = Chem.MolToInchiKey(mol)
        if not key:
            result.error = "không sinh được InChIKey"
            return result
        result.inchikey_full = key
        result.inchikey_block1 = key.split("-")[0]
        result.ok = True
    except Exception as err:  # hóa học lạ -> ghi lý do, không nuốt lỗi
        result.error = f"{type(err).__name__}: {err}"
    return result


def standardizer_versions() -> dict:
    """Phiên bản thư viện chuẩn hóa — ghi vào audit.json.

    Doc S2 bẫy 1: "bộ quy tắc và phiên bản thư viện phải ghi vào audit.json,
    và không được đổi giữa chừng", vì đổi quy tắc tautomer là đổi cột
    donor/acceptor của IFP.
    """
    _require_rdkit()
    import rdkit
    return {
        "rdkit": rdkit.__version__,
        "tautomer_ruleset": load_config()["ligands"]["tautomer"]["ruleset"],
    }


# ===========================================================================
# Scaffold
# ===========================================================================

def murcko_scaffold(smiles_or_mol, chirality: bool = True) -> str | None:
    """Murcko scaffold. chirality=True giữ lập thể (khớp cv.group_by của config)."""
    _require_rdkit()
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    mol = Chem.MolFromSmiles(smiles_or_mol) if isinstance(smiles_or_mol, str) else smiles_or_mol
    if mol is None:
        return None
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(scaffold, isomericSmiles=chirality)
    except Exception:
        return None


def max_tanimoto_to_reference(
    query_smiles: Sequence[str], reference_smiles: Sequence[str], radius: int = 2, n_bits: int = 2048
) -> list[float]:
    """Tanimoto lớn nhất từ mỗi chất query tới tập tham chiếu (ECFP4).

    S8 dùng để phân tầng: doc nói lợi ích của IFP PHẢI nằm ở nhóm xa train nhất.
    """
    _require_rdkit()
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    ref_fps = [gen.GetFingerprint(m) for s in reference_smiles
               if (m := Chem.MolFromSmiles(s)) is not None]
    out = []
    for s in query_smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None or not ref_fps:
            out.append(float("nan"))
            continue
        sims = DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(mol), ref_fps)
        out.append(max(sims))
    return out


# ===========================================================================
# Bộ chia CV — S0, S6, S7 PHẢI gọi chung hàm này
# ===========================================================================

def make_cv_folds(
    groups: Sequence[str], n_splits: int = 5, seed: int = 20261223
) -> list[int]:
    """Chia fold theo nhóm scaffold. Trả về mảng chỉ số fold cho từng hàng.

    Không dùng sklearn GroupKFold trực tiếp để fold tái lập được qua mọi phiên bản
    sklearn và phụ thuộc tường minh vào seed. Thuật toán: xếp nhóm theo kích thước
    giảm dần (bắt tay hòa bằng seed), lần lượt bỏ nhóm lớn nhất vào fold đang nhỏ nhất.

    BẢO ĐẢM: không scaffold nào nằm ở hai fold. tests/test_no_fold_leak.py khẳng định.
    """
    import random

    by_group: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)

    names = sorted(by_group)  # sắp xếp xác định trước khi xáo
    random.Random(seed).shuffle(names)
    names.sort(key=lambda g: len(by_group[g]), reverse=True)

    fold_sizes = [0] * n_splits
    fold_of = [-1] * len(groups)
    for g in names:
        target = min(range(n_splits), key=lambda f: (fold_sizes[f], f))
        for i in by_group[g]:
            fold_of[i] = target
        fold_sizes[target] += len(by_group[g])

    assert all(f >= 0 for f in fold_of), "có hàng chưa được gán fold"
    return fold_of


def assert_no_fold_leak(groups: Sequence[str], fold_of: Sequence[int]) -> None:
    """Khẳng định không scaffold nào xuất hiện ở hai fold. Gọi được từ mọi module."""
    seen: dict[str, int] = {}
    for g, f in zip(groups, fold_of):
        if g in seen and seen[g] != f:
            raise AssertionError(f"scaffold {g!r} nằm ở cả fold {seen[g]} và {f}")
        seen[g] = f


@dataclass
class TrainFrame:
    """Tập train kèm scaffold và fold. MỘT nguồn duy nhất cho CẢ HAI họ mô hình.

    Doc S8: họ B "sinh dự đoán out-of-fold trên ĐÚNG CÁC FOLD ĐÓ và ĐÚNG TẬP MID
    ĐÓ, nên Δ so với nhánh A tính được y hệt và đứng chung một bảng". Điều kiện đó
    chỉ đúng nếu s7_model_a.py và s7_model_b.py KHÔNG tự chia fold mỗi bên một lần.

    `fold_fingerprint` biến điều kiện đó thành một con số so được: mỗi module ghi
    nó vào file dự đoán, S8 bắt hai file phải trùng. Lệch là lỗi cứng, không phải
    một Δ hơi khác mà không ai phát hiện.
    """
    mids: list[int]
    y: list[float]
    smiles: list[str]
    scaffolds: list[str]
    folds: list[int]
    n_splits: int
    fold_seed: int

    def __len__(self) -> int:
        return len(self.mids)

    @property
    def fold_fingerprint(self) -> str:
        """Digest của cặp (mid, fold) theo thứ tự hàng. Hai họ phải cho cùng một số."""
        h = hashlib.sha256()
        for mid, f in zip(self.mids, self.folds):
            h.update(f"{mid}:{f};".encode())
        return h.hexdigest()[:16]

    def as_arrays(self):
        """(y, folds) dưới dạng numpy, tiện cho vòng CV."""
        import numpy as np
        return np.asarray(self.y, float), np.asarray(self.folds, int)


def load_train_frame(cfg: dict | None = None, limit: int | None = None) -> TrainFrame:
    """Dựng tập train: CHỈ 7.444 chất split=train. Val và test KHÔNG chạm.

    Mọi module mô hình (S7 họ A, S7 họ B) và S8 gọi hàm này thay vì tự đọc CSV và
    tự chia fold. Xem TrainFrame để biết vì sao.
    """
    import pandas as pd

    cfg = cfg or load_config()
    split = pd.read_csv(REPO_ROOT / cfg["paths"]["raw_split"])
    subset = cfg["evaluation"]["cv"].get("subset", "train")
    train = split[split["split"] == subset].reset_index(drop=True)
    if limit:
        train = train.head(limit)

    scaffolds = [murcko_scaffold(s) or f"__none_{i}" for i, s in enumerate(train["smiles"])]
    n_splits = cfg["evaluation"]["cv"]["n_splits"]
    fold_seed = cfg["evaluation"]["cv"]["fold_seed"]
    folds = make_cv_folds(scaffolds, n_splits, fold_seed)
    assert_no_fold_leak(scaffolds, folds)

    return TrainFrame(
        mids=[int(m) for m in train["orig_idx"]],
        y=[float(v) for v in train["label"]],
        smiles=list(train["smiles"]),
        scaffolds=scaffolds,
        folds=list(folds),
        n_splits=n_splits,
        fold_seed=fold_seed,
    )


def load_inverse_variance_weights(mids: Sequence[int]) -> tuple[Any, str]:
    """Trọng số 1/σ² mỗi chất, nếu nhánh hạ sàn nhiễu đã chạy.

    Doc S7b: "Trọng số 1/σ² nếu nhánh hạ sàn nhiễu đã chạy. ÁP CHO CẢ HAI HỌ để
    phép so sánh còn hợp lệ." Vì vậy hàm này nằm ở common chứ không nằm trong một
    họ: một họ có trọng số còn họ kia không thì hai cột Δ trong bảng S8 đo hai
    đại lượng khác nhau.

    Trả về (trọng số hoặc None, lý do). Chưa có bảng σ mỗi chất thì trả None —
    chạy không trọng số và GHI LẠI là chưa có, không âm thầm coi như σ đồng nhất.
    """
    path = REPO_ROOT / "data" / "audit" / "per_compound_sigma.csv"
    if not path.exists():
        return None, f"chưa có {path.relative_to(REPO_ROOT)} (nhánh hạ sàn nhiễu chưa chạy)"

    import numpy as np
    import pandas as pd

    df = pd.read_csv(path).set_index("mid")
    if "sigma" not in df.columns:
        return None, f"{path.name} thiếu cột `sigma`"
    sigma = df["sigma"].reindex(mids).to_numpy(float)
    # Chất không có phép đo lặp -> σ không đo được -> dùng σ_pooled làm mặc định,
    # tức trọng số 1. Không loại chúng: loại là đổi tập đánh giá.
    floor = load_thresholds()["reference_scale"]["noise_floor"]["sigma_pooled"]
    sigma = np.where(np.isfinite(sigma) & (sigma > 0), sigma, floor)
    w = (floor / sigma) ** 2  # chuẩn hóa về 1 ở chất có σ = σ_pooled
    n_measured = int(np.isfinite(df["sigma"].reindex(mids).to_numpy(float)).sum())
    return w, f"1/σ² trên {n_measured}/{len(mids)} chất có phép đo lặp"


def macro_rmse(y_true, y_pred, groups: Sequence[str]) -> float:
    """Trung bình RMSE TỪNG NHÓM, không phải RMSE gộp toàn tập.

    Doc S7b, nhắc lại Mục 5.6 của báo cáo v1: tiêu chí chọn checkpoint theo val
    RMSE tổng gộp BỊ NHIỄU CHI PHỐI — biên giữa epoch tốt nhất và epoch nhì chỉ
    0,001-0,003 trong khi đổi thành phần một nhóm scaffold làm xê dịch 0,0315.
    Macro-RMSE cho mỗi nhóm scaffold một phiếu bằng nhau nên bớt bị một nhóm lớn
    kéo đi.
    """
    import numpy as np
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    groups = np.asarray(groups)
    per = [rmse(y_true[groups == g], y_pred[groups == g]) for g in np.unique(groups)]
    return float(np.mean(per)) if per else float("nan")


# ===========================================================================
# Metrics và bootstrap
# ===========================================================================

def rmse(y_true, y_pred) -> float:
    import numpy as np
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def pearson(y_true, y_pred) -> float:
    import numpy as np
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if y_true.std() == 0 or y_pred.std() == 0:
        return float("nan")
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def spearman(y_true, y_pred) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(y_true, y_pred).statistic)


def enrichment_at_top(y_true, y_pred, top_pct: float) -> float:
    """Tỷ lệ chất thực sự thuộc top-k% mà mô hình cũng xếp vào top-k%.

    Doc S8: chỉ số PHỤ. Nếu mục đích thực tế là chọn hợp chất thì đây mới là
    chỉ số đúng, nhưng ngưỡng phải chốt trước khi chạy.
    """
    import numpy as np
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    k = max(1, int(round(len(y_true) * top_pct / 100)))
    true_top = set(np.argsort(-y_true)[:k])
    pred_top = set(np.argsort(-y_pred)[:k])
    return len(true_top & pred_top) / k


@dataclass
class BootstrapResult:
    delta: float
    ci_low: float
    ci_high: float
    n_resamples: int
    n_clusters: int
    excludes_zero: bool

    def verdict(self, success_threshold: float) -> str:
        """Phán quyết theo bảng trong doc (mục ngưỡng)."""
        if not self.excludes_zero:
            return "null"
        if self.delta <= success_threshold:
            return "thanh_cong"
        if self.delta < 0:
            return "tin_hieu_yeu"
        return "gay_hai"


def cluster_bootstrap_paired(
    y_true,
    pred_3d,
    pred_2d,
    clusters: Sequence[str],
    n_resamples: int = 2000,
    seed: int = 20261223,
    alpha: float = 0.05,
) -> BootstrapResult:
    """Bootstrap ghép cặp, LẤY MẪU THEO CỤM SCAFFOLD chứ không theo phân tử.

    Doc, nguyên tắc thiết kế số 3 + giới hạn số 5 của báo cáo v1: bootstrap theo
    phân tử coi 81 chất urea gần trùng nhau là 81 quan sát độc lập, nên CI quá hẹp.
    Lấy mẫu theo scaffold cho CI RỘNG HƠN; đó là CI đúng.

    Δ = RMSE(nhánh 3D) − RMSE(nhánh 2D). Âm nghĩa là 3D có lợi.
    """
    import numpy as np

    y_true = np.asarray(y_true, float)
    pred_3d = np.asarray(pred_3d, float)
    pred_2d = np.asarray(pred_2d, float)
    clusters = np.asarray(clusters)

    uniq = np.unique(clusters)
    idx_of = {c: np.flatnonzero(clusters == c) for c in uniq}
    rng = np.random.default_rng(seed)

    point = rmse(y_true, pred_3d) - rmse(y_true, pred_2d)
    deltas = np.empty(n_resamples)
    for b in range(n_resamples):
        picked = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([idx_of[c] for c in picked])
        deltas[b] = rmse(y_true[rows], pred_3d[rows]) - rmse(y_true[rows], pred_2d[rows])

    low, high = np.percentile(deltas, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return BootstrapResult(
        delta=float(point),
        ci_low=float(low),
        ci_high=float(high),
        n_resamples=n_resamples,
        n_clusters=len(uniq),
        excludes_zero=bool(low > 0 or high < 0),
    )


def pooled_sigma(groups: Iterable[Sequence[float]]) -> tuple[float, int, int]:
    """σ_pooled từ các nhóm phép đo lặp. Trả về (sigma, số nhóm dùng được, tổng phép đo).

    σ_pooled = sqrt( Σ(nᵢ−1)·sᵢ² / Σ(nᵢ−1) ), chỉ tính nhóm có nᵢ ≥ 2.
    """
    import numpy as np
    num = den = 0.0
    n_groups = n_meas = 0
    for values in groups:
        v = np.asarray(list(values), float)
        v = v[~np.isnan(v)]
        n_meas += len(v)
        if len(v) < 2:
            continue
        num += (len(v) - 1) * v.var(ddof=1)
        den += len(v) - 1
        n_groups += 1
    return (float(math.sqrt(num / den)) if den else float("nan")), n_groups, n_meas


def pairwise_sigma(groups: Iterable[Sequence[float]]) -> float:
    """σ_pairwise: độ lệch chuẩn suy từ hiệu của mọi cặp phép đo trong cùng nhóm.

    σ = sd(hiệu) / √2. Vòng trước được 0,604 cho đại lượng này.
    """
    import numpy as np
    diffs = []
    for values in groups:
        v = np.asarray(list(values), float)
        v = v[~np.isnan(v)]
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                diffs.append(v[i] - v[j])
    if len(diffs) < 2:
        return float("nan")
    return float(np.std(diffs, ddof=1) / math.sqrt(2))


def three_point_scale(value: float, thresholds: dict | None = None) -> str:
    """Đọc một RMSE trên thang ba mốc: hằng số, 2D, sàn nhiễu.

    Doc S9: "Thang ba mốc trên mọi con số RMSE". Hàm này để báo cáo không bao giờ
    in một RMSE trần trụi.
    """
    t = (thresholds or load_thresholds())["reference_scale"]
    const = t["constant_baseline"]["val_rmse"]
    base = t["baseline_2d"]["cv_rmse"]
    floor = t["noise_floor"]["sigma_pooled"]
    if value >= const:
        return f"{value:.4f} (tệ hơn baseline hằng số {const:.4f} — vô nghĩa)"
    if value > base:
        return f"{value:.4f} (chưa vượt baseline 2D {base:.4f})"
    if value > floor:
        frac = (base - value) / (base - floor)
        return f"{value:.4f} (vượt 2D, chiếm {frac:.0%} headroom tới sàn {floor:.3f})"
    return f"{value:.4f} (DƯỚI sàn nhiễu {floor:.3f} — nghi ngờ rò rỉ)"


__all__ = [
    "REPO_ROOT", "CONFIG_DIR",
    "load_config", "load_thresholds", "require_frozen_thresholds",
    "git_sha", "file_digest", "write_manifest",
    "StandardResult", "standardize_smiles", "standardizer_versions",
    "murcko_scaffold", "max_tanimoto_to_reference",
    "make_cv_folds", "assert_no_fold_leak",
    "TrainFrame", "load_train_frame", "load_inverse_variance_weights",
    "rmse", "pearson", "spearman", "enrichment_at_top", "macro_rmse",
    "BootstrapResult", "cluster_bootstrap_paired",
    "pooled_sigma", "pairwise_sigma", "three_point_scale",
]
