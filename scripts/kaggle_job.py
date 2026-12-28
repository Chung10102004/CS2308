"""Điều khiển các task GPU trên Kaggle bằng Kaggle CLI (theo mẫu Lab2/kaggle/build_gfp_kernel.py).

  python scripts/kaggle_job.py upload                    # đóng gói data/kaggle_pack → dataset riêng tư
  python scripts/kaggle_job.py push --task crossenc      # sinh kernel + push (GPU, internet)
  python scripts/kaggle_job.py wait --task crossenc      # đợi complete/error
  python scripts/kaggle_job.py pull --task crossenc      # tải output về results/kaggle/<task>/
  python scripts/kaggle_job.py all --task crossenc       # push + wait + pull
Thêm --smoke để chạy thử trên 3 truy vấn mỗi tập.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import pack as packmod  # noqa: E402
from src.utils.paths import PACK, RESULTS  # noqa: E402

OWNER = "hoangducchung"
DATASET = f"{OWNER}/biorerank-pack"
CODE_DS = f"{OWNER}/biorerank-code"          # chỉ mã nguồn (nhẹ): cập nhật code mà không phải tải lại gói dữ liệu
KERNELS = ROOT / "kaggle" / "kernels"
ALL9 = ["trec-covid", "scifact", "nfcorpus", "bioasq", "ohsumed", "trec-ct", "nq", "scidocs", "fiqa"]
TASKS = {
    # task: (gpu, kernel_sources, env)
    "crossenc": (True, [], {}),
    "medcpt_feat": (True, [], {}),
    "biowordvec_cut": (False, [], {}),
    "bilstm": (True, ["biowordvec_cut"], {}),
    # kiểm E0: cấu hình giống Rankify (bài báo) — chỉ abstract, fp32, không cắt 512 với cross-encoder
    "crossenc_rankify": (True, [], {"CE_DOCFMT": "text", "CE_FP32": "1", "CE_MAXLEN": "model", "CE_TAG": ".rk",
                                     "CE_SETS": "trec-covid,nfcorpus,scifact", "CE_E2": "0",
                                     "CE_MODELS": "bge_v2_m3,monot5_base,bge_base,bge_large,mxbai_base", "CE_BATCH": "16"}),
    # cải tiến (07/11): cross-encoder trên dev cho RRF; Qwen3-Reranker-4B; BiLSTM-ESIM v2 + ablation
    "crossenc_dev": (True, [], {"CE_SPLIT": "dev", "CE_E2": "0"}),
    "qwen3": (True, [], {}),
    "bilstm2": (True, [], {"BILSTM_TAG": "bilstm2", "BILSTM_EM": "1", "BILSTM_OOV": "alacarte", "BILSTM_OOV_TRAIN": "1",
                           "BILSTM_EPOCHS": "15", "BILSTM_PATIENCE": "3", "BILSTM_DEV_RUNS": "1"}),
    "bilstm2_abl": (True, [], {"BILSTM_ABLATION": "1", "BILSTM_OOV_TRAIN": "1", "BILSTM_EPOCHS": "15",
                               "BILSTM_PATIENCE": "3", "BILSTM_SEEDS": "0"}),
    # bổ sung seed 1, 2 cho hai bản ablation để chọn phiên bản theo dev một cách công bằng (3 seed mỗi bản)
    "bilstm2_noem_s12": (True, [], {"BILSTM_TAG": "bilstm2_noem", "BILSTM_EM": "0", "BILSTM_OOV": "alacarte",
                                    "BILSTM_OOV_TRAIN": "1", "BILSTM_EPOCHS": "15", "BILSTM_PATIENCE": "3",
                                    "BILSTM_SEEDS": "1,2", "BILSTM_DEV_RUNS": "1"}),
    "bilstm2_nooov_s12": (True, [], {"BILSTM_TAG": "bilstm2_nooov", "BILSTM_EM": "1", "BILSTM_OOV": "random",
                                     "BILSTM_OOV_TRAIN": "1", "BILSTM_EPOCHS": "15", "BILSTM_PATIENCE": "3",
                                     "BILSTM_SEEDS": "1,2", "BILSTM_DEV_RUNS": "1"}),
    # mở rộng y sinh (27/12): dữ liệu mới + BM25 trên CPU
    "prep_bio": (False, [], {}),
    "prep_nq": (False, [], {"PREP_SETS": "nq"}),
    "biowordvec_cut2": (False, ["prep_bio", "prep_nq"], {}),
    # Qwen3-4B với định dạng prompt chính thức trên cả 6 bộ y sinh (bản cũ qwen3_4b token hóa rời từng phần)
    "qwen3_new": (True, ["prep_bio", "prep_nq"], {"QWEN_SETS": "bioasq,ohsumed,trec-ct,trec-covid,nfcorpus,scifact", "QWEN_NAME": "qwen3_4b_v2"}),
    "qwen3_ctl": (True, ["prep_bio", "prep_nq"], {"QWEN_SETS": "scidocs,nq,fiqa", "QWEN_NAME": "qwen3_4b_v2"}),
    # mọi cross-encoder trên 9 bộ và các biến thể truy vấn
    "ce_all": (True, ["prep_bio", "prep_nq"], {"CE_EXTRA": "1", "CE_E2": "0", "CE_PARALLEL": "medcpt_ce,bert_msmarco,biobert_msmarco,bge_base,electra_msmarco|bge_v2_m3,mxbai_base",
               "CE_JOBS": ",".join(["trec-covid", "scifact", "nfcorpus", "bioasq", "ohsumed", "trec-ct", "nq", "scidocs", "fiqa"]
                                   + [f"trec-covid:{v}" for v in ("Q-auto", "Q-cov", "Q-autocov", "Q-kw")] + ["bioasq:Q-auto", "ohsumed:Q-auto", "scifact:Q-auto"]
                                   + [f"{d}:Q-syn" for d in ("scifact", "ohsumed", "bioasq", "trec-covid", "trec-ct", "nfcorpus")])}),
    # 28/12: BioBERT tách từ giữ chữ hoa (mọi bộ, mọi biến thể); bge-large và MonoT5 (bản sửa lỗi cắt) trên các bộ mới
    "ce_more": (True, ["prep_bio", "prep_nq"], {"CE_EXTRA": "1", "CE_E2": "0", "CE_T5_KEEP": "1", "CE_PARALLEL": "biobert_cased,bge_large|monot5_base",
                "CE_JOBS_biobert_cased": ",".join(ALL9 + [f"trec-covid:{v}" for v in ("Q-auto", "Q-cov", "Q-autocov", "Q-kw")]),
                "CE_JOBS_bge_large": "bioasq,ohsumed,trec-ct,nq,scidocs,fiqa", "CE_JOBS_monot5_base": ",".join(ALL9)}),
    # kiểm độ nhạy: MedCPT-CE và bge-v2-m3 ở fp32 thay vì fp16
    "ce_fp32": (True, ["prep_bio", "prep_nq"], {"CE_EXTRA": "1", "CE_E2": "0", "CE_FP32": "1", "CE_TAG": ".fp32", "CE_BATCH": "16", "CE_PARALLEL": "medcpt_ce|bge_v2_m3",
                "CE_JOBS": "trec-covid,trec-covid:Q-kw,nq,fiqa,scifact"}),
    "medcpt_feat3": (True, ["prep_bio", "prep_nq"], {"MEDCPT_ONLY": "bioasq,ohsumed,trec-ct,scidocs,nq,fiqa"}),
    # chẩn đoán → chữa MedCPT-CE: 3 nhánh × 3 seed
    "tune_gpu": (True, ["prep_bio", "prep_nq"], {"TUNE_JOBS": ",".join(f"{a}:{s}" for s in range(3) for a in ("bioq", "finq", "biokw"))}),
    # 28/12: tách tác động của tiền huấn luyện y sinh (BERT và PubMedBERT học MS MARCO bằng cùng một công thức, 3 seed)
    "tune_msmarco": (True, ["prep_bio", "prep_nq"], {"MS_SOURCE": "top50", "MS_GROUPS": "56000", "TUNE_NAME": "msmarco_top50", "TUNE_JOBS": ",".join(f"{a}:{s}" for s in range(3) for a in ("bert", "pubmedbert"))}),
    # lần chạy trên (MS_SOURCE=top50) cho mô hình thua BM25 vì bài sai chỉ lấy từ 50 bài đứng đầu; lần hai dùng bộ ba chính thức của MS MARCO
    "tune_msmarco2": (True, ["prep_bio", "prep_nq"], {"TUNE_NAME": "msmarco", "TUNE_JOBS": ",".join(f"{a}:{s}" for s in range(3) for a in ("bert", "pubmedbert")),
                                                      "TUNE_SETS": "bioasq,trec-covid,ohsumed,trec-ct,scifact,nfcorpus,scidocs,nq,fiqa"}),
    # chạy lại riêng BERT seed 0: lần trên hỏng ở bước đo mốc tham chiếu, sau khi đã học xong; dùng cả hai GPU cho một job
    "tune_msbert0": (True, ["prep_bio", "prep_nq"], {"TUNE_NAME": "msmarco", "TUNE_JOBS": "bert:0", "TUNE_DP": "1", "TUNE_SETS": "bioasq,trec-covid,ohsumed,trec-ct,scifact,nfcorpus,scidocs,nq,fiqa"}),
    # MedCPT-CE có bộ từ vựng trùng khít bản PubMedBERT học cả toàn văn, không phải bản chỉ học tóm tắt: lặp lại bước 1 của RQ2 với đúng bản đó
    "tune_msfull": (True, ["prep_bio", "prep_nq"], {"TUNE_NAME": "msmarco", "TUNE_JOBS": "pubmedfull:0", "TUNE_DP": "1", "TUNE_DEADLINE": "3700", "TUNE_SETS": "trec-covid,scifact,nq,trec-ct,fiqa,ohsumed,bioasq,nfcorpus,scidocs"}),
    # 28/12: bài sai gần (hạng BM25 1–50) và xa (51–100) — kiểm vì sao MedCPT-CE yếu ở đầu danh sách
    "tune_neg": (True, ["prep_bio", "prep_nq"], {"TUNE_JOBS": ",".join(f"{a}:{s}" for s in range(3) for a in ("finnear", "finfar")),
                                                 "TUNE_SETS": "trec-covid,ohsumed,trec-ct,scifact,nfcorpus,bioasq"}),
    # 28/12: điều gì làm mọi nhánh tăng trên TREC-COVID — nhãn hỏi–đáp (nfcite bỏ nó) hay ứng viên BM25 (finrand bỏ nó)
    "tune_label": (True, ["prep_bio", "prep_nq"], {"TUNE_JOBS": ",".join(f"{a}:{s}" for s in range(3) for a in ("nfcite", "finrand")),
                                                   "TUNE_SETS": "trec-covid,ohsumed,trec-ct,scifact,bioasq"}),
    # 28/12: từng phần của truy vấn lâm sàng — kiểm vì sao MedCPT-CE thắng trên OHSUMED và TREC-CT
    "ce_clin": (True, ["prep_bio", "prep_nq"], {"CE_EXTRA": "1", "CE_E2": "0", "CE_PARALLEL": "bge_v2_m3|medcpt_ce,bert_msmarco,bge_base,mxbai_base",
                "CE_JOBS": "ohsumed:Q-need,ohsumed:Q-mesh,trec-ct:Q-lead,trec-ct:Q-mesh"}),
    # như ce_clin, bản "chỉ thuật ngữ" sinh lại bằng bộ khớp MeSH đầy đủ (src/data/mesh.py)
    "ce_clin2": (True, ["prep_bio", "prep_nq"], {"CE_EXTRA": "1", "CE_E2": "0", "CE_PARALLEL": "bge_v2_m3,mxbai_base|medcpt_ce,bert_msmarco,bge_base",
                 "CE_JOBS": "ohsumed:Q-term,trec-ct:Q-term"}),
    # 29/12: MedCPT-CE chỉ nhập abstract (như các run .rk đã có của năm reranker khác); chạy trên CPU, không tốn quota GPU
    **{f"ce_abs_{k}": (False, [], {"CE_MODELS": "medcpt_ce", "CE_DOCFMT": "text", "CE_FP32": "1", "CE_TAG": ".rk", "CE_E2": "0", "CE_BATCH": "16", "CE_SETS": d})
       for k, d in (("covid", "trec-covid"), ("scifact", "scifact"), ("nf", "nfcorpus"))},
    # BiLSTM: ctrl và pool chỉ khác nhau ở cách lấy bài đúng (cùng số nhóm, cùng tệp vector); bioasq: cùng nguồn dữ liệu với nhánh dạy thêm bioq
    "bilstm3": (True, ["prep_bio", "prep_nq", "biowordvec_cut2"], {"BILSTM_EXTRA": "1", "BILSTM_PARALLEL": json.dumps([
        {"BILSTM_TAG": "bilstm3_ctrl", "BILSTM_MAX_GROUPS": "4200"},
        {"BILSTM_TAG": "bilstm3_pool", "BILSTM_MAX_GROUPS": "4200", "BILSTM_POS_POOL": "1"},
        {"BILSTM_TAG": "bilstm3_bioasq", "BILSTM_MAX_GROUPS": "5000", "BILSTM_POS_POOL": "1", "BILSTM_TRAIN": "bioasq"}])}),
}
TASK_MODULE = {**{t: "ce_tune" for t in TASKS if t.startswith("tune_")}, **{t: "crossenc" for t in TASKS if t.startswith("ce_")}, "prep_nq": "prep_bio", "biowordvec_cut2": "biowordvec_cut", "qwen3_ctl": "qwen3",
               "qwen3_new": "qwen3", "medcpt_feat3": "medcpt_feat", "bilstm3": "bilstm",
               "crossenc_rankify": "crossenc", "crossenc_dev": "crossenc", "bilstm2": "bilstm", "bilstm2_abl": "bilstm",
               "bilstm2_noem_s12": "bilstm", "bilstm2_nooov_s12": "bilstm"}


def slug(task):
    return "biorerank-" + task.replace("_", "-")


def kaggle(*args, check=True, capture=False):
    cmd = ["kaggle", *map(str, args)]
    print("$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, check=False, text=True, capture_output=capture)
    if check and r.returncode != 0:
        raise SystemExit(f"Lỗi Kaggle CLI ({r.returncode}): {(r.stderr or '')[-500:]}")
    return r


def upload(msg="update"):
    if not (PACK / "PACK_MANIFEST.json").exists():
        packmod.build()
    packmod.refresh_code()                      # luôn gửi code mới nhất (tránh lỗi kernel chạy code cũ)
    meta = {"title": "biorerank-pack", "id": DATASET, "licenses": [{"name": "other"}]}
    (PACK / "dataset-metadata.json").write_text(json.dumps(meta, indent=1))
    exists = kaggle("datasets", "status", DATASET, check=False, capture=True)
    if exists.returncode == 0 and "ready" in (exists.stdout or "") + (exists.stderr or ""):
        kaggle("datasets", "version", "-p", PACK, "-m", msg, "--dir-mode", "zip")
    else:
        kaggle("datasets", "create", "-p", PACK, "--dir-mode", "zip")
    for _ in range(60):
        r = kaggle("datasets", "status", DATASET, check=False, capture=True)
        out = (r.stdout or "") + (r.stderr or "")
        print("  status:", out.strip()[-80:], flush=True)
        if "ready" in out:
            return
        time.sleep(20)
    raise SystemExit("Dataset chưa sẵn sàng sau 20 phút")


def upload_code(msg="code"):
    """Đẩy riêng src/ lên dataset biorerank-code; kernel ưu tiên code ở đây hơn code trong gói dữ liệu."""
    d = ROOT / "data" / "kaggle_code"
    if d.exists():
        shutil.rmtree(d)
    (d / "code").mkdir(parents=True)
    shutil.copytree(ROOT / "src", d / "code" / "src", ignore=shutil.ignore_patterns("__pycache__", "demo"))
    shutil.copy(ROOT / "requirements-kaggle.txt", d / "code")
    syn = sorted(p for v in ("syn", "mesh", "term", "need", "lead") for p in (ROOT / "data" / "pack2").rglob(f"*__Q-{v}.jsonl"))      # truy vấn sinh bằng MeSH (src/data/mesh.py)
    (d / "code" / "extra_queries").mkdir()
    for p in syn:
        shutil.copy(p, d / "code" / "extra_queries")
    (d / "CODE_MANIFEST.json").write_text(json.dumps({"stamp": time.strftime("%F %T")}))
    (d / "dataset-metadata.json").write_text(json.dumps(
        {"title": "biorerank-code", "id": CODE_DS, "licenses": [{"name": "other"}]}))
    ok = kaggle("datasets", "status", CODE_DS, check=False, capture=True)
    if ok.returncode == 0 and "ready" in (ok.stdout or "") + (ok.stderr or ""):
        kaggle("datasets", "version", "-p", d, "-m", msg, "--dir-mode", "zip")
    else:
        kaggle("datasets", "create", "-p", d, "--dir-mode", "zip")
    for _ in range(40):
        time.sleep(6)
        r = kaggle("datasets", "status", CODE_DS, check=False, capture=True)
        if "ready" in (r.stdout or "") + (r.stderr or ""):
            return
    raise SystemExit("biorerank-code chưa sẵn sàng")


KERNEL_PY = '''# Sinh tự động bởi scripts/kaggle_job.py — đừng sửa tay.
import os, sys, shutil, subprocess, zipfile
from pathlib import Path
os.environ.update({env!r})
src = next(Path("/kaggle/input").rglob("PACK_MANIFEST.json")).parent
pack = Path("/kaggle/tmp/pack")
if pack.exists():
    shutil.rmtree(pack)
shutil.copytree(src, pack)
for z in list(pack.rglob("*.zip")):          # --dir-mode zip: thư mục con có thể là file .zip
    target = z.with_suffix("")
    with zipfile.ZipFile(z) as f:
        f.extractall(target if not any(n.startswith(target.name + "/") for n in f.namelist()) else z.parent)
    z.unlink()
os.environ["BIORERANK_PACK"] = str(pack)
code = pack / "code"
cm = next(Path("/kaggle/input").rglob("CODE_MANIFEST.json"), None)
if cm:                                       # code mới nhất từ dataset biorerank-code
    dst = Path("/kaggle/tmp/code_ds")
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(cm.parent, dst)
    for z in list(dst.rglob("*.zip")):
        with zipfile.ZipFile(z) as f:
            f.extractall(z.parent if any(n.startswith(z.stem + "/") for n in f.namelist()) else z.with_suffix(""))
        z.unlink()
    code = next(dst.rglob("src")).parent
    print("code:", cm.read_text(), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(code / "requirements-kaggle.txt")], check=False)
sys.path.insert(0, str(code))
if shutil.which("nvidia-smi"):
    subprocess.run(["nvidia-smi", "-L"], check=False)
import importlib
importlib.import_module("src.kaggle_tasks.{task}").main()
'''


def push(task, smoke=False):
    gpu, ksrc, env = TASKS[task]
    env = {**env, "BIORERANK_SMOKE": "1" if smoke else "0"}
    d = KERNELS / task
    d.mkdir(parents=True, exist_ok=True)
    (d / "kernel.py").write_text(KERNEL_PY.format(env=env, task=TASK_MODULE.get(task, task)), encoding="utf-8")
    meta = {
        "id": f"{OWNER}/{slug(task)}", "title": slug(task), "code_file": "kernel.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": True,
        "dataset_sources": [DATASET, CODE_DS], "competition_sources": [],
        "kernel_sources": [f"{OWNER}/{slug(k)}" for k in ksrc],
    }
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    r = kaggle("kernels", "push", "-p", d, *(["--accelerator", "NvidiaTeslaT4"] if gpu else []), capture=True)      # 2×T4
    out = (r.stdout or "") + (r.stderr or "")
    print(out.strip().splitlines()[-1] if out.strip() else "", flush=True)
    if "push error" in out.lower():               # CLI vẫn trả mã 0 khi hết suất chạy đồng thời
        raise SystemExit(out.strip()[-200:])


def status(task):
    r = kaggle("kernels", "status", f"{OWNER}/{slug(task)}", check=False, capture=True)
    out = ((r.stdout or "") + (r.stderr or "")).lower()
    m = re.search(r'status "?([a-z_.]+)"?', out)
    return (m.group(1) if m else out.strip()[-60:]).replace("kernelworkerstatus.", "")


def wait(task, every=60, max_hours=11):
    t0 = time.time()
    while time.time() - t0 < max_hours * 3600:
        s = status(task)
        print(f"[{time.strftime('%H:%M:%S')}] {task}: {s}", flush=True)
        if s in ("complete", "error", "cancelacknowledged", "cancelrequested"):
            return s
        time.sleep(every)
    return "timeout"


def pull(task):
    dst = RESULTS / "kaggle" / task
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for attempt in range(5):                       # mạng chập chờn: thử lại
        r = kaggle("kernels", "output", f"{OWNER}/{slug(task)}", "-p", dst, check=False)
        if r.returncode == 0:
            break
        time.sleep(30 * (attempt + 1))
    else:
        raise SystemExit(f"Không tải được output của {task}")
    print("→", dst, flush=True)
    sync(task)


def sync(task):
    """Chép run TREC từ output Kaggle vào results/runs/<bộ>/<split>/ (nơi duy nhất mà bước đánh giá đọc)."""
    src = RESULTS / "kaggle" / task / "out" / "runs"
    n = 0
    for p in src.rglob("*.trec") if src.exists() else []:
        rel = p.relative_to(src)
        dst = RESULTS / "runs" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(p, dst)
        n += 1
    print(f"đồng bộ {n} run → results/runs/", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["upload", "upload_code", "push", "status", "wait", "pull", "all"])
    ap.add_argument("--task", choices=list(TASKS))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("-m", "--message", default="update")
    a = ap.parse_args()
    if a.cmd == "upload":
        upload(a.message)
    elif a.cmd == "upload_code":
        upload_code(a.message)
    elif a.cmd == "push":
        push(a.task, a.smoke)
    elif a.cmd == "status":
        print(status(a.task))
    elif a.cmd == "wait":
        print(wait(a.task))
    elif a.cmd == "pull":
        pull(a.task)
    elif a.cmd == "all":
        push(a.task, a.smoke)
        time.sleep(30)
        s = wait(a.task)
        pull(a.task)
        print("Kết thúc:", s)
        sys.exit(0 if s == "complete" else 1)
