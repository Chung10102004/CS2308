# Sinh tự động bởi scripts/kaggle_job.py — đừng sửa tay.
import os, sys, shutil, subprocess, zipfile
from pathlib import Path
os.environ.update({'CE_EXTRA': '1', 'CE_E2': '0', 'CE_T5_KEEP': '1', 'CE_PARALLEL': 'biobert_cased,bge_large|monot5_base', 'CE_JOBS_biobert_cased': 'trec-covid,scifact,nfcorpus,bioasq,ohsumed,trec-ct,nq,scidocs,fiqa,trec-covid:Q-auto,trec-covid:Q-cov,trec-covid:Q-autocov,trec-covid:Q-kw', 'CE_JOBS_bge_large': 'bioasq,ohsumed,trec-ct,nq,scidocs,fiqa', 'CE_JOBS_monot5_base': 'trec-covid,scifact,nfcorpus,bioasq,ohsumed,trec-ct,nq,scidocs,fiqa', 'BIORERANK_SMOKE': '0'})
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
importlib.import_module("src.kaggle_tasks.crossenc").main()
