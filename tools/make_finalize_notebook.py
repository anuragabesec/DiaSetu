import json
from pathlib import Path
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})
md("""
# DiaSetu: final step (about 30-45 minutes)
All answers are generated and scored. This notebook only computes the last metrics
(cross-lingual consistency, LaBSE, BERTScore) and writes the results tables.
**Inputs:** the `Diasetu` dataset (latest version) and the notebook `notebookda346e2c47`.
**Accelerator:** GPU T4 x2. Then **Save Version > Save & Run All (Commit)**.
""")
code("""
import os, glob, shutil, subprocess, sys, json, zipfile
cands = [p for p in glob.glob('/kaggle/input/**/diasetu/run.py', recursive=True)]
cands = [p for p in cands if not glob.glob(os.path.join(os.path.dirname(os.path.dirname(p)), 'outputs'))]
assert cands, 'Attach the Diasetu dataset'
src = os.path.dirname(os.path.dirname(sorted(cands)[0]))
WORK = '/kaggle/working/kit'
shutil.copytree(src, WORK, dirs_exist_ok=True)
os.chdir(WORK)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], check=True)
prev = glob.glob('/kaggle/input/**/outputs/main/per_answer.jsonl', recursive=True)
assert prev, 'Attach the notebook notebookda346e2c47 as input'
d = os.path.dirname(sorted(prev, key=os.path.getsize)[-1])
os.makedirs('outputs/main', exist_ok=True)
for f in os.listdir(d):
    shutil.copy2(os.path.join(d, f), os.path.join('outputs/main', f))
print('copied from', d, '| scored answers:', sum(1 for _ in open('outputs/main/per_answer.jsonl')))
""")
code("""
import torch
cfg = json.load(open('config.json'))
cfg['models']['device'] = 'cuda:0'
cfg['out_dir'] = os.path.join(WORK, 'outputs')
json.dump(cfg, open('config.json', 'w'), indent=1)
r = subprocess.run([sys.executable, '-m', 'diasetu.run', '--stage', 'eval'])
print('exit code', r.returncode)
print(open('outputs/main/summary.md').read())
""")
code("""
out = 'outputs/main'
with zipfile.ZipFile('/kaggle/working/DiaSetu_final_results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for k in ['results.json', 'summary.md', 'tables_rows.tex', 'latency.json', 'log.txt', 'config_used.json']:
        if os.path.exists(os.path.join(out, k)):
            z.write(os.path.join(out, k), k)
print('DiaSetu_final_results.zip written')
""")
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}, "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}
p = Path(__file__).resolve().parents[1] / "DiaSetu_finalize.ipynb"
p.write_text(json.dumps(nb, indent=1)); print(p)
