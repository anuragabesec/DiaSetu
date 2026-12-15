import json
from pathlib import Path

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# DiaSetu experiments, version 3 (Kaggle)

**Settings (right panel / Settings menu):** Accelerator = *GPU T4 x2*, Internet = *On*, Input = the `diasetu-kit` dataset (latest version).

**How to run:** click **Save Version → Save & Run All (Commit)**. The run works in the background for up to about 11 hours and
saves its progress in the notebook output.

**If it does not finish in one go:** open the notebook again, use **Add Input → Your Work → this notebook** to attach the output of the
previous version, and click **Save & Run All** again. Cell 2 copies the earlier progress and the run continues where it stopped.
When everything is done, `DiaSetu_results.zip` appears in the output.
""")
code("""
# 1. Copy the kit and install packages
import os, glob, shutil, subprocess, sys, time, json
START = time.time()
BUDGET_H = 11.0          # Kaggle stops a session after 12 hours; keep a safety margin
cands = [p for p in glob.glob('/kaggle/input/**/diasetu/run.py', recursive=True) if '/outputs/' not in p]
cands = [p for p in cands if not glob.glob(os.path.join(os.path.dirname(os.path.dirname(p)), 'outputs'))] or cands
assert cands, 'Attach the diasetu-kit dataset (Add Input > Your Datasets)'
src = os.path.dirname(os.path.dirname(sorted(cands)[0]))
WORK = '/kaggle/working/kit'
if os.path.exists(os.path.join(WORK, 'diasetu')):
    shutil.rmtree(os.path.join(WORK, 'diasetu'))
shutil.copytree(src, WORK, dirs_exist_ok=True, ignore=shutil.ignore_patterns('outputs'))
os.chdir(WORK)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], check=True)
import torch
N_GPU = torch.cuda.device_count()
print('kit from', src, '| GPUs:', N_GPU)
""")
code("""
# 2. Resume: copy progress from a previous run if its output is attached
prev = [p for p in glob.glob('/kaggle/input/**/outputs/main/runs.jsonl', recursive=True)]
os.makedirs('outputs/main', exist_ok=True)
if prev:
    d = os.path.dirname(sorted(prev, key=os.path.getsize)[-1])
    for f in os.listdir(d):
        shutil.copy2(os.path.join(d, f), os.path.join('outputs/main', f))
    print('resumed from', d, '| runs so far:', sum(1 for _ in open('outputs/main/runs.jsonl')))
else:
    print('fresh start')
""")
code("""
# 3. Start Ollama with Qwen2.5-7B and an 8192-token context window
subprocess.run('apt-get update -qq && apt-get install -y -qq zstd', shell=True)
subprocess.run('curl -fsSL https://ollama.com/install.sh | sh', shell=True, check=True)
env = dict(os.environ, OLLAMA_NUM_PARALLEL='8', OLLAMA_CONTEXT_LENGTH='8192', CUDA_VISIBLE_DEVICES='0')
os.environ.update(OLLAMA_NUM_PARALLEL='8', OLLAMA_GPU='0')
srv = subprocess.Popen(['ollama', 'serve'], env=env, stdout=open('/kaggle/working/ollama.log', 'w'),
                       stderr=subprocess.STDOUT, start_new_session=True)
time.sleep(15)
subprocess.run(['ollama', 'pull', 'qwen2.5:7b-instruct'], check=True)
open('Modelfile', 'w').write('FROM qwen2.5:7b-instruct\\nPARAMETER num_ctx 8192\\n')
subprocess.run(['ollama', 'create', 'qwen2.5-7b-8k', '-f', 'Modelfile'], check=True)
import urllib.request
r = urllib.request.urlopen('http://localhost:11434/v1/models', timeout=30).read().decode()
assert 'qwen2.5-7b-8k' in r, r
print('LLM server ready')
""")
code("""
# 4. Configure
cfg = json.load(open('config.json'))
cfg['llm'].update(base_url='http://localhost:11434/v1', model='qwen2.5-7b-8k', concurrency=8)
cfg['models']['device'] = 'cuda:1' if N_GPU > 1 else 'cuda:0'
cfg['out_dir'] = os.path.join(WORK, 'outputs')
json.dump(cfg, open('config.json', 'w'), indent=1)
print(cfg['llm'], cfg['models']['device'], cfg['data'])
""")
code("""
# 5. Run all stages within the time budget (progress is saved continuously)
def hours_left():
    return BUDGET_H - (time.time() - START) / 3600

def stage(name):
    h = hours_left() - 0.3
    if h < 0.25:
        print('no time left for', name); return False
    print(f'=== {name} (budget {h:.1f} h) ===', flush=True)
    rc = subprocess.run([sys.executable, '-m', 'diasetu.run', '--stage', name, '--hours', f'{h:.2f}']).returncode
    tail = open('outputs/main/log.txt').read().splitlines()[-15:]
    if rc != 0:
        print(f'stage {name} stopped with an error (exit code {rc})')
    return rc == 0 and not any('INCOMPLETE' in l for l in tail)

ok = stage('systems') and stage('eval')
if ok:
    if os.path.exists('outputs/main/latency.json'):
        print('latency already measured in an earlier run; writing the report')
        subprocess.run([sys.executable, '-m', 'diasetu.run', '--stage', 'report'])
    else:
        stage('latency')
    if os.path.exists('outputs/main/summary.md'):
        print(open('outputs/main/summary.md').read())
else:
    print('NOT FINISHED YET: attach this notebook output as input and run Save & Run All again.')
""")
code("""
# 6. Package the results
import zipfile
out = 'outputs/main'
keep = ['results.json', 'summary.md', 'tables_rows.tex', 'latency.json', 'testset.jsonl', 'pilot_ids.txt', 'runs.jsonl',
        'per_answer.jsonl', 'config_used.json', 'log.txt']
with zipfile.ZipFile('/kaggle/working/DiaSetu_results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for k in keep:
        p = os.path.join(out, k)
        if os.path.exists(p):
            z.write(p, k)
print('DiaSetu_results.zip written (complete results only if summary.md was printed above)')
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
p = Path(__file__).resolve().parents[1] / "DiaSetu_experiments_v3.ipynb"
p.write_text(json.dumps(nb, indent=1))
print(p)
