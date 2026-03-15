from fastapi import FastAPI, File, UploadFile, Form, Request
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import shutil
import os
import subprocess
import threading
from pathlib import Path
import csv

APP = FastAPI()

# Directories inside the trainer container
DATA_DIR = Path('/data')
OUTPUTS = Path('/outputs')
TRAIN_LOG = OUTPUTS / 'train.log'

# Simple in-memory process handle
training_proc = {'proc': None}

# Serve static UI
APP.mount('/static', StaticFiles(directory='static'), name='static')


@APP.get('/')
def index():
  return FileResponse('static/index.html')


@APP.post('/upload')
async def upload(file: UploadFile = File(...), target: str = Form(...)):
  dest = DATA_DIR / target
  os.makedirs(DATA_DIR, exist_ok=True)
  with open(dest, 'wb') as f:
    shutil.copyfileobj(file.file, f)
  return {'status': 'ok', 'saved': str(dest)}


def _stream_proc(proc, logfile):
  try:
    with open(logfile, 'ab') as f:
      for line in proc.stdout:
        f.write(line)
  except Exception:
    pass


@APP.post('/train')
def start_train(epochs: int = Form(3)):
  if training_proc['proc'] is not None and training_proc['proc'].poll() is None:
    return JSONResponse({'status': 'busy'}, status_code=409)

  os.makedirs(OUTPUTS, exist_ok=True)
  cmd = ["python3", "train.py", "--train-csv", "/data/train.csv", "--valid-csv", "/data/valid.csv", "--output-dir", "/outputs/finetuned", "--epochs", str(epochs), "--save-labels"]
  proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
  training_proc['proc'] = proc
  t = threading.Thread(target=_stream_proc, args=(proc, str(TRAIN_LOG)))
  t.daemon = True
  t.start()
  return {'status': 'started', 'pid': proc.pid}


@APP.get('/status')
def status():
  proc = training_proc.get('proc')
  running = False
  pid = None
  if proc is not None:
    pid = proc.pid
    running = proc.poll() is None
  log_tail = ''
  try:
    if TRAIN_LOG.exists():
      with open(TRAIN_LOG, 'rb') as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size-2048))
        log_tail = f.read().decode(errors='ignore')
  except Exception:
    log_tail = ''
  return {'running': running, 'pid': pid, 'log_tail': log_tail}


@APP.post('/stop')
def stop():
  proc = training_proc.get('proc')
  if proc is None or proc.poll() is not None:
    return {'status': 'no-process'}
  try:
    proc.terminate()
    proc.wait(timeout=10)
  except Exception:
    try:
      proc.kill()
    except Exception:
      pass
  training_proc['proc'] = None
  return {'status': 'stopped'}


@APP.post('/clear-log')
def clear_log():
  if TRAIN_LOG.exists():
    with open(TRAIN_LOG, 'w') as f:
      f.write('')
  return {'status': 'cleared'}


@APP.get('/data')
def get_data(file_name: str = 'train.csv'):
  csv_path = DATA_DIR / file_name
  if not csv_path.exists():
    return {'header': [], 'rows': []}
  with open(csv_path, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    header = reader.fieldnames or []
    rows = [row for row in reader]
  return {'header': header, 'rows': rows}


@APP.post('/save')
async def save_data(request: Request, file_name: str = 'train.csv'):
  payload = await request.json()
  rows = payload.get('rows')
  header = payload.get('header')
  if rows is None:
    return JSONResponse({'error': 'no rows'}, status_code=400)
  csv_path = DATA_DIR / file_name
  os.makedirs(DATA_DIR, exist_ok=True)
  # If header not provided, infer from first row
  if not header and len(rows) > 0:
    header = list(rows[0].keys())
  try:
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
      writer = csv.DictWriter(f, fieldnames=header)
      writer.writeheader()
      for r in rows:
        writer.writerow(r)
  except Exception as e:
    return JSONResponse({'error': str(e)}, status_code=500)
  return {'status': 'saved', 'path': str(csv_path)}


@APP.get('/labels')
def get_labels():
  # Look for labels.txt in several likely locations
  candidates = [DATA_DIR / 'labels.txt', Path('labels.txt'), OUTPUTS / 'finetuned' / 'labels.txt']
  for p in candidates:
    try:
      if p.exists():
        with open(p, 'r', encoding='utf-8') as f:
          labels = [l.strip() for l in f if l.strip()]
        return {'labels': labels}
    except Exception:
      continue
  # Fallback
  return {'labels': ['positive', 'negative', 'neutral']}


if __name__ == '__main__':
  import uvicorn
  uvicorn.run(APP, host='0.0.0.0', port=9000)
