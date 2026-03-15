# Sentiment Checker

Kurzbeschreibung
- Dieses Repository enthält zwei Docker-Services:
  - ein Trainer-Container in `train/` zur Feinabstimmung eines Hugging Face Modells auf eigenen Daten
  - ein Checker/API-Container in `checker/`, der Texte entgegennimmt und Sentiment vorhersagt

Ziel
- Das Trainierte Modell soll automatisch vom Trainer in ein gemeinsames Verzeichnis geschrieben werden, das vom Checker per `MODEL_PATH` gelesen wird. So kann die API ohne manuelle Kopierschritte das zuletzt trainierte Modell verwenden.

Struktur (wichtige Pfade)
- `train/` — Training-Skripte und `Dockerfile`.
- `train/outputs/finetuned` — Standard-Ausgabepfad für das feinjustierte Modell (lokal oder gemountet).
- `checker/` — FastAPI-Anwendung und `Dockerfile`. Lädt ein lokales Modell, wenn `MODEL_PATH` gesetzt ist.
- `docker-compose.yml` — orchestriert `trainer` und `app` (checker). Der Checker mountet das Trainer-Output-Verzeichnis.

Schnellstart (lokal, mit Docker Compose)
1. Starte das Training (baut das Image und führt Training aus):

```bash
docker compose up --build trainer
```

Der Trainer speichert das Modell standardmäßig nach `./train/outputs/finetuned` auf dem Host (siehe `train/train.py --output-dir`).

2. Starte die API (nachdem das Modell vorhanden ist):

```bash
docker compose up --build app
```

Die Compose-Datei mountet `./train/outputs` in den Checker und setzt `MODEL_PATH=/app/model/finetuned`.

Manuelle Ausführung ohne Compose
- Training (Beispiel):

```bash
# aus dem Projekt-Root
docker build -t sentiment-trainer -f train/Dockerfile ./train
docker run --gpus all --rm -v "${PWD}/data:/data" -v "${PWD}/train/outputs:/outputs" -e HF_TOKEN="$HF_TOKEN" sentiment-trainer \
  python3 train.py --train-csv /data/train.csv --valid-csv /data/valid.csv --output-dir /outputs/finetuned --epochs 3 --save-labels
```

- Checker (Beispiel, nutzt gemountetes Modell):

```bash
docker build -t sentiment-checker -f checker/Dockerfile ./checker
docker run -p 8000:8000 -e MODEL_PATH=/app/model/finetuned -v "${PWD}/train/outputs:/app/model" sentiment-checker
```

Wichtige Umgebungsvariablen
- `HF_TOKEN` — Optional, wenn das Basismodell von Hugging Face gezogen wird (Trainer).
- `MODEL_PATH` — Pfad im Checker-Container zum feinjustierten Modell (z.B. `/app/model/finetuned`).

Wie die API das Modell verwendet
- Die API (`checker/main.py`) prüft beim Start `MODEL_PATH`. Falls ein HF-kompatibles Modell vorhanden ist, wird es mit `transformers` geladen und die API verwendet dieses Modell für Vorhersagen. Fehlt es, fällt die API auf das `germansentiment`-Paket zurück.

Tipps zur Robustheit
- Wenn du möchtest, dass der Checker erst startet, wenn ein Modell fertig ist, kann ein kleines Start-Skript hinzugefügt werden, das auf das Vorhandensein von `MODEL_PATH` wartet (z.B. Polling mit Timeout). Soll ich das für dich anlegen?

Fehlerbehebung
- Prüfe, dass `train/outputs/finetuned` nach dem Training Modell-Dateien (`config.json`, `pytorch_model.bin` bzw. `flax_model.msgpack`, `tokenizer.*`) und `labels.txt` enthält.
- Rechte/Owner: Achte auf Dateirechte beim Mount unter Windows; im Zweifelsfall lokal kopieren und dann den Container starten.

Weiteres
- Es gibt Hilfs-Skripte in `scripts/`:
  - `gen_labels.py` — erzeugt `labels.txt` aus `data/train.csv`.
  - `copy_model.py` — kann Modelle host-seitig verschieben/kopieren.

Trainer Web-UI
- Die Trainer-UI läuft standardmäßig unter `http://localhost:9000` (Trainer-Container expose:9000).
- Über die UI kannst du `train.csv` / `valid.csv` per Upload ersetzen/erweitern und Training starten/stoppen.

Bequeme Host-Skripte
- Es gibt zwei kleine Host-Skripte zum Auslösen des Trainings über die UI (Benötigt `curl`):

```bash
./scripts/ui_start_training.sh 4   # startet Training mit 4 Epochen
./scripts/ui_stop_training.sh     # stoppt laufendes Training
```

Die Skripte rufen die Endpoints der UI (`/train`, `/stop`) auf.

Lizenz & Kontakt
- README ist bewusst kurz gehalten. Sag Bescheid, wenn du eine ausführlichere Dokumentation oder Beispiel-Requests für die API möchtest.
