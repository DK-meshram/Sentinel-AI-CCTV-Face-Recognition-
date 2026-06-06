# SENTINEL — AI Smart CCTV Surveillance System

A real-time face recognition and surveillance system built as my final year project at Government Polytechnic Sakoli. The system can identify known people, detect unknown intruders, send instant email alerts, and automatically learn new face angles over time.

---

## What it does

- Detects and recognizes faces in real time from a webcam or IP camera
- Tracks each person with a stable ID across frames (doesn't flicker)
- Sends an email alert with a face photo when an unknown person is detected
- Learns new angles of known people automatically over time
- Shows live analytics — who visited, when, how many times
- Works on CPU (no GPU needed), but supports CUDA for faster processing

---

## Screenshots

> Add your screenshots here after running the project

| Live Detection | Dashboard | Alert Email |
|---|---|---|
| ![detection](docs/detection.png) | ![dashboard](docs/dashboard.png) | ![alert](docs/alert.png) |

---

## Tech Stack

- Python 3.10
- InsightFace (buffalo_l model — ArcFace embeddings)
- OpenCV
- Flask + Flask-CORS
- MySQL
- SMTP (Gmail alerts)
- ONNX Runtime

---

## How to run

### 1. Clone the repo

```bash
git clone https://github.com/DK-meshram/sentinel-ai-cctv.git
cd sentinel-ai-cctv
```

### 2. Create virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux / Mac
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up the database

```bash
mysql -u root -p < schema.sql
```

### 5. Configure your settings

```bash
cp .env.example .env
# Open .env and fill in your Gmail and MySQL details
```

### 6. Enroll known faces

```bash
python enroll.py --name "Your Name" --photos path/to/photos/
```

### 7. Start the system

```bash
python app.py
```

Open `http://localhost:5000` in your browser and log in.

---

## Enrolling faces

For best results:
- Use 5–10 photos per person
- Different angles (front, left, right)
- Different lighting (indoor, outdoor)
- No sunglasses or heavy filters
- Face should be clearly visible, not blurry

---

## Project Structure

```
sentinel-ai-cctv/
├── app.py                 # Main application
├── enroll.py              # Face enrollment script
├── schema.sql             # Database schema
├── requirements.txt       # Dependencies
├── .env.example           # Config template
├── static/
│   └── captures/          # Saved unknown face images
├── templates/             # HTML templates
└── docs/                  # Screenshots for README
```

---

## How face recognition works

1. Camera captures a frame
2. InsightFace detects all faces in the frame
3. Each face is converted to a 512-number vector (embedding)
4. That vector is compared against stored embeddings of known people
5. If the match is close enough — person is identified
6. If no match — flagged as unknown, alert sent
7. System tracks each person with an ID so the label stays stable

The auto-learning feature quietly saves new embeddings when a known person is seen with high confidence — so recognition improves over time without needing to manually re-enroll.

---

## Configuration

All settings are in the `CONFIG` block at the top of `app.py`:

| Setting | Default | What it does |
|---|---|---|
| `SIMILARITY_THR` | 0.40 | How strict matching is (lower = stricter) |
| `AUTO_LEARN_CONF` | 85.0 | Confidence % needed to auto-learn |
| `FACE_SIZE_MIN` | 50 | Ignore faces smaller than this (px) |
| `UNKNOWN_COOLDOWN` | 15 | Seconds between unknown alerts |
| `TARGET_PROCESS_FPS` | 15 | Target FPS for face processing |

---

## Using an IP camera

Replace this line in `app.py`:

```python
cap = cv2.VideoCapture(0)
```

With your camera's RTSP URL:

```python
cap = cv2.VideoCapture("rtsp://username:password@192.168.1.x:554/stream")
```

---

## GPU support

The system runs fine on CPU. For faster processing with an NVIDIA GPU:

```bash
pip install -r requirements-gpu.txt
```

Then in `app.py`, change:
```python
providers=["CPUExecutionProvider"]
```
to:
```python
providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
```

---

## Common issues

**Everyone showing as Unknown**
- Make sure you've run `enroll.py` first
- Try increasing `SIMILARITY_THR` to 0.45
- Use clearer enrollment photos

**Camera not opening**
- Check if another app is using the camera
- Try changing `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)`

**Email alerts not sending**
- Use a Gmail App Password, not your main password
- Generate one at: myaccount.google.com/apppasswords

**Model download slow on first run**
- InsightFace downloads `buffalo_l` (~200MB) automatically once
- After that it's cached locally

---

## Future plans

- [ ] React frontend dashboard
- [ ] Multi-camera support
- [ ] Telegram bot alerts
- [ ] Anti-spoofing (liveness detection)
- [ ] Mobile app notifications
- [ ] Docker setup

---

## About

Built by **Dinesh Meshram** as a Final Year Major Project at **Government Polytechnic Sakoli**.

- GitHub: [@DK-meshram](https://github.com/DK-meshram)
- Email: codexh.dinesh3005@gmail.com

---

## License

MIT License — free to use, modify and share. See [LICENSE](LICENSE) for details.
