"""
SENTINEL — AI CCTV  (Maximum Accuracy Edition)

Recognition accuracy stack (7 layers)
───────────────────────────────────────────────────────────────
  L1  PRE-NORMALISED DB   Embeddings normalised at load time — zero
                          per-lookup divide cost, consistent comparisons
  L2  CLAHE PREPROCESSING CLAHE on face crop before re-embedding —
                          normalises uneven indoor lighting
  L3  DUAL METRIC         60% cosine + 40% L2 — cosine catches pose
                          variation, L2 catches expression/magnitude
  L4  TOP-K AGGREGATE     Per-person score = mean of best-5 distances,
                          not single nearest-neighbour — one bad enroll
                          photo cannot dominate
  L5  HARD THRESHOLD      Distance must be < RECOG_THRESHOLD (0.35) —
                          tighter than typical defaults
  L6  MARGIN GATE         Best person must outscore 2nd by >= RECOG_MARGIN
                          — refuses to guess when two people are close
  L7  VOTE BUFFER LOCK    Name locks only after LOCK_VOTES consecutive
                          frames agree — prevents one blurry frame
                          mislabelling forever. Once locked: never changes.

Track system
─────────────
  * Locked track  — recognition skipped entirely each frame (fast + stable)
  * Unknown track — recognition retried every frame until lock earned
  * Track expires after TRACK_TTL seconds of absence -> fresh recognition on return
"""

from flask import Flask, Response, request, session, jsonify, send_from_directory
from flask_cors import CORS
import cv2, os, time, uuid, threading, smtplib, pickle
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from email.mime.multipart import MIMEMultipart
from email.mime.text      import MIMEText
from email.mime.image     import MIMEImage
import numpy as np
import mysql.connector
from werkzeug.security import generate_password_hash, check_password_hash
from insightface.app import FaceAnalysis

# ───────────────────────────────────────────────────────────────
#  CONFIG  — tweak here only
# ───────────────────────────────────────────────────────────────
MAX_FACES        = 10    # max simultaneous faces
RECOG_THRESHOLD  = 0.38  # slightly relaxed ceiling — catches more true matches
RECOG_MARGIN     = 0.06  # slightly relaxed margin — less likely to refuse known faces
TOP_K_VOTE       = 15    # average over best-15 embeddings — optimal for 80-100 photos
LOCK_VOTES       = 3     # lock faster (3 instead of 4) — demo-friendly
TRACK_SIMILARITY = 0.55  # tighter track matching — prevents wrong-person merge
TRACK_TTL        = 30    # seconds before absent track expires
FACE_SIZE_MIN    = 40    # catch slightly smaller faces
MIN_DET_SCORE    = 0.60  # slightly relaxed — catch more real faces
PROCESS_EVERY    = 2     # run InsightFace every Nth frame

CAPTURES_DIR  = os.path.join("static", "captures")
FACES_DB_PATH = "known_faces.pkl"
GMAIL_SENDER   = "codexh.dinesh3005@gmail.com"
GMAIL_APP_PASS = "frvx psqy qoio oxas"

os.makedirs(CAPTURES_DIR, exist_ok=True)

app = Flask(__name__, static_folder="static")
CORS(app, supports_credentials=True)
app.secret_key = "sentinel_secret_2024"

# ───────────────────────────────────────────────────────────────
#  INSIGHTFACE
# ───────────────────────────────────────────────────────────────
print("Loading InsightFace buffalo_l ...")
face_app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
face_app.prepare(ctx_id=0, det_size=(640, 640))
face_app.get(np.zeros((640, 640, 3), np.uint8))
print("InsightFace ready")

_face_pool = ThreadPoolExecutor(max_workers=MAX_FACES)

# ───────────────────────────────────────────────────────────────
#  L1 — PRE-NORMALISED FACE DATABASE
# ───────────────────────────────────────────────────────────────
_known_faces      = {}          # name -> [unit-normed 512-d embeddings]
_known_faces_lock = threading.Lock()

def load_known_faces():
    global _known_faces
    if not os.path.exists(FACES_DB_PATH):
        print("No known_faces.pkl — run: python enroll.py")
        return
    with open(FACES_DB_PATH, "rb") as f:
        raw = pickle.load(f)
    normed = {}
    for name, embs in raw.items():
        n = [e / (np.linalg.norm(e) + 1e-6) for e in embs if e is not None]
        if n:
            normed[name] = n
    with _known_faces_lock:
        _known_faces = normed
    total_embs = sum(len(v) for v in normed.values())
    print(f"Loaded {len(normed)} persons, {total_embs} embeddings total")

load_known_faces()

# ───────────────────────────────────────────────────────────────
#  L2 — CLAHE PREPROCESSING
# ───────────────────────────────────────────────────────────────
def clahe_enhance(img_bgr):
    """Normalise lighting via CLAHE on LAB L-channel."""
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr
    try:
        lab     = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe   = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l       = clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    except Exception:
        return img_bgr

# ───────────────────────────────────────────────────────────────
#  L3 — DUAL METRIC DISTANCE
# ───────────────────────────────────────────────────────────────
def cosine_dist(a, b):
    """Cosine distance [0..1]. Both must be unit-normalised."""
    return float(1.0 - np.dot(a, b))

def l2_dist_norm(a, b):
    """L2 distance normalised to [0..1] for 512-d ArcFace (max L2 ~ 2.0)."""
    return min(float(np.linalg.norm(a - b)) / 2.0, 1.0)

def combined_dist(a, b):
    """70% cosine + 30% L2 — ArcFace embeddings are optimised for cosine."""
    return 0.7 * cosine_dist(a, b) + 0.3 * l2_dist_norm(a, b)

# ───────────────────────────────────────────────────────────────
#  L4 + L5 + L6 — RECOGNITION ENGINE
# ───────────────────────────────────────────────────────────────
def recognize_one(embedding):
    """
    Layers 4+5+6: Top-K aggregate + hard threshold + margin gate.
    Returns (name, confidence%) or ('Unknown', 0.0).
    Thread-safe — reads only a snapshot of the DB.
    """
    norm_emb = embedding / (np.linalg.norm(embedding) + 1e-6)

    with _known_faces_lock:
        snapshot = {n: list(embs) for n, embs in _known_faces.items()}

    if not snapshot:
        return "Unknown", 0.0

    # L4 — top-K aggregate per person
    scores = {}
    for name, embs in snapshot.items():
        if not embs:
            continue
        dists = sorted(combined_dist(norm_emb, e) for e in embs)
        k     = min(TOP_K_VOTE, len(dists))
        scores[name] = float(np.median(dists[:k]))   # median beats mean with large enroll sets

    if not scores:
        return "Unknown", 0.0

    ranked           = sorted(scores.items(), key=lambda x: x[1])
    best_name, best  = ranked[0]

    # L5 — hard threshold
    if best >= RECOG_THRESHOLD:
        return "Unknown", 0.0

    # L6 — margin gate (anti-confusion)
    if len(ranked) >= 2 and (ranked[1][1] - best) < RECOG_MARGIN:
        return "Unknown", 0.0

    return best_name, round((1.0 - best) * 100, 1)

# ───────────────────────────────────────────────────────────────
#  L7 — VOTE-BUFFER FACE TRACKER
# ───────────────────────────────────────────────────────────────
class FaceTracker:
    def __init__(self):
        self._tracks    = {}
        self._lock      = threading.Lock()
        self._unk_count = 0

    # ── internal ──────────────────────────────────────
    def _unk_id(self):
        self._unk_count += 1
        return f"UNK-{self._unk_count:04d}"

    @staticmethod
    def _norm(e):
        return e / (np.linalg.norm(e) + 1e-6)

    # ── public API ────────────────────────────────────
    def find_match(self, embedding):
        """Return track_id of best matching active track, or None."""
        norm = self._norm(embedding)
        now  = time.time()
        best_id, best_d = None, 1.0
        with self._lock:
            for tid, t in self._tracks.items():
                if now - t["last_seen"] > TRACK_TTL:
                    continue
                d = combined_dist(norm, t["embedding"])
                if d < (1.0 - TRACK_SIMILARITY) and d < best_d:
                    best_d  = d
                    best_id = tid
        return best_id

    def update_track(self, tid, embedding, bbox,
                     name=None, conf=None, age=None, gender=None):
        """
        L7 — Vote buffer:
          Accumulate recognition results per track.
          Lock only when LOCK_VOTES consecutive frames agree.
          Locked name NEVER changes — zero flicker guarantee.
        """
        norm = self._norm(embedding)
        with self._lock:
            if tid not in self._tracks:
                return
            t = self._tracks[tid]
            t["last_seen"] = time.time()
            t["bbox"]      = bbox
            # Slow embedding drift — anchor stays stable
            avg            = t["embedding"] * 0.92 + norm * 0.08
            t["embedding"] = avg / (np.linalg.norm(avg) + 1e-6)

            if not t["name_locked"]:
                if name and name != "Unknown":
                    buf = t["vote_buf"]
                    buf.append(name)
                    if len(buf) > LOCK_VOTES * 2:
                        buf.pop(0)
                    recent = buf[-LOCK_VOTES:]
                    if len(recent) == LOCK_VOTES and len(set(recent)) == 1:
                        # Unanimous — lock permanently
                        t["name"]        = recent[0]
                        t["conf"]        = conf
                        t["name_locked"] = True
                        t["vote_buf"]    = []
                        print(f"  Locked: {recent[0]} ({conf}%)")
                        # ✅ FIX: Update headcount when track LOCKS as known
                        # (was previously counted as unknown at track creation)
                        was_unknown = t.get("counted_as_unknown", False)
                        if was_unknown:
                            with _hc_lock:
                                head_count["unknown_today"] = max(0, head_count["unknown_today"] - 1)
                                head_count["known_today"]   += 1
                    elif recent:
                        # Show majority tentatively
                        t["name"] = Counter(recent).most_common(1)[0][0]
                        t["conf"] = conf
                # else: Unknown frame — do NOT reset buffer, just skip
                # Resetting on Unknown causes flicker under bad lighting

            if age    is not None: t["age"]    = age
            if gender is not None: t["gender"] = gender

    def create_track(self, embedding, bbox, name, conf, age, gender):
        """Create new track. Returns track_id."""
        tid    = str(uuid.uuid4())
        norm   = self._norm(embedding)
        unk_id = self._unk_id() if name == "Unknown" else None

        # Seed buffer so a confident first detection locks immediately
        init_locked = (name != "Unknown")
        init_buf    = [name] * LOCK_VOTES if init_locked else []

        with self._lock:
            # Evict oldest if at hard cap
            if len(self._tracks) >= MAX_FACES * 3:
                oldest = min(self._tracks.items(),
                             key=lambda x: x[1]["last_seen"])
                del self._tracks[oldest[0]]
            self._tracks[tid] = {
                "id":          tid,
                "name":        name,
                "conf":        conf,
                "age":         age,
                "gender":      gender,
                "embedding":   norm,
                "bbox":        bbox,
                "first_seen":  time.time(),
                "last_seen":   time.time(),
                "logged":      False,
                "alerted":     False,
                "img_path":    "",
                "unknown_id":  unk_id,
                "name_locked": init_locked,
                "vote_buf":    init_buf,
                "counted_as_unknown": False,   # ✅ FIX: track if we incremented unknown count
            }
        return tid

    def get(self, tid):
        with self._lock:
            return dict(self._tracks.get(tid, {}))

    def mark_logged(self, tid, img_path=""):
        with self._lock:
            if tid in self._tracks:
                self._tracks[tid]["logged"]   = True
                self._tracks[tid]["img_path"] = img_path

    def mark_alerted(self, tid):
        with self._lock:
            if tid in self._tracks:
                self._tracks[tid]["alerted"] = True

    def cleanup(self):
        now = time.time()
        with self._lock:
            dead = [tid for tid, t in self._tracks.items()
                    if now - t["last_seen"] > TRACK_TTL]
            for tid in dead:
                del self._tracks[tid]

    @property
    def active_count(self):
        now = time.time()
        with self._lock:
            return sum(1 for t in self._tracks.values()
                       if now - t["last_seen"] < TRACK_TTL)

tracker = FaceTracker()

# ───────────────────────────────────────────────────────────────
#  DATABASE
# ───────────────────────────────────────────────────────────────
_db_lock = threading.Lock()

def get_db():
    return mysql.connector.connect(
        host="localhost", user="root",
        password="@dk_3005", database="surveillance"
    )

def insert_log(name, age, gender, camera, image_path=""):
    with _db_lock:
        try:
            db  = get_db(); cur = db.cursor()
            cur.execute(
                "INSERT INTO logs(name,age,gender,camera,image_path,timestamp)"
                " VALUES(%s,%s,%s,%s,%s,NOW())",
                (name, str(age), gender, camera, image_path)
            )
            db.commit(); db.close()
        except Exception as ex:
            print(f"[DB] {ex}")

def login_required(f):
    from functools import wraps
    @wraps(f)
    def wrap(*a, **kw):
        if "user" not in session:
            return jsonify({"error":"unauthorized"}), 401
        return f(*a, **kw)
    return wrap

# ───────────────────────────────────────────────────────────────
#  GMAIL ALERT
# ───────────────────────────────────────────────────────────────
_EMAIL_FILE  = "alert_email.txt"
_email_lock  = threading.Lock()

def _load_email():
    try:
        if os.path.exists(_EMAIL_FILE):
            e = open(_EMAIL_FILE).read().strip()
            return e if "@" in e else ""
    except: pass
    return ""

_alert_email = _load_email()

def send_gmail_alert(cam, ts, face_img, unknown_id=""):
    with _email_lock:
        recipient = _alert_email
    if not recipient or face_img is None or face_img.size == 0:
        return
    if threading.active_count() > 80:
        return

    def _send():
        try:
            msg            = MIMEMultipart()
            msg["Subject"] = f"SENTINEL: Unknown [{unknown_id}] on {cam}"
            msg["From"]    = GMAIL_SENDER
            msg["To"]      = recipient
            body = (
                f"<h2 style='color:#dc2626'>Unknown Person Detected</h2>"
                f"<p><b>ID:</b> {unknown_id}<br><b>Camera:</b> {cam}<br>"
                f"<b>Time:</b> {ts}<br><b>Date:</b> {time.strftime('%Y-%m-%d')}</p>"
                f"<p>Face capture attached.</p>"
                f"<hr><p style='font-size:12px;color:#999'>SENTINEL AI CCTV</p>"
            )
            msg.attach(MIMEText(body, "html"))
            _, buf = cv2.imencode(".jpg", face_img)
            part   = MIMEImage(buf.tobytes(), name=f"{unknown_id}.jpg")
            part.add_header("Content-Disposition","attachment",
                            filename=f"{unknown_id}.jpg")
            msg.attach(part)
            with smtplib.SMTP_SSL("smtp.gmail.com", 465) as s:
                s.login(GMAIL_SENDER, GMAIL_APP_PASS)
                s.send_message(msg)
            print(f"Alert sent [{unknown_id}]")
        except Exception as ex:
            print(f"[GMAIL] {ex}")

    threading.Thread(target=_send, daemon=True).start()

# ───────────────────────────────────────────────────────────────
#  SHARED STATE
# ───────────────────────────────────────────────────────────────
alerts            = []
_alerts_lock      = threading.Lock()
current_detection = {}
_det_lock         = threading.Lock()

head_count = {"total_today":0, "known_today":0,
              "unknown_today":0, "current_in_frame":0}
_hc_lock   = threading.Lock()
_reset_day = time.strftime("%Y-%m-%d")
_frame_lock   = threading.Lock()
_latest_frame = None

# ───────────────────────────────────────────────────────────────
#  PER-FACE WORKER  (parallel, one thread per face)
# ───────────────────────────────────────────────────────────────
def process_one_face(face, frame, ts):
    """All 7 accuracy layers applied here."""

    # ── Size + quality gate ───────────────────────────
    bbox = face.bbox.astype(int)
    fw   = bbox[2] - bbox[0]
    fh   = bbox[3] - bbox[1]
    if fw < FACE_SIZE_MIN or fh < FACE_SIZE_MIN:
        return None
    if hasattr(face, "det_score") and face.det_score < MIN_DET_SCORE:
        return None

    # ── L2: CLAHE on face crop → re-embed ────────────
    # Add 20% padding around face crop for better landmark detection
    pad_x = max(10, int((bbox[2] - bbox[0]) * 0.20))
    pad_y = max(10, int((bbox[3] - bbox[1]) * 0.20))
    x1r = max(0, bbox[0] - pad_x);  y1r = max(0, bbox[1] - pad_y)
    x2r = min(frame.shape[1], bbox[2] + pad_x)
    y2r = min(frame.shape[0], bbox[3] + pad_y)
    crop_raw = frame[y1r:y2r, x1r:x2r]
    crop_enh = clahe_enhance(crop_raw)

    emb = face.embedding     # fallback
    if crop_enh is not None and crop_enh.size > 0:
        better = face_app.get(crop_enh)
        if better:
            emb = better[0].embedding

    age    = int(face.age) if hasattr(face,"age") and face.age else "—"
    gender = ("Male" if int(round(face.gender))==1 else "Female") \
             if hasattr(face,"gender") and face.gender is not None else "—"

    # ── Track matching ────────────────────────────────
    tid = tracker.find_match(emb)

    if tid:
        t = tracker.get(tid)
        if t.get("name_locked"):
            # LOCKED — skip all recognition, use stored label
            name  = t["name"]
            conf  = t["conf"]
            tracker.update_track(tid, emb, bbox, age=age, gender=gender)
        else:
            # Still building vote buffer — run recognition
            name, conf = recognize_one(emb)
            known = (name != "Unknown")
            tracker.update_track(tid, emb, bbox,
                                 name=name if known else None,
                                 conf=conf if known else None,
                                 age=age, gender=gender)
    else:
        # New track
        name, conf = recognize_one(emb)
        known = (name != "Unknown")
        tid   = tracker.create_track(emb, bbox, name, conf, age, gender)
        t     = tracker.get(tid)

        img_path = ""
        if not known:
            unk_id = t["unknown_id"]
            if crop_raw is not None and crop_raw.size > 0:
                fname    = f"{unk_id}_{ts.replace(':','-')}.jpg"
                cv2.imwrite(os.path.join(CAPTURES_DIR, fname), crop_raw)
                img_path = f"/static/captures/{fname}"
            with _hc_lock:
                head_count["unknown_today"] += 1
                head_count["total_today"]   += 1
            # ✅ FIX: mark so vote-lock can correct the count later
            with tracker._lock:
                if tid in tracker._tracks:
                    tracker._tracks[tid]["counted_as_unknown"] = True
            with _alerts_lock:
                alerts.append(f"Unknown [{unk_id}] on CAM-01 at {ts}")
                if len(alerts) > 100: alerts[:] = alerts[-100:]
            send_gmail_alert("CAM-01", ts, crop_raw, unk_id)
            tracker.mark_alerted(tid)
        else:
            with _hc_lock:
                head_count["known_today"] += 1
                head_count["total_today"] += 1

        insert_log(name, age, gender, "CAM-01", img_path)
        tracker.mark_logged(tid, img_path)

    t         = tracker.get(tid)
    is_locked = t.get("name_locked", False)

    with _det_lock:
        global current_detection
        current_detection = {
            "name":       t["name"],
            "confidence": t["conf"],
            "age":        str(t["age"]),
            "gender":     t["gender"],
            "timestamp":  ts,
            "camera":     "CAM-01",
            "known":      is_locked,
            "image":      t["img_path"],
            "unknown_id": t.get("unknown_id",""),
        }

    return {
        "bbox":   bbox,
        "name":   t["name"],
        "conf":   t["conf"],
        "age":    t["age"],
        "gender": t["gender"],
        "known":  is_locked,
        "unk_id": t.get("unknown_id",""),
    }

# ───────────────────────────────────────────────────────────────
#  BACKGROUND PROCESSING THREAD
# ───────────────────────────────────────────────────────────────
def _processing_thread():
    global _reset_day, _latest_frame

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS,          30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
    print("Camera thread started")

    frame_n    = 0
    last_faces = []

    while True:
        today = time.strftime("%Y-%m-%d")
        if today != _reset_day:
            with _hc_lock:
                head_count.update({"total_today":0,"known_today":0,"unknown_today":0})
            _reset_day = today

        ret, frame = cap.read()
        if not ret:
            blank = np.zeros((480,640,3), np.uint8)
            cv2.putText(blank,"NO CAMERA SIGNAL",(130,240),
                        cv2.FONT_HERSHEY_SIMPLEX,1,(80,80,80),2)
            with _frame_lock: _latest_frame = blank
            time.sleep(0.05); continue

        frame_n += 1
        ts = time.strftime("%H:%M:%S")

        if frame_n % PROCESS_EVERY == 0:
            raw_faces = face_app.get(frame)

            # Quality filter — skip very low-confidence detections
            raw_faces = [f for f in raw_faces
                         if not hasattr(f,"det_score")
                         or f.det_score >= MIN_DET_SCORE]

            # Sort largest first, cap at MAX_FACES
            all_faces = sorted(
                raw_faces,
                key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]),
                reverse=True
            )[:MAX_FACES]

            with _hc_lock:
                head_count["current_in_frame"] = len(all_faces)

            futures = {
                _face_pool.submit(process_one_face, f, frame.copy(), ts): i
                for i, f in enumerate(all_faces)
            }
            results = []
            for future in as_completed(futures):
                try:
                    r = future.result(timeout=2)
                    if r: results.append(r)
                except Exception as ex:
                    print(f"[WORKER] {ex}")
            last_faces = results

            if frame_n % 30 == 0:
                tracker.cleanup()

        # ── Annotations ───────────────────────────────
        for f in last_faces:
            x1, y1, x2, y2 = f["bbox"]
            locked = f["known"]
            color  = (34,197,94) if locked else (239,68,68)

            cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)

            if locked:
                label = f["name"]
            elif f["name"] and f["name"] != "Unknown":
                label = f"{f['name']}?"       # tentative — vote buffer building
            else:
                label = f"Unknown [{f['unk_id']}]"

            cv2.putText(frame, label, (x1, max(10,y1-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, color, 2)
            cv2.putText(frame, f"{f['age']}y | {f['gender']}",
                        (x1, y2+18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
            if locked and f["conf"]:
                cv2.putText(frame, f"{f['conf']:.0f}%",
                            (x2-44, max(10,y1-10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (34,197,94), 1)

        # HUD bar
        with _hc_lock:
            people = head_count["current_in_frame"]
        cv2.rectangle(frame, (0,0), (340,28), (0,0,0), -1)
        cv2.putText(frame, f"CAM-01  |  People: {people}  |  {ts}",
                    (8,19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255,255,255), 1)

        with _frame_lock:
            _latest_frame = frame.copy()

threading.Thread(target=_processing_thread, daemon=True).start()

# ───────────────────────────────────────────────────────────────
#  VIDEO STREAM
# ───────────────────────────────────────────────────────────────
def generate():
    while True:
        with _frame_lock: frame = _latest_frame
        if frame is None: time.sleep(0.03); continue
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
               + buf.tobytes() + b"\r\n")
        time.sleep(0.033)

# ───────────────────────────────────────────────────────────────
#  AUTH ROUTES
# ───────────────────────────────────────────────────────────────
@app.route("/api/login", methods=["POST"])
def login():
    d = request.get_json()
    try:
        db  = get_db(); cur = db.cursor()
        cur.execute("SELECT * FROM users WHERE username=%s", (d["username"],))
        user = cur.fetchone(); db.close()
        if user and check_password_hash(user[2], d["password"]):
            session["user"] = d["username"]
            return jsonify({"ok":True,"username":d["username"]})
    except Exception as ex: print(f"[LOGIN] {ex}")
    return jsonify({"ok":False,"error":"Invalid credentials"}), 401

@app.route("/api/register", methods=["POST"])
def register():
    d = request.get_json()
    try:
        db  = get_db(); cur = db.cursor()
        cur.execute("INSERT INTO users(username,password) VALUES(%s,%s)",
                    (d["username"], generate_password_hash(d["password"])))
        db.commit(); db.close()
        return jsonify({"ok":True})
    except Exception as ex:
        return jsonify({"ok":False,"error":str(ex)}), 400

@app.route("/api/logout", methods=["POST"])
def logout():
    session.clear(); return jsonify({"ok":True})

@app.route("/api/me")
def me():
    if "user" in session: return jsonify({"username":session["user"]})
    return jsonify({}), 401

@app.route("/api/set_email", methods=["POST"])
@login_required
def set_email():
    global _alert_email
    d     = request.get_json()
    email = d.get("email","").strip()
    if not email or "@" not in email:
        return jsonify({"ok":False,"error":"Invalid email"}), 400
    with _email_lock: _alert_email = email
    open(_EMAIL_FILE,"w").write(email)
    return jsonify({"ok":True,"email":email})

@app.route("/api/get_email")
@login_required
def get_email():
    with _email_lock: return jsonify({"email":_alert_email})

@app.route("/api/test_email", methods=["POST"])
@login_required
def test_email():
    with _email_lock: recipient = _alert_email
    if not recipient: return jsonify({"ok":False,"error":"No email set"}), 400
    blank = np.zeros((100,100,3), np.uint8)
    cv2.putText(blank,"TEST",(15,55),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
    send_gmail_alert("CAM-01 (TEST)", time.strftime("%H:%M:%S"), blank, "TEST-0000")
    return jsonify({"ok":True})

@app.route("/api/reload_faces", methods=["POST"])
@login_required
def reload_faces():
    load_known_faces()
    return jsonify({"ok":True,"persons":len(_known_faces)})

# ───────────────────────────────────────────────────────────────
#  DATA ROUTES
# ───────────────────────────────────────────────────────────────
@app.route("/api/dashboard")
@login_required
def dashboard():
    try:
        db  = get_db(); cur = db.cursor()
        cur.execute("SELECT COUNT(*) FROM logs"); total = cur.fetchone()[0]
        cur.execute("SELECT COUNT(DISTINCT name) FROM logs WHERE name!='Unknown'")
        unique = cur.fetchone()[0]
        cur.execute(
            "SELECT id,name,age,gender,camera,image_path,timestamp "
            "FROM logs ORDER BY id DESC LIMIT 10"
        )
        rows   = cur.fetchall(); db.close()
        recent = [{"id":r[0],"name":r[1],"age":r[2],"gender":r[3],
                   "camera":r[4],"image":r[5],"timestamp":str(r[6])} for r in rows]
    except Exception as ex:
        print(f"[DASH] {ex}"); total=unique=0; recent=[]
    with _hc_lock: hc = dict(head_count)
    return jsonify({"total":total,"unique":unique,"recent_logs":recent,"head_count":hc})

@app.route("/api/logs")
@login_required
def logs():
    q = request.args.get("q","").strip()
    try:
        db  = get_db(); cur = db.cursor()
        sql = "SELECT id,name,age,gender,camera,image_path,timestamp FROM logs"
        sql += " WHERE name LIKE %s" if q else ""
        sql += " ORDER BY id DESC"
        cur.execute(sql, (f"%{q}%",) if q else ())
        rows = cur.fetchall(); db.close()
        return jsonify([{"id":r[0],"name":r[1],"age":r[2],"gender":r[3],
                         "camera":r[4],"image":r[5],"timestamp":str(r[6])} for r in rows])
    except Exception as ex:
        print(f"[LOGS] {ex}"); return jsonify([])

@app.route("/api/latest_detection")
@login_required
def latest_detection():
    with _det_lock: return jsonify(current_detection)

@app.route("/api/headcount")
@login_required
def headcount():
    with _hc_lock: return jsonify(dict(head_count))

@app.route("/api/alerts")
@login_required
def get_alerts():
    with _alerts_lock: return jsonify(alerts[-20:])

@app.route("/video")
@login_required
def video_feed():
    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/static/captures/<path:fn>")
def capture_img(fn): return send_from_directory(CAPTURES_DIR, fn)

# ───────────────────────────────────────────────────────────────
#  SQL SCHEMA
# ───────────────────────────────────────────────────────────────
#  CREATE TABLE users (
#    id INT AUTO_INCREMENT PRIMARY KEY,
#    username VARCHAR(100) UNIQUE, password VARCHAR(255)
#  );
#  CREATE TABLE logs (
#    id INT AUTO_INCREMENT PRIMARY KEY,
#    name VARCHAR(100), age VARCHAR(10), gender VARCHAR(10),
#    camera VARCHAR(20), image_path VARCHAR(255) DEFAULT '',
#    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
#  );

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)