"""
Waste segregator - OpenCV object finding + tracking + RealWaste classification

1. FIND    OpenCV, no learning step: the background colour (belt/floor) is taken from the
           frame border every frame; pixels with a different colour form contours -> boxes.
           Hands (skin colour) are removed; shadows are ignored (colour, not brightness).
           (optional: MODE="coco"/"both" adds a general YOLO object detector)
2. TRACK   simple IoU / centroid tracker -> stable ID, centre dot, trail per object
3. CLASSIFY  plastic_cls.pt (plastic / non-plastic) on each object's crop, several frames,
           averaged, then locked once per object as P / N / R

Works from the first frame. Best on a plain belt / plain sheet; cluttered backgrounds give extra boxes.

Keys: m = show/hide the object mask   r = reset counters   q = quit
      g = start belt, x = stop belt (when the ESP32 is connected)
      p = save every boxed object as a PLASTIC training photo      (my_dataset/plastic)
      n = save every boxed object as a NON-PLASTIC training photo  (my_dataset/non_plastic)
      (show one item at a time when saving, turn it / move it between presses)
"""
import csv
import os
import threading
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
from ultralytics import YOLO

# ---------------- settings ----------------
SRC = "http://10.153.103.137:8080/video"   # phone (IP Webcam); 0 = laptop webcam
SERIAL_PORT = None              # ESP32 port, e.g. "COM5" (Windows) or "/dev/ttyUSB0"; None = no hardware
CLS_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "plastic_cls.pt")  # 2 classes: plastic / non_plastic  (waste_cls.pt = old 9-class model)
MODE = "colour"           # "colour" (OpenCV, background colour), "coco" (general YOLO), "both"
COCO_MODEL = "yolo26n.pt" # auto-downloads on first use (only for "coco"/"both")

PROC_W = 640              # processing width (frames are downscaled for speed)
COLOUR_THRESH = 24        # colour distance from the background counted as "object"
REMOVE_GLARE = True       # drop very bright, colourless pixels (light reflections on the table / belt)
GLARE_L = 215             # brightness (0-255) above which low-colour pixels count as glare
GLARE_CHROMA = 18         # max colourfulness of a glare pixel
L_WEIGHT = 0.15           # weight of brightness vs colour (low = ignore shadows)
BG_COLOUR_LAB = None      # None = auto (border colour); or fix it, e.g. (60, 128, 128) for a dark belt
REMOVE_SKIN = True        # remove hands from the object mask
ROI = None                # None = whole frame; or belt area as fractions (x1, y1, x2, y2), e.g. (0.1, 0.2, 0.9, 0.8)
MIN_AREA_FRAC = 0.01      # ignore blobs smaller than 1% of the frame
MAX_AREA_FRAC = 0.90
MIN_SOLIDITY = 0.35       # contour area / convex hull area; low = stringy noise (wood grain, cables, glare)
DETECT_HZ = 8             # how many times per second objects are searched for (lower = steadier)
CLASSIFY_HZ = 4           # classifications per second per object
BOX_SMOOTH = 0.6          # 0 = no smoothing, 0.9 = very smooth (slow to follow)
MIN_TRACK_AGE = 4         # detections (at DETECT_HZ) before an object is boxed / classified
BOX_THICK = 6             # box line thickness (px)

VOTES_NEEDED = 6          # classifications averaged before the P/N decision is locked
P_THRESH = 0.60           # avg plastic probability >= this -> P ; <= 1-this -> N ; in between -> R (unsure)
MIN_CLS_CONF = 0.55       # (9-class model only) below this -> R
SKIP_EDGE_OBJECTS = False # True on the belt: don't classify items still entering (cut by frame edge)
EDGE_MARGIN = 8           # px
CROP_PAD = 0.40           # extra margin around each box for the classifier crop
FORGET_AFTER = 8          # detections an ID may be missing before it is dropped
IOU_MATCH = 0.25
TRAIL_LEN = 30
LOG_FILE = "objects_log.csv"
CAPTURE_DIR = "my_dataset"  # 'p' / 'n' keys save the boxed objects here as training photos

PLASTIC = {"plastic"}
NON_PLASTIC = {"cardboard", "food_organics", "glass", "metal", "paper", "vegetation"}
# miscellaneous_trash, textile_trash, low confidence -> R

COLORS = {"P": (0, 140, 255), "N": (60, 200, 60), "R": (80, 80, 230), "?": (220, 220, 220)}  # BGR: orange / green / red / grey


# ---------------- camera (keeps only the newest frame) ----------------
class Camera:
    def __init__(self, src):
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open camera source: {src}")
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame, self.ok, self.stopped = None, True, False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self.stopped:
            ok, f = self.cap.read()
            if not ok:
                self.ok = False
                time.sleep(0.05)
                continue
            self.ok, self.frame = True, f

    def read(self):
        return self.frame

    def release(self):
        self.stopped = True
        self.cap.release()


# ---------------- object finding ----------------
class ColourFinder:
    """No learning step. Every frame:
    background colour = most common colour in the frame's border ring (belt / floor),
    object = pixels whose colour differs from it (Lab distance, brightness weighted low
    so shadows are ignored), skin pixels (hands) removed, then contours -> boxes."""

    def __init__(self):
        self.k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        self.bg = None          # current background colour (Lab), smoothed over frames
        self.mask = None

    @staticmethod
    def border_mode(lab, bins=16, ring=0.08):
        h, w = lab.shape[:2]
        r = max(int(min(h, w) * ring), 1)
        m = np.ones((h, w), bool)
        m[r:h - r, r:w - r] = False
        px = lab[m].astype(np.int32)
        q = px // (256 // bins)
        idx = (q[:, 0] * bins + q[:, 1]) * bins + q[:, 2]
        mode = np.bincount(idx).argmax()
        return np.median(px[idx == mode], axis=0).astype(np.float32)

    def bg_bgr(self):
        lab = np.uint8([[np.clip(self.bg, 0, 255)]])
        return tuple(int(v) for v in cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[0, 0])

    def find(self, small):
        h, w = small.shape[:2]
        blur = cv2.GaussianBlur(small, (7, 7), 0)
        lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
        if BG_COLOUR_LAB is not None:
            bg = np.float32(BG_COLOUR_LAB)
        else:
            bg = self.border_mode(lab)
        self.bg = bg if self.bg is None else 0.8 * self.bg + 0.2 * bg

        d = lab.astype(np.float32) - self.bg
        dist = np.sqrt(L_WEIGHT * d[..., 0] ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)
        fg = (dist > COLOUR_THRESH).astype(np.uint8) * 255
        if REMOVE_GLARE:
            chroma = np.sqrt((lab[..., 1].astype(np.float32) - 128) ** 2 + (lab[..., 2].astype(np.float32) - 128) ** 2)
            fg[(lab[..., 0] > GLARE_L) & (chroma < GLARE_CHROMA)] = 0
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k3)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.k15)
        if REMOVE_SKIN:
            ycc = cv2.cvtColor(blur, cv2.COLOR_BGR2YCrCb)
            skin = cv2.dilate(cv2.inRange(ycc, (0, 135, 85), (255, 180, 135)), self.k15)
            fg[skin > 0] = 0
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k15)
        if ROI is not None:
            x1, y1, x2, y2 = ROI
            roi = np.zeros_like(fg)
            roi[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)] = 255
            fg = cv2.bitwise_and(fg, roi)
        self.mask = fg

        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes, keep = [], []
        for c in cnts:
            a = cv2.contourArea(c) / (w * h)
            if not MIN_AREA_FRAC <= a <= MAX_AREA_FRAC:
                continue
            hull = cv2.contourArea(cv2.convexHull(c))
            if hull <= 0 or cv2.contourArea(c) / hull < MIN_SOLIDITY:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            edges = (x <= 2) + (y <= 2) + (x + bw >= w - 2) + (y + bh >= h - 2)
            if edges >= 2:          # touches 2+ frame edges -> background clutter, not an item
                continue
            boxes.append((x, y, x + bw, y + bh))
            keep.append(c)
        return boxes, keep


class CocoFinder:
    """General YOLO detector, class ignored (person excluded)."""

    def __init__(self):
        self.m = YOLO(COCO_MODEL)
        self.classes = [i for i, n in self.m.names.items() if n != "person"]

    def find(self, small):
        r = self.m.predict(small, conf=0.25, imgsz=PROC_W, classes=self.classes,
                           agnostic_nms=True, verbose=False)[0]
        return [tuple(map(int, b)) for b in r.boxes.xyxy.cpu().numpy()]


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def inside(b, o, frac=0.8):
    """True if at least `frac` of box b lies inside box o."""
    ix = max(0, min(b[2], o[2]) - max(b[0], o[0]))
    iy = max(0, min(b[3], o[3]) - max(b[1], o[1]))
    return ix * iy >= frac * (b[2] - b[0]) * (b[3] - b[1])


def merge_boxes(boxes, thr=0.5):
    """Drop duplicates and boxes nested inside a bigger box."""
    boxes = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    out = []
    for b in boxes:
        if all(iou(b, o) < thr and not inside(b, o) for o in out):
            out.append(b)
    return out


# ---------------- tracker ----------------
class Track:
    def __init__(self, tid, box, n_cls):
        self.id, self.box, self.missing, self.age = tid, box, 0, 0
        self.trail = deque(maxlen=TRAIL_LEN)
        self.prob = np.zeros(n_cls)
        self.votes, self.decided = 0, None


class Tracker:
    def __init__(self, n_cls):
        self.tracks, self.next_id, self.n_cls = {}, 1, n_cls

    def update(self, boxes):
        pairs = []
        for tid, t in self.tracks.items():
            for j, b in enumerate(boxes):
                s = iou(t.box, b)
                if s < IOU_MATCH:   # fallback: centre distance for fast-moving objects
                    tc = ((t.box[0] + t.box[2]) / 2, (t.box[1] + t.box[3]) / 2)
                    bc = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                    size = max(t.box[2] - t.box[0], t.box[3] - t.box[1], 1)
                    d = np.hypot(tc[0] - bc[0], tc[1] - bc[1]) / size
                    s = 0.2 * (1 - d) if d < 0.75 else 0
                pairs.append((s, tid, j))
        pairs.sort(reverse=True)
        used_t, used_b = set(), set()
        for s, tid, j in pairs:
            if s <= 0 or tid in used_t or j in used_b:
                continue
            t = self.tracks[tid]
            a = BOX_SMOOTH
            t.box = tuple(int(a * o + (1 - a) * n) for o, n in zip(t.box, boxes[j]))
            t.missing = 0
            self.tracks[tid].age += 1
            used_t.add(tid)
            used_b.add(j)
        for tid, t in self.tracks.items():
            if tid not in used_t:
                t.missing += 1
        for j, b in enumerate(boxes):
            if j not in used_b:
                self.tracks[self.next_id] = Track(self.next_id, b, self.n_cls)
                self.next_id += 1
        gone = [t for t in self.tracks.values()
                if t.missing > FORGET_AFTER or (t.missing > 3 and t.age < MIN_TRACK_AGE)]
        for t in gone:
            del self.tracks[t.id]
        return [t for t in self.tracks.values() if t.missing == 0 and t.age >= MIN_TRACK_AGE], gone


def to_tag(name, conf):
    if conf < MIN_CLS_CONF:
        return "R"
    if name in PLASTIC:
        return "P"
    if name in NON_PLASTIC:
        return "N"
    return "R"


clock = time.monotonic   # (replaced in offline tests)


def main():
    cls = YOLO(CLS_MODEL)
    names = cls.names
    binary = sorted(names.values()) == ["non_plastic", "plastic"]
    pl_idx = [k for k, v in names.items() if v == "plastic"][0] if binary else None

    def decide(p):
        """p = averaged class probabilities -> (tag, text, confidence)"""
        if binary:
            pp = float(p[pl_idx])
            if pp >= P_THRESH:
                return "P", "plastic", pp
            if pp <= 1 - P_THRESH:
                return "N", "non-plastic", 1 - pp
            return "R", "unsure", max(pp, 1 - pp)
        k = int(p.argmax())
        return to_tag(names[k], float(p[k])), names[k], float(p[k])

    contour = ColourFinder() if MODE in ("colour", "both") else None
    coco = CocoFinder() if MODE in ("coco", "both") else None
    tracker = Tracker(len(names))

    ser = None
    if SERIAL_PORT:
        import serial                      # pip install pyserial
        ser = serial.Serial(SERIAL_PORT, 115200, timeout=0)
        time.sleep(2)                      # ESP32 resets when the port opens
        print("ESP32 connected on", SERIAL_PORT)

    cam = Camera(SRC)
    log_f = open(LOG_FILE, "a", newline="")
    log = csv.writer(log_f)
    if log_f.tell() == 0:
        log.writerow(["time", "id", "result", "tag", "confidence", "votes"])

    counts = {"P": 0, "N": 0, "R": 0}
    saved = {"plastic": 0, "non_plastic": 0}
    for sub in saved:
        os.makedirs(os.path.join(CAPTURE_DIR, sub), exist_ok=True)
        saved[sub] = len(os.listdir(os.path.join(CAPTURE_DIR, sub)))
    flash = (0.0, "")
    show_mask = False
    t_prev, fps = clock(), 0.0
    next_detect, next_classify = 0.0, 0.0
    active, cnts, sc = [], [], 1.0

    def lock(t):
        tag, text, conf = decide(t.prob / max(t.votes, 1))
        t.decided = (tag, text, conf)
        counts[tag] += 1
        ts = datetime.now().strftime("%H:%M:%S")
        log.writerow([ts, t.id, text, tag, f"{conf:.2f}", t.votes])
        log_f.flush()
        print(f"[{ts}] ID {t.id:>3}  {tag}  {text:<12} {conf:.2f}  ({t.votes} votes)")
        if ser:
            ser.write(tag.encode())        # one character per item: P / N / R

    while True:
        frame = cam.read()
        if frame is None:
            if not cam.ok:
                print("Waiting for camera...")
            time.sleep(0.05)
            continue
        frame = frame.copy()
        H, W = frame.shape[:2]
        now = clock()

        # 1+2. find and track - only DETECT_HZ times per second (steadier, less noise)
        if now >= next_detect:
            next_detect = now + 1.0 / DETECT_HZ
            sc = W / PROC_W
            small = cv2.resize(frame, (PROC_W, int(H / sc)))
            boxes, cnts = [], []
            if contour:
                b, cnts = contour.find(small)
                boxes += b
            if coco:
                boxes += coco.find(small)
            boxes = merge_boxes(boxes)
            boxes = [(int(x1 * sc), int(y1 * sc), int(x2 * sc), int(y2 * sc)) for x1, y1, x2, y2 in boxes]
            active, gone = tracker.update(boxes)
            for t in gone:
                if t.decided is None and t.votes >= 3:
                    lock(t)
            for t in active:
                t.trail.append(((t.box[0] + t.box[2]) // 2, (t.box[1] + t.box[3]) // 2))

        # 3. classify - CLASSIFY_HZ times per second per undecided object
        if now >= next_classify:
            next_classify = now + 1.0 / CLASSIFY_HZ
            todo = [t for t in active if t.decided is None
                    and (not SKIP_EDGE_OBJECTS or (t.box[0] > EDGE_MARGIN and t.box[1] > EDGE_MARGIN
                         and t.box[2] < W - EDGE_MARGIN and t.box[3] < H - EDGE_MARGIN))]
            if todo:
                crops = []
                for t in todo:
                    x1, y1, x2, y2 = t.box
                    px, py = int(CROP_PAD * (x2 - x1)), int(CROP_PAD * (y2 - y1))
                    crops.append(frame[max(y1 - py, 0):min(y2 + py, H), max(x1 - px, 0):min(x2 + px, W)])
                for t, r in zip(todo, cls.predict(crops, imgsz=224, verbose=False)):
                    t.prob += r.probs.data.cpu().numpy()
                    t.votes += 1
                    if t.votes >= VOTES_NEEDED:
                        lock(t)

        # draw outline of each confirmed object (the contour that best matches its box)
        for t in active:
            best, best_iou = None, 0.3
            for c in cnts:
                x, y, bw, bh = cv2.boundingRect(c)
                s_ = iou(t.box, (int(x * sc), int(y * sc), int((x + bw) * sc), int((y + bh) * sc)))
                if s_ > best_iou:
                    best, best_iou = c, s_
            if best is not None:
                cv2.drawContours(frame, [(best * sc).astype(np.int32)], -1, (255, 255, 0), 2)

        # draw boxes
        for t in active:
            x1, y1, x2, y2 = t.box
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            if t.decided:
                tag, text, conf = t.decided
                label = f"#{t.id} {tag} {text} {conf:.2f}"
            else:
                tag = "?"
                if t.votes:
                    ptag, _, _ = decide(t.prob / t.votes)
                    label = f"#{t.id} {ptag}? {t.votes}/{VOTES_NEEDED}"
                else:
                    label = f"#{t.id} ..."
            c = COLORS[tag]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), BOX_THICK + 4)   # dark outline
            cv2.rectangle(frame, (x1, y1), (x2, y2), c, BOX_THICK)
            cv2.circle(frame, (cx, cy), 9, (0, 0, 0), -1)
            cv2.circle(frame, (cx, cy), 7, c, -1)
            pts = list(t.trail)
            for a, b in zip(pts, pts[1:]):
                cv2.line(frame, a, b, c, 3)
            fs = 1.0
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 3)
            ty = max(y1, th + 14)
            cv2.rectangle(frame, (x1, ty - th - 14), (x1 + tw + 12, ty), c, -1)
            cv2.putText(frame, label, (x1 + 6, ty - 8), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 3, cv2.LINE_AA)

        # HUD
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        hud = (f"FPS {fps:4.1f}   PLASTIC {counts['P']}   NON-PLASTIC {counts['N']}   UNSURE {counts['R']}"
               f"   objects {len(active)}   saved p{saved['plastic']}/n{saved['non_plastic']}")
        cv2.rectangle(frame, (0, 0), (W, 40), (0, 0, 0), -1)
        cv2.putText(frame, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        if contour and contour.bg is not None:      # background colour swatch
            cv2.putText(frame, "background", (W - 290, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.rectangle(frame, (W - 130, 6), (W - 10, 34), contour.bg_bgr(), -1)
            cv2.rectangle(frame, (W - 130, 6), (W - 10, 34), (255, 255, 255), 1)
        if ROI is not None:
            x1, y1, x2, y2 = ROI
            cv2.rectangle(frame, (int(x1 * W), int(y1 * H)), (int(x2 * W), int(y2 * H)), (255, 0, 255), 2)

        if now < flash[0]:
            cv2.putText(frame, flash[1], (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6, cv2.LINE_AA)
            cv2.putText(frame, flash[1], (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("Waste segregator", frame)
        if show_mask and contour and contour.mask is not None:
            cv2.imshow("Object mask", contour.mask)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            counts.update(P=0, N=0, R=0)
        if key in (ord("p"), ord("n")):
            sub = "plastic" if key == ord("p") else "non_plastic"
            raw = cam.read()
            n_new = 0
            if raw is not None:
                for t in active:
                    x1, y1, x2, y2 = t.box
                    px, py = int(CROP_PAD * (x2 - x1)), int(CROP_PAD * (y2 - y1))
                    crop = raw[max(y1 - py, 0):min(y2 + py, H), max(x1 - px, 0):min(x2 + px, W)]
                    if crop.size:
                        name = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + f"_{t.id}.jpg"
                        cv2.imwrite(os.path.join(CAPTURE_DIR, sub, name), crop)
                        n_new += 1
            saved[sub] += n_new
            flash = (now + 1.0, f"saved {n_new} as {sub.upper()}" if n_new else "no boxed object to save")
        if ser and key in (ord("g"), ord("x")):
            ser.write(b"G" if key == ord("g") else b"S")
        if ser and ser.in_waiting:
            for line in ser.read(ser.in_waiting).decode(errors="ignore").splitlines():
                if line.strip():
                    print("ESP32:", line.strip())
        if key == ord("m"):
            show_mask = not show_mask
            if not show_mask:
                cv2.destroyWindow("Object mask")

    cam.release()
    log_f.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
