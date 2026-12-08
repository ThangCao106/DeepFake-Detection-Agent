"""Visual screening of face regions in livestreams and recorded calls."""
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


LIVE_MODES = {"live", "livestream", "call", "facetime", "screen", "live_face"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv"}
# Screening thresholds for native pixels and raw model scores. These are not calibrated probabilities.
MIN_FACE_SIDE = 48
SMALL_FACE_SIDE = 80
SMALL_FACE_AREA_RATIO = 0.01
MIN_OBSERVATIONS = 3
MIN_SPAN_SECONDS = 0.8
MAX_GAP_SECONDS = 2.0
HIGH_SCORE = 0.80
LOW_SCORE = 0.35


def is_live_video(path, mode):
    path = Path(path)
    mode = str(mode or "auto").lower().strip()
    return path.suffix.lower() in VIDEO_SUFFIXES and (
        mode in LIVE_MODES or (mode == "auto" and path.name.startswith("social_live_"))
    )


def make_face_detector():
    # OpenCV's detector mutates its input dimensions. Keep it private to the request.
    root = Path(__file__).resolve().parents[1]
    for folder in (root / "web_ui" / "models", root / "models"):
        model = folder / "face_detection_yunet_2023mar.onnx"
        if model.is_file() and hasattr(cv2, "FaceDetectorYN"):
            return cv2.FaceDetectorYN.create(str(model), "", (320, 320), 0.75, 0.3)
    return None


def face_boxes(detector, frame):
    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)
    if faces is None:
        return []
    boxes = []
    for face in sorted(faces, key=lambda row: float(row[-1]), reverse=True):
        x, y, w, h = face[:4]
        left, top = max(0, round(float(x))), max(0, round(float(y)))
        right, bottom = min(width, round(float(x+w))), min(height, round(float(y+h)))
        if min(right-left, bottom-top) >= MIN_FACE_SIDE:
            boxes.append((left, top, right-left, bottom-top))
        if len(boxes) == 8:
            break
    return boxes


def overlap(box, previous):
    x, y, w, h = box
    a, b, c, d = previous
    area = max(0, min(x+w, a+c) - max(x, a)) * max(0, min(y+h, b+d) - max(y, b))
    return area / (w*h + c*d - area)


def match_boxes(tracks, boxes, stamp, sample):
    pairs = []
    for i, track in enumerate(tracks):
        prev = track[-1]
        if stamp - prev[0] > MAX_GAP_SECONDS or sample - prev[1] > 2:
            continue
        for j, box in enumerate(boxes):
            iou = overlap(box, prev[2])
            if iou >= 0.30:
                pairs.append((iou, i, j))
    # Terminate ambiguous associations (e.g. two faces crossing).
    matches = {}
    for score, i, j in pairs:
        if all(score > other + 0.10 for other, k, m in pairs
               if (k == i or m == j) and (k, m) != (i, j)):
            matches[j] = i
    return matches


def video_samples(path, max_frames):
    cap = cv2.VideoCapture(str(path))
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or count <= 0 or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video has no readable timing information")
        budget = min(count, max_frames)
        # Use short contiguous windows across longer replays to preserve local evidence.
        if count / fps <= budget:
            indices = np.linspace(0, count-1, budget, dtype=int)
        else:
            groups = max(1, budget // 4)
            sizes = [len(part) for part in np.array_split(np.arange(budget), groups)]
            stride = max(1, round(fps / 2))
            starts = np.linspace(0, max(0, count-1-(max(sizes)-1)*stride), groups, dtype=int)
            indices = [start + j*stride for start, size in zip(starts, sizes) for j in range(size)]
        previous_stamp = -1.0
        for index in sorted(set(indices)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if ok:
                stamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if not math.isfinite(stamp) or stamp <= previous_stamp:
                    stamp = index / fps
                if stamp > previous_stamp:
                    yield float(stamp), frame
                    previous_stamp = stamp
    finally:
        cap.release()


def crop_region(frame, box, padding):
    height, width = frame.shape[:2]
    x, y, w, h = box
    dx, dy = round(w*padding), round(h*padding)
    roi = frame[max(0, y-dy):min(height, y+h+dy), max(0, x-dx):min(width, x+w+dx)]
    crop = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    crop.thumbnail((224, 224))
    return crop


def collect_tracks(samples, detect):
    tracks = []
    count = 0
    for stamp, frame in samples:
        count += 1
        boxes = detect(frame)
        matches = match_boxes(tracks, boxes, stamp, count)
        for j, box in enumerate(boxes):
            crop = crop_region(frame, box, 0.15)
            w, h = box[2:]
            height, width = frame.shape[:2]
            small = min(w, h) < SMALL_FACE_SIDE or w*h < SMALL_FACE_AREA_RATIO * width*height
            wider = crop_region(frame, box, 0.50) if small else None
            observation = (stamp, count, box, crop, wider)
            if j in matches:
                tracks[matches[j]].append(observation)
            else:
                tracks.append([observation])
    return count, tracks


def assess_track(track, score_faces):
    distinct = []
    last_patch = None
    for observation in track:
        patch = np.asarray(observation[3].convert("L").resize((24, 24)), dtype=np.int16)
        # Compare the face interior so animated overlays beside a frozen face do not count.
        patch = patch[5:-5, 5:-5]
        if patch.std() < 4:
            continue
        if last_patch is None or np.abs(patch - last_patch).mean() >= 1.5:
            distinct.append(observation)
            last_patch = patch
    evidence = []
    low_count = 0
    has_high = False
    sustained = False
    if len(distinct) >= MIN_OBSERVATIONS and distinct[-1][0] - distinct[0][0] >= MIN_SPAN_SECONDS:
        crops = [crop for obs in distinct for crop in obs[3:] if crop is not None]
        scores = score_faces(crops)
        if len(scores) != len(crops) or any(not math.isfinite(p) or not 0 <= p <= 1 for p in scores):
            raise ValueError("Invalid face classifier scores")
        scores = iter(scores)
        run = []
        prev_sample = None
        for stamp, sample, box, _, wider in distinct:
            score = next(scores)
            other = next(scores) if wider is not None else score
            item = {"time_sec": round(stamp, 3), "box_xywh": list(box), "model_score": round(score, 4)}
            if wider is not None:
                item["wider_crop_score"] = round(other, 4)
            evidence.append(item)
            low_count += max(score, other) <= LOW_SCORE
            has_high |= max(score, other) >= HIGH_SCORE
            if run and (sample != prev_sample + 1 or stamp - run[-1] > MAX_GAP_SECONDS):
                run = []
            if min(score, other) >= HIGH_SCORE:
                run.append(stamp)
                if len(run) >= MIN_OBSERVATIONS and stamp - run[0] >= MIN_SPAN_SECONDS:
                    sustained = True
            else:
                run = []
            prev_sample = sample
    status = "INSUFFICIENT_EVIDENCE"
    if sustained:
        status = "REVIEW_FACE_REGION"
    elif low_count >= max(MIN_OBSERVATIONS, math.ceil(0.75*len(evidence))) and not has_high:
        status = "NO_SUSTAINED_SIGNAL"
    return {"status": status, "observations": len(track), "distinct_observations": len(distinct),
            "start_sec": round(track[0][0], 3), "end_sec": round(track[-1][0], 3),
            "first_box_xywh": list(track[0][2]), "samples": evidence}


def assess_faces(samples, detect, score_faces):
    sampled, tracks = collect_tracks(samples, detect)
    if not sampled:
        raise ValueError("No video samples could be decoded")
    regions = [assess_track(track, score_faces) for track in tracks if len(track) >= MIN_OBSERVATIONS]
    states = {region["status"] for region in regions}
    status = "INSUFFICIENT_EVIDENCE"
    if "REVIEW_FACE_REGION" in states:
        status = "REVIEW_FACE_REGION"
    elif states == {"NO_SUSTAINED_SIGNAL"}:
        status = "NO_SUSTAINED_SIGNAL"
    return {"label": status, "analysis_mode": "LIVE_FACE_REGIONS", "media_type": "video",
            "live_face_assessment": {"status": status, "sampled_frames": sampled, "tracks": regions,
                                     "min_face_side_px": MIN_FACE_SIDE}}


def describe(result, language):
    assessment = result["live_face_assessment"]
    vi = language == "vi"
    labels = {
        "REVIEW_FACE_REGION": ("Có dấu hiệu lặp lại ở vùng mặt, cần kiểm tra", "Repeated signal in a face region, review needed"),
        "NO_SUSTAINED_SIGNAL": ("Chưa thấy dấu hiệu lặp lại ở các vùng mặt đã chấm", "No sustained signal in the assessed face regions"),
        "INSUFFICIENT_EVIDENCE": ("Chưa đủ bằng chứng từ vùng mặt", "Insufficient face evidence"),
    }
    def label(status):
        return labels.get(status, labels["INSUFFICIENT_EVIDENCE"])[0 if vi else 1]
    tracks = assessment["tracks"]
    frames = assessment["sampled_frames"]
    lines = [label(assessment["status"]),
             (f"{frames} khung đã lấy mẫu, {len(tracks)} vùng mặt theo dõi được."
              if vi else f"{frames} frames sampled, {len(tracks)} face regions tracked.")]
    if not tracks:
        lines.append((f"Cần theo dõi cùng một vùng mặt rộng và cao ít nhất {MIN_FACE_SIDE} px qua {MIN_OBSERVATIONS} mẫu."
                      if vi else f"A face at least {MIN_FACE_SIDE} px wide and tall must be tracked across {MIN_OBSERVATIONS} samples."))
    for i, track in enumerate(tracks, 1):
        start, end = track["start_sec"], track["end_sec"]
        count = len(track["samples"])
        lines.append((f"Vùng {i} ({start:g}–{end:g} s, {count} mẫu đã chấm)" if vi else
                      f"Region {i} ({start:g}–{end:g} s, {count} samples scored)") + " — " + label(track["status"]))
        if track["status"] == "INSUFFICIENT_EVIDENCE":
            discordant = 0
            for sample in track["samples"]:
                tight = sample["model_score"]
                wide = sample.get("wider_crop_score", tight)
                discordant += min(tight, wide) <= LOW_SCORE and max(tight, wide) >= HIGH_SCORE
            if discordant:
                lines.append(f"Hai vùng cắt cho tín hiệu trái chiều ở {discordant}/{count} mẫu." if vi else
                             f"The two crop sizes gave conflicting signals in {discordant}/{count} samples.")
            elif not count:
                lines.append("Chưa đủ mẫu mặt khác nhau trải dài theo thời gian." if vi else
                             "Too few distinct face observations across time.")
    lines.append("Phạm vi đánh giá chỉ gồm hình ảnh vùng mặt trong các đoạn đã lấy mẫu." if vi else
                 "This assessment covers only face imagery in the sampled intervals.")
    return "\n".join(lines)
