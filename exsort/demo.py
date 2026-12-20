"""Run Ex-Sort on one sequence in real time: live detector, or replay of saved detections + masks.

    python -m exsort demo            # list the sequences that are ready, play 130 (replay)
    python -m exsort demo 130        # replay if demo_data/<seq>.npz exists, else live
    python -m exsort demo 130 --live # force the live YOLOX-X detector
    python -m exsort demo clip.mp4   # live on any video or folder of frames
    python -m exsort fetch 401 --start 43900 --end 44300   # download test frames in advance

Both modes feed the tracker through the same function, so they give the same tracks.
Detection settings are those of the thesis slides: YOLOX-X 800x1440, score floor 0.001, NMS 0.65,
top 100 per frame; the tracker keeps score >= DET. Glare mask: 512x512, V >= 235 and S <= 89.
"""
import gzip
import json
import queue
import re
import struct
import threading
import time
import urllib.error
import urllib.request
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from .tracker import PARAMS, create_tracker, glare_mask, norm_box_to_xyxy

ROOT = Path(__file__).resolve().parent.parent
MODES = ("live YOLOX-X + tracker", "detections precomputed (YOLOX-X), tracker live")
IMAGES = (".jpg", ".jpeg", ".png", ".bmp")
VIDEOS = (".mp4", ".avi", ".mov", ".mkv")
DEFAULT_SEQ = "130_sequence_14q"


class Missing(SystemExit):
    """One clear line telling which file is missing and where to put it."""

    def __init__(self, what, where, hint=""):
        super().__init__(f"Missing {what}: {where}" + (f"  ({hint})" if hint else ""))


def frame_files(folder):
    """{frame number: path}. Files named fNNNNNN.jpg keep their number; other names are numbered 1.. in order."""
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGES)
    named = [re.fullmatch(r"f(\d+)", p.stem) for p in files]
    if files and all(named):
        return {int(m.group(1)): p for m, p in zip(named, files)}
    return {i + 1: p for i, p in enumerate(files)}


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video {path}")

    def frames():
        k = 0
        while True:
            ok, image = cap.read()
            if not ok:
                return
            k += 1
            yield k, image
    return frames(), float(int(cap.get(cv2.CAP_PROP_FPS)) or 25), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None


def prefetch(iterator, size=4):
    """Decode images in a thread so that reading overlaps detection."""
    q = queue.Queue(size)
    end = object()

    def work():
        try:
            for item in iterator:
                q.put(item)
        finally:
            q.put(end)
    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not end:
        yield item


class Replay:
    """Detections and glare masks saved by --save-cache or scripts/replay_old_cache.py."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            self.offsets, self.detections, self.masks = z["offsets"], z["detections"], z["masks"]
            self.mask_rows = z["mask_rows"] if "mask_rows" in z.files else None   # None: one mask per frame
            self.fps = float(z["fps"]) if "fps" in z.files else None
        self.frames = len(self.offsets) - 1
        self.rows = None if self.mask_rows is None else {int(r): i for i, r in enumerate(self.mask_rows)}
        self.empty = np.zeros(32768, np.uint8)

    def get(self, k):
        a, b = self.offsets[k - 1], self.offsets[k]
        if self.rows is None:
            return self.detections[a:b], self.masks[k - 1]
        i = self.rows.get(k - 1)
        return self.detections[a:b], self.empty if i is None else self.masks[i]


def saturation(image):
    """Glare mask of tracker.glare_mask, packed to 32768 bytes as in the replay files."""
    return np.packbits(glare_mask(image).reshape(-1))


def preprocess(image, size, dtype=np.float16):
    """ByteTrack/TrackTrack RGB ImageNet normalization, single resize, top-left padding."""
    h, w = image.shape[:2]
    ratio = min(size[0] / h, size[1] / w)
    resized = cv2.resize(image, (int(w*ratio), int(h*ratio)), interpolation=cv2.INTER_LINEAR)
    padded = np.full((*size, 3), 114, dtype=np.uint8)
    padded[:resized.shape[0], :resized.shape[1]] = resized
    lut = (((np.arange(256, dtype=np.float64)[:, None] / 255.) - np.array([.485, .456, .406])) /
           np.array([.229, .224, .225])).astype(np.float32).astype(dtype)
    return np.ascontiguousarray(lut[padded[:, :, ::-1], np.arange(3)].transpose(2, 0, 1))


class Detector:
    """YOLOX-X person detector (TrackTrack/ByteTrack YOLOX fork, GlareMOT epoch-15 checkpoint).
    Detection settings of the thesis: input 800x1440, score floor 0.001, NMS 0.65, top 100 per frame."""

    def __init__(self, yolox_root, weights, size=(800, 1440), device="cuda:0", fp16=True):
        import sys
        import torch
        import torchvision
        source = Path(yolox_root).resolve()
        if not (source / "yolox").is_dir():
            raise Missing("YOLOX code", source / "yolox", "git clone https://github.com/kamkyu94/TrackTrack.git third_party/TrackTrack")
        if not Path(weights).is_file():
            raise Missing("detector weights", weights, "YOLOX-X checkpoint, release kain205/exsort-demo-assets")
        sys.path.insert(0, str(source))
        from yolox.exp import Exp
        exp = Exp()
        exp.num_classes, exp.depth, exp.width = 1, 1.33, 1.25   # YOLOX-X, one class (person)
        torch.backends.cudnn.benchmark = True
        model = exp.get_model()
        ck = torch.load(weights, map_location="cpu", weights_only=False)  # executable pickle: trusted weights only
        model.load_state_dict(ck["model"] if "model" in ck else ck, strict=True)
        del ck
        self.torch, self.nms = torch, torchvision.ops.nms
        self.model = model.to(device).eval()
        if fp16:
            self.model.half()
        self.size, self.device, self.fp16 = size, device, fp16

    def __call__(self, image):
        """Return an (n, 5) float32 array of x1, y1, x2, y2, score in image pixels, and the packed glare mask."""
        torch = self.torch
        h, w = image.shape[:2]
        x = torch.from_numpy(preprocess(image, self.size, np.float16 if self.fp16 else np.float32))[None]
        with torch.inference_mode():
            pred = self.model(x.to(self.device))[0]
            xy = torch.empty_like(pred[:, :4])
            xy[:, :2] = pred[:, :2] - pred[:, 2:4] / 2
            xy[:, 2:] = pred[:, :2] + pred[:, 2:4] / 2
            scores = pred[:, 4].float() * pred[:, 5].float()
            keep = scores >= .001
            boxes, scores = xy[keep], scores[keep]
            ids = self.nms(boxes.float(), scores, .65)[:100]
            ratio = min(self.size[0] / h, self.size[1] / w)
            out = torch.cat((boxes[ids].float() / ratio, scores[ids, None]), 1).cpu().numpy()
        return out, saturation(image)


def to_rows(detections, W, H, floor):
    return [dict(box=np.array([(x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H], np.float32),
                 conf=float(s)) for x1, y1, x2, y2, s in detections if s >= floor]


def track_frame(tracker, detections, packed_mask, W, H, floor):
    """One tracker step. Returns [(id, x, y, w, h, predicted_under_glare)] as written to MOT files."""
    sat = np.unpackbits(packed_mask).reshape(512, 512).astype(bool)
    out = []
    for t in tracker.step(to_rows(detections, W, H, floor), W, H, sat=sat):
        x1, y1, x2, y2 = norm_box_to_xyxy(t.out_box(), W, H)
        out.append((t.id, max(0., x1), max(0., y1), max(1., x2 - x1), max(1., y2 - y1), bool(t.missed())))
    return out


def color(i):
    h = (i * 47) % 180
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])


def dashed(img, p, q, c, t, dash=14):
    p, q = np.array(p, float), np.array(q, float)
    n = max(int(np.linalg.norm(q - p) // dash), 1)
    for i in range(0, n, 2):
        a, b = p + (q - p) * i / n, p + (q - p) * min(i + 1, n) / n
        cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), c, t)


def draw(image, tracks, info, scale, mode):
    t = max(2, int(3 * scale))
    for i, x, y, w, h, pred in tracks:
        c = color(i)
        p1, p2 = (int(x), int(y)), (int(x + w), int(y + h))
        if pred:   # lost under glare: dashed box, kept alive by the Kalman prediction
            for a, b in ((p1, (p2[0], p1[1])), ((p2[0], p1[1]), p2), (p2, (p1[0], p2[1])), ((p1[0], p2[1]), p1)):
                dashed(image, a, b, c, t)
        else:
            cv2.rectangle(image, p1, p2, c, t)
        label = f"{i}" + (" pred" if pred else "")
        s = 1.2 * scale
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, s, t)
        cv2.rectangle(image, (p1[0], p1[1] - th - 8), (p1[0] + tw + 6, p1[1]), c, -1)
        cv2.putText(image, label, (p1[0] + 3, p1[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, s, (0, 0, 0), t)
    cv2.putText(image, info, (20, int(50 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 1.4 * scale, (0, 255, 255), t)
    cv2.putText(image, mode, (20, image.shape[0] - int(30 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 1.2 * scale, (0, 255, 255), t)
    return image


def known_sequences(frames_root, data_root):
    """{sequence: dict(frames=dir or None, replay=npz or None)} from frames/<seq>/ and demo_data/<seq>.npz."""
    seqs = {}
    for p in sorted(Path(data_root).glob("*.npz")):
        seqs.setdefault(p.stem, {})["replay"] = p
    if Path(frames_root).is_dir():
        for d in sorted(Path(frames_root).iterdir()):
            if d.is_dir() and any(q.suffix.lower() in IMAGES for q in d.iterdir()):
                seqs.setdefault(d.name, {})["frames"] = d
    return {s: dict(frames=v.get("frames"), replay=v.get("replay")) for s, v in sorted(seqs.items())}


def show_list(seqs):
    print("Sequences (frames = ready to play, replay = precomputed detections):")
    for s, v in seqs.items():
        if v["frames"]:
            f = frame_files(v["frames"])
            span = f"{len(f)} frames" if max(f) - min(f) + 1 == len(f) and min(f) == 1 else f"frames {min(f)}-{max(f)}"
        else:
            span = "no frames (python -m exsort fetch %s)" % s.split("_")[0]
        print(f"  {s:22s} {span:28s} {'replay' if v['replay'] else 'live only'}")


def resolve(args, seqs):
    """Return (frames dir or video, sequence name or None, replay file or None, live)."""
    target = args.target or args.seq
    if target and (Path(target).is_dir() or Path(target).suffix.lower() in VIDEOS):
        return Path(target), None, args.replay and Path(args.replay), not args.replay
    if target is None:
        show_list(seqs)
        ready = [s for s, v in seqs.items() if v["frames"] and v["replay"]]
        target = DEFAULT_SEQ if DEFAULT_SEQ in ready or not ready else ready[0]
        print(f"\nPlaying {target} (replay). Other sequence: python -m exsort demo <name or prefix>\n")
    hits = [s for s in seqs if s == target or s.startswith(target + "_") or s.startswith(target)]
    if len(hits) != 1:
        if not hits and Path(target).suffix:
            raise Missing("file", target, "give a video file, a folder of frames, or a sequence name")
        show_list(seqs)
        raise SystemExit(f"Sequence '{target}': {'not found' if not hits else 'ambiguous (' + ', '.join(hits) + ')'}")
    seq = hits[0]
    frames, replay = seqs[seq]["frames"], seqs[seq]["replay"]
    if args.replay:
        replay = Path(args.replay)
    if frames is None:
        frames = auto_fetch(args, seq)
    return frames, seq, replay, args.live or replay is None


def auto_fetch(args, seq):
    """Frames not on disk yet: download them (needs internet), unless that would be a huge download."""
    entry = load_index()[seq]
    count = len(entry["size"])
    if count > 3000 and not (args.start and args.end and args.end - args.start < 3000):
        raise SystemExit(f"{seq} has {count} frames: choose a range, e.g. python -m exsort demo {seq.split('_')[0]} "
                         f"--start 1000 --end 1600 (downloads only that range, needs internet)")
    print(f"Frames of {seq} are not downloaded yet: fetching them now (~1 MB/frame, Ctrl+C to cancel). "
          f"Next time run in advance: python -m exsort fetch {seq.split('_')[0]}", flush=True)
    try:
        fetch(Namespace(seq=seq, start=args.start, end=args.end, step=1, out=str(args.frames), workers=6))
    except Exception as exc:
        raise Missing("frames", args.frames / seq, f"download failed ({exc}); run python -m exsort fetch {seq.split('_')[0]} with internet")
    return args.frames / seq


def run(args):
    args.frames, args.data = Path(args.frames or ROOT / "frames"), Path(args.data or ROOT / "demo_data")
    seqs = known_sequences(args.frames, args.data)
    source, seq, replay_path, live = resolve(args, seqs)
    floor = PARAMS["DET"]
    replay = None
    if live and seq and not args.live and not args.replay:
        print(f"No replay file for {seq} in {args.data} -> running the live detector "
              f"(replay files: release kain205/exsort-demo-assets, put them in demo_data/)", flush=True)
    if not live:
        if not Path(replay_path).is_file():
            raise Missing("replay file", replay_path, "run live once with --save-cache")
        replay = Replay(replay_path)
        detector = None
    else:
        detector = Detector(ROOT / args.yolox_root, ROOT / args.weights, (args.height, args.width), args.device, args.fp16)
    if source.is_dir():
        files = frame_files(source)
        if not files:
            raise Missing("images", source)
        first, last = min(files), max(files)
        lo, hi = max(args.start or first, first), min(args.end or last, last)
        numbers = [k for k in sorted(files) if lo <= k <= hi]
        if args.limit:
            numbers = numbers[:args.limit]
        images = ((k, cv2.imread(str(files[k]))) for k in numbers)
        fps, total = args.fps or (replay and replay.fps) or 22., (replay.frames if replay else last)
    else:
        images, fps, total = open_video(source)
        fps = args.fps or fps
        numbers = None
    tracker = create_tracker(fps)
    cache = dict(offsets=[0], detections=[], masks=[])
    mot, writer, size, t_start = [], None, None, None
    spent = dict(detect=0., track=0., draw=0.)
    window, shown, recent, n, done = "Ex-Sort", not args.no_show, [], 0, 0
    mode = MODES[replay is not None]
    if replay is not None and numbers and numbers[0] > 1:
        print(f"Warming up the tracker on frames 1-{numbers[0] - 1} (no images needed) ...", flush=True)
    for k, image in prefetch(images):
        if image is None or (args.limit and n >= args.limit):
            break
        if replay is not None:     # frames before this one (clip start, gaps): tracker only, as in the full run
            while done + 1 < k:
                done += 1
                d, m = replay.get(done)
                for i, x, y, w, h, _ in track_frame(tracker, d, m, *size_or(image), floor):
                    mot.append(f"{done},{i},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,-1,-1,-1\n")
        if size is None:
            H, W = image.shape[:2]
            size = (W, H)
            scale = W / 1920.
            if shown:
                cv2.namedWindow(window, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(window, 1280, int(1280 * H / W))
            if args.video_out:
                writer = cv2.VideoWriter(args.video_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W // 2, H // 2))
            t_start = time.perf_counter()
        tick = time.perf_counter()
        if replay is not None:
            if k > replay.frames:
                break
            dets, mask = replay.get(k)
        else:
            dets, mask = detector(image)
            if args.save_cache:
                cache["detections"].append(dets)
                cache["offsets"].append(cache["offsets"][-1] + len(dets))
                cache["masks"].append(mask)
        spent["detect"] += time.perf_counter() - tick
        tick = time.perf_counter()
        tracks = track_frame(tracker, dets, mask, W, H, floor)
        spent["track"] += time.perf_counter() - tick
        done = k
        for i, x, y, w, h, _ in tracks:
            mot.append(f"{k},{i},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,-1,-1,-1\n")
        now = time.perf_counter()
        recent = (recent + [now])[-30:]
        fps_now = (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) > 1 else 0.
        n += 1
        if shown or writer:
            tick = time.perf_counter()
            info = f"{seq or source.name}  frame {k}/{total or '?'}  {fps_now:.1f} fps  tracks {len(tracks)}"
            vis = draw(image, tracks, info, scale, mode)
            if writer:
                writer.write(cv2.resize(vis, (W // 2, H // 2)))
            if shown:
                cv2.imshow(window, cv2.resize(vis, (1280, int(1280 * H / W))))
                wait = 1
                if replay is not None and not args.fast:   # real time: show frame n at n / fps, like the video
                    wait = max(1, int(1000 * (t_start + n / fps - time.perf_counter())))
                key = cv2.waitKey(wait) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord(" "):
                    paused = time.perf_counter()
                    cv2.waitKey(0)
                    t_start += time.perf_counter() - paused
            spent["draw"] += time.perf_counter() - tick
        if n % 50 == 0:
            print(f"frame {k}: {fps_now:.1f} fps", flush=True)
    if not n:
        raise SystemExit("No frames processed")
    elapsed = time.perf_counter() - t_start
    if writer:
        writer.release()
    if shown:
        cv2.destroyAllWindows()
    if args.mot_out:
        Path(args.mot_out).write_text("".join(mot), newline="")
    if args.save_cache and replay is None:
        np.savez_compressed(args.save_cache, offsets=np.asarray(cache["offsets"], np.int64),
                            detections=np.concatenate(cache["detections"]).astype(np.float32).reshape(-1, 5),
                            masks=np.asarray(cache["masks"], np.uint8), fps=np.float64(fps))
    print(f"{n} frames in {elapsed:.1f} s = {n / elapsed:.2f} fps overall "
          f"({'replay' if replay is not None else 'live'}; ms/frame detect {1000 * spent['detect'] / n:.1f}, "
          f"track {1000 * spent['track'] / n:.1f}, draw {1000 * spent['draw'] / n:.1f})")


def size_or(image):
    h, w = image.shape[:2]
    return w, h


# ---------------------------------------------------------------------------
# Download single test frames of GlareMOT2 from the public Google Drive zip by HTTP range (about 1 MB per frame).
# Frame f (1-based test frame of the thesis runs) is image frame_{f-1:06d}.jpg of the zip; writes frames/<seq>/fNNNNNN.jpg.
# ---------------------------------------------------------------------------
ZIP_ID = "1kUTdfRNbZzbwyl94JE--Vz8C5YVkzgms"
URL = f"https://drive.usercontent.google.com/download?id={ZIP_ID}&export=download&confirm=t"
PREFIX = "GlareMOT2 full/test/"
INDEX = ROOT / "demo_data" / "zipindex_test_images.json.gz"


def load_index():
    with gzip.open(INDEX, "rt") as f:
        return json.load(f)


def ranged(start, end, timeout=120):
    req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
    resp = urllib.request.urlopen(req, timeout=timeout)
    if resp.status != 206:   # Drive answers 200 + an HTML page when its anonymous download quota is used up
        raise IOError(f"Drive refused the range read (HTTP {resp.status}): quota used up, retry later")
    return resp


def read_exact(r, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = r.read(min(n - len(buf), 1 << 20))
        if not chunk:
            raise IOError(f"stream ended early ({len(buf)}/{n})")
        buf += chunk
    return bytes(buf)


def fetch_one(entry, seq, frame, out, tries=6):
    dst = out / seq / f"f{frame:06d}.jpg"
    if dst.is_file() and dst.stat().st_size:
        return dst, False
    k = frame - entry["first"]          # image index inside the zip (frames start at entry["first"])
    size, offset = entry["size"][k], entry["offset"][k]
    name_len = len(f"{PREFIX}{seq}/images/frame_{entry['idx'][k]:06d}.jpg".encode())
    for attempt in range(tries):
        try:
            with ranged(offset, offset + 30 + name_len + size + 4096) as r:
                buf = read_exact(r, 30 + name_len + size)
                n, e = struct.unpack("<HH", buf[26:30])
                need = 30 + n + e + size
                if need > len(buf):
                    buf += read_exact(r, need - len(buf))
            data = buf[30 + n + e:need]
            if data[:2] != b"\xff\xd8":
                raise IOError("not a JPEG")
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(dst)
            return dst, True
        except (OSError, urllib.error.URLError) as exc:
            if attempt == tries - 1:
                raise
            time.sleep(2 * 2 ** attempt)
            last = exc
    raise IOError(str(last))


def fetch_resolve(index, name):
    hits = [s for s in index if s == name or s.startswith(name) or name in s.split("_")[0:1]]
    if len(hits) != 1:
        raise SystemExit(f"Sequence '{name}': {'no match' if not hits else 'ambiguous: ' + ', '.join(hits)}")
    return hits[0]


def fetch(args):
    index = load_index()
    seq = fetch_resolve(index, args.seq)
    entry = index[seq]
    first, last = entry["first"], entry["first"] + len(entry["size"]) - 1
    start, end = max(args.start or first, first), min(args.end or last, last)
    frames = list(range(start, end + 1, args.step))
    out = Path(args.out)
    todo = [f for f in frames if not (out / seq / f"f{f:06d}.jpg").is_file()]
    print(f"{seq}: frames {start}-{end} ({len(frames)}, {len(todo)} to download) -> {out / seq}", flush=True)
    done = 0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max(1, args.workers)) as pool:
        for _, new in pool.map(lambda f: fetch_one(entry, seq, f, out), frames):
            done += new
            if new and done % 100 == 0:
                print(f"  {done}/{len(todo)}  {done / (time.perf_counter() - t0):.1f} frames/s", flush=True)
    print(f"{seq}: done, {done} downloaded in {time.perf_counter() - t0:.0f} s")
