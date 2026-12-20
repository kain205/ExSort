"""python -m exsort demo [sequence | video | folder] [--live] ...   and   python -m exsort fetch <sequence> ...  (README)"""
import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path


def venv_python():
    root = Path(__file__).resolve().parent.parent
    for rel in (".venv/Scripts/python.exe", ".venv/bin/python"):
        p = root / rel
        if p.is_file():
            return p
    return None


def use_venv_if_needed():
    """`python -m exsort` from a Python without the dependencies (e.g. Git Bash's system python): rerun with .venv."""
    if importlib.util.find_spec("lap") is not None:
        return
    py = venv_python()
    if py is None or py.resolve() == Path(sys.executable).resolve():
        sys.exit("Missing dependencies (lap): install with  python -m pip install -r requirements.txt  (README)")
    print(f"This Python has no dependencies, using {py}", file=sys.stderr, flush=True)
    sys.exit(subprocess.call([str(py), "-m", "exsort", *sys.argv[1:]]))


def parse_args():
    p = argparse.ArgumentParser(prog="python -m exsort", description="Ex-Sort demo")
    sub = p.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Play one sequence in real time (replay of saved detections, or live YOLOX-X)")
    demo.add_argument("target", nargs="?", help="Sequence name or prefix (e.g. 130), a video file or a folder of frames; none = list + play 130")
    demo.add_argument("--live", action="store_true", help="Run the YOLOX-X detector live even if a replay file exists")
    demo.add_argument("--seq", help="Folder of frames or video (same as the positional argument)")
    demo.add_argument("--frames", help="Folder with <sequence>/fNNNNNN.jpg (default: frames/ in the repo)")
    demo.add_argument("--data", help="Folder with <sequence>.npz replay files (default: demo_data/ in the repo)")
    demo.add_argument("--replay", help="Replay file (.npz) of saved detections and masks")
    demo.add_argument("--start", type=int, help="First frame to show (the tracker still runs from frame 1 in replay)")
    demo.add_argument("--end", type=int, help="Last frame to show")
    demo.add_argument("--weights", default="weights/yolox_x_glaremot_epoch15.pth")
    demo.add_argument("--yolox-root", default="third_party/TrackTrack/1. YOLOX")
    demo.add_argument("--height", type=int, default=800)
    demo.add_argument("--width", type=int, default=1440)
    demo.add_argument("--device", default="cuda:0")
    demo.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=False,
                      help="FP16 is 5x slower than FP32 on a GTX 1650")
    demo.add_argument("--fps", type=float, help="Sequence FPS (default: from the replay file or video, else 22)")
    demo.add_argument("--fast", action="store_true", help="Replay as fast as possible instead of at the video's real-time speed")
    demo.add_argument("--save-cache", help="Save this live run's detections and masks (.npz) for --replay")
    demo.add_argument("--video-out", help="Write an annotated mp4 (half resolution)")
    demo.add_argument("--mot-out", help="Write MOT-format tracks")
    demo.add_argument("--no-show", action="store_true", help="No window")
    demo.add_argument("--limit", type=int, help="Stop after this many frames")
    fetch = sub.add_parser("fetch", help="Download test frames of GlareMOT2 (needs internet) into frames/<seq>/")
    fetch.add_argument("seq", help="Sequence name or unique prefix, e.g. 401")
    fetch.add_argument("--start", type=int, help="First frame (1-based)")
    fetch.add_argument("--end", type=int, help="Last frame")
    fetch.add_argument("--step", type=int, default=1)
    fetch.add_argument("--out", default="frames")
    fetch.add_argument("--workers", type=int, default=4)
    return p.parse_args()


if __name__ == "__main__":
    use_venv_if_needed()
    args = parse_args()
    from .demo import fetch, run
    (run if args.command == "demo" else fetch)(args)
