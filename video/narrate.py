"""Voice-over for the explainer: one WAV per section of narration.txt (Kokoro-82M, local), then each rendered scene is slowed (at most
1.8x) and held on its last frame until its narration ends, and the scenes are joined with the audio into project_page/assets/explainer.mp4.
Usage: python video/narrate.py [--voice am_michael] [--media video/media/videos/explainer/1080p60]"""
import argparse, re, subprocess, tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
SCENES = ["Puzzle", "Coupling", "Law", "Construction", "Composition", "Close"]
SAY = {"CLRG": "C L R G", "rho bar": "row bar", "k-th": "kay-th", " k ": " kay ", "*": ""}
SR, TAIL, MAX_SLOW = 24000, 0.6, 1.8


def sections():
    parts = re.split(r"^## .*$", (HERE / "narration.txt").read_text(), flags=re.M)[1:]
    out = []
    for p in parts:
        t = " ".join(p.split())
        for a, b in SAY.items():
            t = t.replace(a, b)
        out.append(t)
    return out


def speak(texts, voice, out):
    from kokoro import KPipeline
    pipe = KPipeline(lang_code="a")
    for i, t in enumerate(texts):
        audio = np.concatenate([np.asarray(a) for _, _, a in pipe(t, voice=voice, speed=1.0)])
        sf.write(out / f"{i}.wav", np.concatenate([np.zeros(int(0.3 * SR)), audio, np.zeros(int(TAIL * SR))]), SR)


def duration(f):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(f)]))


def mux(media, tmp, out):
    parts = []
    for i, s in enumerate(SCENES):
        v, a = media / f"{s}.mp4", tmp / f"{i}.wav"
        slow = min(max(duration(a) / duration(v), 1.0), MAX_SLOW)
        hold = max(duration(a) - slow * duration(v), 0) + 0.3
        p = tmp / f"{i}.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(v), "-i", str(a), "-filter_complex",
                        f"[0:v]setpts={slow:.3f}*PTS,fps=60,tpad=stop_mode=clone:stop_duration={hold:.2f}[v];[1:a]apad[a]", "-map", "[v]", "-map", "[a]",
                        "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-c:a", "aac", "-b:a", "160k", str(p)],
                       check=True)
        parts.append(p)
    (tmp / "list.txt").write_text("".join(f"file '{p}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt"), "-c", "copy",
                    "-movflags", "+faststart", str(out)], check=True)
    print(f"wrote {out} ({duration(out):.0f} s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--voice", default="am_michael")
    p.add_argument("--media", type=Path, default=HERE / "media/videos/explainer/1080p60")
    p.add_argument("--out", type=Path, default=HERE.parent / "project_page/assets/explainer.mp4")
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as d:
        speak(sections(), a.voice, Path(d))
        mux(a.media, Path(d), a.out)
