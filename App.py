"""악기별 5트랙 자동 분리 서버 (Flask + Demucs htdemucs_6s)

트랙: 보컬 / 베이스 / 기타 / 드럼 / 건반
  - htdemucs_6s 모델은 vocals, drums, bass, guitar, piano, other 6개로 나눕니다.
  - 5트랙 화면을 위해 piano + other(신스·오르간·스트링 등)를 합쳐 '건반' 트랙(keys.wav)으로 만듭니다.

실행:  python app.py   →  브라우저에서 http://127.0.0.1:5000
필요:  pip install flask demucs numpy
"""
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import wave
import webbrowser
from pathlib import Path

import numpy as np
from flask import Flask, abort, jsonify, request, send_from_directory

BASE = Path(__file__).resolve().parent
WORK = BASE / "work"
WORK.mkdir(exist_ok=True)

ALLOWED = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".wma"}
MODEL = "htdemucs_6s"
STEMS = {"vocals", "bass", "guitar", "drums", "keys"}
LABELS = {"vocals": "보컬", "bass": "베이스", "guitar": "기타", "drums": "드럼", "keys": "건반"}

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024  # 300MB

jobs = {}  # job_id -> {status, progress, message, name, created}

# 서버(Render 등)에서 메모리를 아끼려면 환경변수 DEMUCS_SEGMENT=5 처럼 지정 (기본: 모델 기본값)
SEGMENT = os.environ.get("DEMUCS_SEGMENT", "")
KEEP_SECONDS = 60 * 60  # 1시간 지난 작업 폴더는 정리


def cleanup_old_jobs() -> None:
    cutoff = time.time() - KEEP_SECONDS
    for jid, j in list(jobs.items()):
        if j.get("created", 0) < cutoff and j.get("status") in ("done", "error"):
            shutil.rmtree(WORK / jid, ignore_errors=True)
            jobs.pop(jid, None)


def _has_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


def _read_pcm16(path: Path):
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError("16bit WAV만 합칠 수 있습니다.")
        params = w.getparams()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.int32)
    return params, data


def build_keys(folder: Path) -> None:
    """piano.wav + other.wav → keys.wav (건반 트랙)"""
    parts = [p for p in (folder / "piano.wav", folder / "other.wav") if p.exists()]
    if not parts:
        raise FileNotFoundError("건반 트랙을 만들 파일이 없습니다.")
    params, mixed = _read_pcm16(parts[0])
    for p in parts[1:]:
        _, data = _read_pcm16(p)
        n = min(len(mixed), len(data))
        mixed = mixed[:n] + data[:n]
    mixed = np.clip(mixed, -32768, 32767).astype("<i2")
    with wave.open(str(folder / "keys.wav"), "wb") as w:
        w.setnchannels(params.nchannels)
        w.setsampwidth(2)
        w.setframerate(params.framerate)
        w.writeframes(mixed.tobytes())


def run_job(job_id: str, src: Path) -> None:
    job = jobs[job_id]
    out = WORK / job_id / "out"
    cmd = [
        sys.executable, "-m", "demucs",
        "-n", MODEL, "--device", "cpu" if os.environ.get("DEMUCS_CPU") else "cuda" if _has_cuda() else "cpu",
        "-j", "1",
    ]
    if SEGMENT:
        cmd += ["--segment", SEGMENT]
    cmd += ["-o", str(out), str(src)]
    job["status"] = "running"
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        tail = ""
        while True:
            chunk = proc.stderr.read(256)
            if not chunk:
                break
            text = chunk.decode("utf-8", "ignore")
            tail = (tail + text)[-2000:]
            found = re.findall(r"(\d{1,3})%", text)
            if found:
                job["progress"] = min(int(found[-1]), 99)
        proc.wait()

        stem_dir = out / MODEL / src.stem
        if proc.returncode == 0 and (stem_dir / "vocals.wav").exists():
            build_keys(stem_dir)
            job.update(status="done", progress=100)
        else:
            job.update(status="error", message=tail.strip()[-600:] or "분리에 실패했습니다.")
    except Exception as exc:  # noqa: BLE001
        job.update(status="error", message=str(exc))


@app.get("/")
def index():
    return send_from_directory(BASE, "index.html")


@app.post("/upload")
def upload():
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify(error="파일이 없습니다."), 400
    ext = Path(f.filename).suffix.lower()
    if ext not in ALLOWED:
        return jsonify(error="지원하지 않는 형식입니다. (mp3, wav, flac, m4a, ogg, aac)"), 400

    cleanup_old_jobs()
    job_id = uuid.uuid4().hex[:12]
    job_dir = WORK / job_id
    job_dir.mkdir(parents=True)
    src = job_dir / f"song{ext}"  # 한글/특수문자 파일명 문제를 피하려고 이름 고정
    f.save(src)

    jobs[job_id] = {"status": "queued", "progress": 0, "message": "", "name": Path(f.filename).stem, "created": time.time()}
    threading.Thread(target=run_job, args=(job_id, src), daemon=True).start()
    return jsonify(job_id=job_id)


@app.get("/status/<job_id>")
def status(job_id):
    job = jobs.get(job_id)
    if not job:
        abort(404)
    return jsonify(job)


@app.get("/stem/<job_id>/<stem>")
def stem(job_id, stem):
    job = jobs.get(job_id)
    if not job or job["status"] != "done" or stem not in STEMS:
        abort(404)
    folder = WORK / job_id / "out" / MODEL / "song"
    return send_from_directory(
        folder, f"{stem}.wav",
        as_attachment=bool(request.args.get("download")),
        download_name=f"{job['name']}_{LABELS[stem]}.wav",
    )


if __name__ == "__main__":
    # 내 컴퓨터에서 실행: python app.py  (서버에서는 gunicorn이 app:app 을 실행)
    url = "http://127.0.0.1:5000"
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    print(f"서버 시작: {url}")
    app.run(host="127.0.0.1", port=5000, debug=False)