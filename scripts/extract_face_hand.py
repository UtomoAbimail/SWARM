# Ekstraksi fitur WAJAH & TANGAN (MediaPipe) untuk semua frame train & test. CPU, paralel.
# Per frame 148 angka (lihat face_hand_common.py):
#   [0:3] yaw, pitch, roll kepala | [3] wajah terdeteksi | [4:56] 52 blendshape (lirikan mata, dll.)
#   [56:102] tangan pertama (paling kiri) | [102:148] tangan kedua
# Hasil:
#   features/facehand/test.npy          (1515, 30, 148)
#   features/facehand/<video_id>.npy    (n_frame, 148)
# Jalankan dari folder lomba:  python scripts/extract_face_hand.py

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from face_hand_common import ROOT, buat_detektor, fitur_frame

FOLDER_OUT = ROOT / "features" / "facehand"
JUMLAH_PROSES = 10
_detektor = {}


def detektor():
    # Tiap proses membuat detektornya sendiri sekali saja.
    if "wajah" not in _detektor:
        _detektor["wajah"], _detektor["tangan"] = buat_detektor()
    return _detektor["wajah"], _detektor["tangan"]


def proses_video(video_id):
    path_out = FOLDER_OUT / f"{video_id}.npy"
    if path_out.exists():
        return video_id
    wajah, tangan = detektor()
    pose_video = np.load(ROOT / "features" / "pose" / f"{video_id}.npy")
    hasil = []
    for nomor in range(len(pose_video)):
        gambar = cv2.imread(str(ROOT / "features" / "frames_640" / video_id / f"{nomor + 1:05d}.jpg"))
        hasil.append(fitur_frame(wajah, tangan, gambar, pose_video[nomor]))
    np.save(path_out, np.stack(hasil))
    return video_id


def proses_test(nomor_seq):
    # Satu sequence test (30 frame). Dikembalikan, disatukan di proses utama.
    wajah, tangan = detektor()
    sub = pd.read_csv(ROOT / "data" / "sample_submission.csv")
    pose_seq = np.load(ROOT / "features" / "pose" / "test.npy", mmap_mode="r")[nomor_seq]
    hasil = []
    for f in range(30):
        gambar = cv2.imread(str(ROOT / "data" / "test" / sub["id"][nomor_seq] / f"{f + 1:02d}.jpg"))
        hasil.append(fitur_frame(wajah, tangan, gambar, np.array(pose_seq[f])))
    return np.stack(hasil)


if __name__ == "__main__":
    FOLDER_OUT.mkdir(parents=True, exist_ok=True)
    mulai = time.time()
    with Pool(JUMLAH_PROSES) as pool:
        path_test = FOLDER_OUT / "test.npy"
        if not path_test.exists():
            jumlah_test = len(pd.read_csv(ROOT / "data" / "sample_submission.csv"))
            hasil_test = pool.map(proses_test, range(jumlah_test), chunksize=20)
            np.save(path_test, np.stack(hasil_test))
            print(f"test selesai | {time.time() - mulai:.0f} dtk", flush=True)
        videos = pd.read_csv(ROOT / "data" / "videos.csv")
        selesai = 0
        for _ in pool.imap_unordered(proses_video, list(videos["video_id"])):
            selesai += 1
            if selesai % 40 == 0:
                print(f"train {selesai}/{len(videos)} | {time.time() - mulai:.0f} dtk", flush=True)
    print(f"SELESAI dalam {time.time() - mulai:.0f} dtk", flush=True)
