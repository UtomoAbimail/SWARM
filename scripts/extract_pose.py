# Jalankan YOLO11m-pose di SEMUA frame test & train (GPU), simpan hasil mentah.
# Per frame disimpan 56 angka:
#   [0:5]   kotak orang: x1, y1, x2, y2, confidence
#   [5:56]  17 titik tubuh x 3: (x, y, confidence)  -> urutan COCO (0 hidung, ..., 16 pergelangan kaki kanan)
# Koordinat dalam piksel gambar 640x360. Frame tanpa orang terdeteksi = semua NaN.
# Kalau ada >1 orang, dipilih orang dengan kotak TERBESAR (subjek ujian selalu paling dekat kamera).
# Hasil:
#   features/pose/test.npy            shape (1515, 30, 56)
#   features/pose/<video_id>.npy      shape (n_frame, 56) untuk tiap video train
# Jalankan dari folder lomba:  python scripts/extract_pose.py

import time
from pathlib import Path

import numpy as np
import pandas as pd
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
FOLDER_OUT = ROOT / "features" / "pose"
UKURAN_BATCH = 64


def pose_dari_hasil(hasil):
    # Ubah hasil YOLO untuk 1 gambar menjadi 56 angka.
    baris = np.full(56, np.nan, dtype=np.float32)
    if len(hasil.boxes) == 0:
        return baris
    kotak = hasil.boxes.xyxy.cpu().numpy()                 # (jumlah_orang, 4)
    luas = (kotak[:, 2] - kotak[:, 0]) * (kotak[:, 3] - kotak[:, 1])
    pilih = int(np.argmax(luas))                            # orang dengan kotak terbesar
    baris[0:4] = kotak[pilih]
    baris[4] = float(hasil.boxes.conf[pilih])
    titik = hasil.keypoints.data[pilih].cpu().numpy()       # (17, 3) = x, y, conf
    baris[5:56] = titik.flatten()
    return baris


def jalankan_pose(model, daftar_path):
    # Proses daftar gambar per batch, kembalikan array (jumlah_gambar, 56).
    semua = []
    for awal in range(0, len(daftar_path), UKURAN_BATCH):
        batch = [str(p) for p in daftar_path[awal:awal + UKURAN_BATCH]]
        hasil_batch = model(batch, device=0, half=True, verbose=False)
        for hasil in hasil_batch:
            semua.append(pose_dari_hasil(hasil))
    return np.stack(semua)


if __name__ == "__main__":
    FOLDER_OUT.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(ROOT / "models" / "yolo11m-pose.pt"))
    mulai = time.time()

    # 1) TEST: urutan id sama dengan sample_submission.
    path_test = FOLDER_OUT / "test.npy"
    if not path_test.exists():
        sub = pd.read_csv(ROOT / "data" / "sample_submission.csv")
        daftar_path = []
        for id_seq in sub["id"]:
            for nomor in range(1, 31):
                daftar_path.append(ROOT / "data" / "test" / id_seq / f"{nomor:02d}.jpg")
        pose_test = jalankan_pose(model, daftar_path).reshape(len(sub), 30, 56)
        np.save(path_test, pose_test)
        print(f"test selesai: {pose_test.shape} | {time.time() - mulai:.0f} dtk", flush=True)

    # 2) TRAIN: satu file per video (bisa dilanjutkan kalau script terhenti di tengah).
    videos = pd.read_csv(ROOT / "data" / "videos.csv")
    for nomor_video, video_id in enumerate(videos["video_id"]):
        path_out = FOLDER_OUT / f"{video_id}.npy"
        if path_out.exists():
            continue
        daftar_path = sorted((ROOT / "features" / "frames_640" / video_id).glob("*.jpg"))
        np.save(path_out, jalankan_pose(model, daftar_path))
        if nomor_video % 20 == 0:
            print(f"train {nomor_video + 1}/{len(videos)} | {time.time() - mulai:.0f} dtk", flush=True)

    print(f"SELESAI dalam {time.time() - mulai:.0f} dtk")
