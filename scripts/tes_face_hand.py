# Tes cepat fitur wajah & tangan: persentase wajah/tangan terdeteksi di sampel frame train & test,
# kecepatan per frame, dan contoh crop (disimpan sebagai gambar untuk dicek tampilannya).
# Jalankan dari folder lomba:  python scripts/tes_face_hand.py

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from face_hand_common import ROOT, buat_detektor, crop_kepala, crop_tangan, fitur_frame

detektor_wajah, detektor_tangan = buat_detektor()
videos = pd.read_csv(ROOT / "data" / "videos.csv")
rng = np.random.default_rng(0)

# Sampel: 300 frame train (acak dari semua video), 150 frame test.
sampel = []
for _ in range(300):
    baris = videos.iloc[rng.integers(len(videos))]
    nomor = int(rng.integers(0, baris["n_frame"]))
    pose = np.load(ROOT / "features" / "pose" / f"{baris['video_id']}.npy")[nomor]
    sampel.append(("train_" + baris["angle"], ROOT / "features" / "frames_640" / baris["video_id"] / f"{nomor + 1:05d}.jpg", pose))
pose_test = np.load(ROOT / "features" / "pose" / "test.npy")
sub = pd.read_csv(ROOT / "data" / "sample_submission.csv")
for _ in range(150):
    i = int(rng.integers(len(sub)))
    f = int(rng.integers(30))
    sampel.append(("test", ROOT / "data" / "test" / sub["id"][i] / f"{f + 1:02d}.jpg", pose_test[i, f]))

hasil = []
mulai = time.time()
for grup, path, pose in sampel:
    gambar = cv2.imread(str(path))
    fitur = fitur_frame(detektor_wajah, detektor_tangan, gambar, pose)
    hasil.append({"grup": grup, "wajah": fitur[3], "tangan_1": fitur[56], "tangan_2": fitur[56 + 46],
                  "yaw": fitur[0], "pitch": fitur[1]})
lama = time.time() - mulai
tabel = pd.DataFrame(hasil)
print(f"Waktu per frame: {1000 * lama / len(sampel):.1f} ms")
print(tabel.groupby("grup")[["wajah", "tangan_1", "tangan_2"]].mean().round(3))
print(tabel.groupby("grup")[["yaw", "pitch"]].describe().round(1).T)

# Contoh crop kepala & tangan (8 frame) untuk cek tampilan.
lembar = []
for grup, path, pose in sampel[:4] + sampel[300:304]:
    gambar = cv2.imread(str(path))
    kepala = crop_kepala(gambar, pose)
    tangan = crop_tangan(gambar, pose)
    kepala = kepala if kepala is not None else np.zeros((256, 256, 3), np.uint8)
    tangan = cv2.resize(tangan, (256, 256)) if tangan is not None else np.zeros((256, 256, 3), np.uint8)
    lembar.append(np.hstack([kepala, tangan]))
cv2.imwrite(str(ROOT / "scripts" / "tes_face_hand_crop.jpg"), np.vstack([np.hstack(lembar[:4]), np.hstack(lembar[4:])]),
            [cv2.IMWRITE_JPEG_QUALITY, 80])
print("Contoh crop: scripts/tes_face_hand_crop.jpg")
