# Potong semua video train menjadi frame JPG yang formatnya SAMA dengan test:
#   - resolusi 640x360 (test juga 640x360, padahal video asli 1280x720)
#   - JPG kualitas 95 (diukur dari file test)
# Hasil:
#   features/frames_640/<video_id>/00001.jpg, 00002.jpg, ...
#   features/small/<video_id>.npy   -> semua frame versi mini (abu-abu 64x36) untuk baseline cepat
#   data/videos.csv                 -> daftar video + label + jumlah frame sebenarnya
# Jalankan dari folder lomba:  python scripts/extract_frames.py

from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FOLDER_TRAIN = ROOT / "data" / "train"
FOLDER_FRAME = ROOT / "features" / "frames_640"
FOLDER_MINI = ROOT / "features" / "small"
JUMLAH_PROSES = 12  # berapa video diproses bersamaan


def daftar_video():
    # Kumpulkan semua video train beserta labelnya dari nama folder & file.
    baris = []
    for kategori in ["normal", "cheat"]:
        for folder_subjek in sorted((FOLDER_TRAIN / kategori).iterdir()):
            subjek = int(folder_subjek.name.split("_")[1])
            for file_video in sorted(folder_subjek.glob("*.MOV")):
                angle = file_video.stem.split("_")[0]
                perilaku = file_video.stem[len(angle) + 1:]
                video_id = f"s{subjek:02d}_{angle}_{perilaku}"
                baris.append({
                    "video_id": video_id,
                    "path": str(file_video),
                    "subjek": subjek,
                    "label": 1 if kategori == "cheat" else 0,
                    "angle": angle,
                    "perilaku": perilaku,
                })
    return baris


def proses_satu_video(info):
    folder_out = FOLDER_FRAME / info["video_id"]
    folder_out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(info["path"])
    daftar_mini = []
    nomor = 0
    while True:
        berhasil, frame = cap.read()
        if not berhasil:
            break
        nomor += 1
        # Perkecil ke 640x360 (INTER_AREA = cara perkecil yang halus).
        kecil = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
        # Simpan sebagai JPG kualitas 95, sama seperti test.
        berhasil_encode, isi_jpg = cv2.imencode(".jpg", kecil, [cv2.IMWRITE_JPEG_QUALITY, 95])
        isi_jpg.tofile(str(folder_out / f"{nomor:05d}.jpg"))
        # Versi mini dibuat dari JPG yang sudah di-decode lagi, supaya "rasa kompresinya" sama dengan test.
        hasil_decode = cv2.imdecode(isi_jpg, cv2.IMREAD_GRAYSCALE)
        daftar_mini.append(cv2.resize(hasil_decode, (64, 36), interpolation=cv2.INTER_AREA))
    cap.release()
    np.save(FOLDER_MINI / f"{info['video_id']}.npy", np.stack(daftar_mini))
    info["n_frame"] = nomor
    print(f"selesai {info['video_id']}: {nomor} frame", flush=True)
    return info


if __name__ == "__main__":
    FOLDER_FRAME.mkdir(parents=True, exist_ok=True)
    FOLDER_MINI.mkdir(parents=True, exist_ok=True)
    semua_video = daftar_video()
    print("Jumlah video:", len(semua_video), flush=True)
    with Pool(JUMLAH_PROSES) as pool:
        hasil = pool.map(proses_satu_video, semua_video)
    tabel = pd.DataFrame(hasil).drop(columns=["path"])
    tabel.to_csv(ROOT / "data" / "videos.csv", index=False)
    print("Total frame:", tabel["n_frame"].sum())
    print("SELESAI")
