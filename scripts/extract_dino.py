# Embedding DINOv2 ViT-B/14 (pretrained beku, TIDAK dilatih ulang) untuk SEMUA frame train & test.
# Langkah per frame:
#   1. Crop area orang memakai kotak dari YOLO-pose (features/pose/*.npy), diperbesar 15%, dibuat persegi.
#   2. Resize ke 224x224, normalisasi warna ala ImageNet.
#   3. DINOv2 -> token CLS (768) + rata-rata token patch (768) = 1536 angka, disimpan float16.
# Hasil:
#   features/dino/test.npy          (1515, 30, 1536)
#   features/dino/<video_id>.npy    (n_frame, 1536)
# Jalankan dari folder lomba:  python scripts/extract_dino.py

import os
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import cv2
import numpy as np
import pandas as pd
import timm
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
FOLDER_POSE = ROOT / "features" / "pose"
FOLDER_OUT = ROOT / "features" / "dino"
UKURAN = 224
RATA = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def kotak_persegi(kotak, lebar_gambar=640, tinggi_gambar=360):
    # Perbesar kotak orang 15%, jadikan persegi, lalu jaga supaya tetap di dalam gambar.
    x1, y1, x2, y2 = kotak
    pusat_x = (x1 + x2) / 2
    pusat_y = (y1 + y2) / 2
    sisi = max(x2 - x1, y2 - y1) * 1.15
    kiri = int(max(0, pusat_x - sisi / 2))
    atas = int(max(0, pusat_y - sisi / 2))
    kanan = int(min(lebar_gambar, pusat_x + sisi / 2))
    bawah = int(min(tinggi_gambar, pusat_y + sisi / 2))
    return kiri, atas, kanan, bawah


class DataFrame_(Dataset):
    # Dataset sederhana: daftar (path gambar, kotak orang) -> tensor gambar 3x224x224.
    def __init__(self, daftar_path, daftar_kotak):
        self.daftar_path = daftar_path
        self.daftar_kotak = daftar_kotak

    def __len__(self):
        return len(self.daftar_path)

    def __getitem__(self, i):
        gambar = cv2.imread(str(self.daftar_path[i]))
        gambar = cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB)
        kotak = self.daftar_kotak[i]
        if not np.isnan(kotak[0]):
            kiri, atas, kanan, bawah = kotak_persegi(kotak)
            gambar = gambar[atas:bawah, kiri:kanan]
        gambar = cv2.resize(gambar, (UKURAN, UKURAN), interpolation=cv2.INTER_AREA)
        gambar = (gambar.astype(np.float32) / 255.0 - RATA) / STD
        return torch.from_numpy(gambar.transpose(2, 0, 1))


@torch.no_grad()
def embedding(model, daftar_path, daftar_kotak):
    loader = DataLoader(DataFrame_(daftar_path, daftar_kotak), batch_size=128, num_workers=8)
    hasil = []
    for batch in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            token = model.forward_features(batch.cuda(non_blocking=True))   # (B, 1 + jumlah_patch, 768)
        cls = token[:, 0]
        rata_patch = token[:, 1:].mean(dim=1)
        hasil.append(torch.cat([cls, rata_patch], dim=1).float().cpu().numpy().astype(np.float16))
    return np.concatenate(hasil)


if __name__ == "__main__":
    FOLDER_OUT.mkdir(parents=True, exist_ok=True)
    model = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=UKURAN)
    model = model.cuda().eval()
    mulai = time.time()

    # 1) TEST (urutan = sample_submission).
    path_test = FOLDER_OUT / "test.npy"
    if not path_test.exists():
        sub = pd.read_csv(ROOT / "data" / "sample_submission.csv")
        pose_test = np.load(FOLDER_POSE / "test.npy")
        daftar_path = []
        daftar_kotak = []
        for i, id_seq in enumerate(sub["id"]):
            for nomor in range(30):
                daftar_path.append(ROOT / "data" / "test" / id_seq / f"{nomor + 1:02d}.jpg")
                daftar_kotak.append(pose_test[i, nomor, 0:4])
        emb = embedding(model, daftar_path, daftar_kotak).reshape(len(sub), 30, -1)
        np.save(path_test, emb)
        print(f"test selesai {emb.shape} | {time.time() - mulai:.0f} dtk", flush=True)

    # 2) TRAIN per video (bisa dilanjutkan kalau terhenti). Beberapa video digabung per panggilan supaya GPU sibuk.
    videos = pd.read_csv(ROOT / "data" / "videos.csv")
    sisa = [v for v in videos["video_id"] if not (FOLDER_OUT / f"{v}.npy").exists()]
    for awal in range(0, len(sisa), 8):
        kelompok = sisa[awal:awal + 8]
        daftar_path = []
        daftar_kotak = []
        jumlah_per_video = []
        for video_id in kelompok:
            pose_video = np.load(FOLDER_POSE / f"{video_id}.npy")
            frame = sorted((ROOT / "features" / "frames_640" / video_id).glob("*.jpg"))
            daftar_path.extend(frame)
            daftar_kotak.extend(list(pose_video[:, 0:4]))
            jumlah_per_video.append(len(frame))
        emb = embedding(model, daftar_path, daftar_kotak)
        posisi = 0
        for video_id, jumlah in zip(kelompok, jumlah_per_video):
            np.save(FOLDER_OUT / f"{video_id}.npy", emb[posisi:posisi + jumlah])
            posisi += jumlah
        print(f"train {awal + len(kelompok)}/{len(sisa)} | {time.time() - mulai:.0f} dtk", flush=True)

    print(f"SELESAI dalam {time.time() - mulai:.0f} dtk")
