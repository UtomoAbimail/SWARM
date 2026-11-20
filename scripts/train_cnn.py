# Fine-tune ConvNeXt-Tiny (bobot ImageNet, diizinkan FAQ 6/10) per FRAME, 9 kelas (Netral + 8 perilaku), label v3.
# - Input  : crop area orang (kotak YOLO, sama seperti extract_dino.py), 224x224
# - Latih  : frame dari video subjek latih (tiap epoch ambil acak 1 dari tiap 5 frame), folds terkunci per subjek
# - Nilai  : per jendela 30 frame, prediksi 10 frame (setiap frame ke-3) -> disimpan prob per frame
#            p(cheat) jendela = rata-rata (jumlah prob 4 kelas cheat) dari 10 frame
# - Hasil  : oof/<NAMA>.csv, pred/<NAMA>.csv, features/<NAMA>_oof_frame.npy (jendela, 10, 9), features/<NAMA>_pred_frame.npy
# Jalankan dari folder lomba:  python scripts/train_cnn.py <NAMA> [epoch]

import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import DATA, FEAT, N_FOLDS, cv_report, fold_per_subjek, save_oof

NAMA = sys.argv[1] if len(sys.argv) > 1 else "e014_convnext"
EPOCH = int(sys.argv[2]) if len(sys.argv) > 2 else 4
# Mode crop: "orang" (seluruh badan, default), "tangan" (area kedua pergelangan & siku, diperbesar),
# atau "kepala" (area kepala + sedikit bahu, diperbesar).
MODE_CROP = sys.argv[3] if len(sys.argv) > 3 else "orang"
# Versi label per jendela yang dipakai: "v3" (otomatis, default) atau "v4" (v3 + koreksi manual lembar cek).
VERSI_LABEL = sys.argv[4] if len(sys.argv) > 4 else "v3"
# Augmentasi: "biasa" (default, seperti E014/E024) atau "kuat" (ide #43: geser/skala crop lebih besar,
# warna per kanal & abu-abu acak -> model tidak menghafal warna baju / penampilan orang).
AUG = sys.argv[5] if len(sys.argv) > 5 else "biasa"
JITTER_SKALA = 0.1
JITTER_GESER = 0.05
if AUG == "kuat":
    JITTER_SKALA = 0.2
    JITTER_GESER = 0.1
UKURAN = 224
RATA = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PERILAKU_CHEAT = ["Looking_Under_the_Desk", "Reading_Hidden_Notes", "Repeated_Peeking", "Using_Smartwatch"]
FRAME_DINILAI = list(range(0, 30, 3))        # 10 frame per jendela saat menilai


def crop_orang(gambar, kotak, acak=None):
    # Crop persegi di sekitar kotak orang (diperbesar 15%). Saat latih: geser & skala sedikit acak (augmentasi).
    x1, y1, x2, y2 = kotak
    if np.isnan(x1):
        return gambar
    pusat_x = (x1 + x2) / 2
    pusat_y = (y1 + y2) / 2
    sisi = max(x2 - x1, y2 - y1) * 1.15
    if acak is not None:
        sisi = sisi * acak.uniform(1 - JITTER_SKALA, 1 + JITTER_SKALA)
        pusat_x = pusat_x + acak.uniform(-JITTER_GESER, JITTER_GESER) * sisi
        pusat_y = pusat_y + acak.uniform(-JITTER_GESER, JITTER_GESER) * sisi
    kiri = int(max(0, pusat_x - sisi / 2))
    atas = int(max(0, pusat_y - sisi / 2))
    kanan = int(min(gambar.shape[1], pusat_x + sisi / 2))
    bawah = int(min(gambar.shape[0], pusat_y + sisi / 2))
    return gambar[atas:bawah, kiri:kanan]


def crop_tangan(gambar, pose, acak=None):
    # Crop persegi yang mencakup kedua pergelangan (titik 9, 10) & siku (7, 8) dari YOLO-pose, diperbesar 40%.
    # pose = 56 angka: [0:5] kotak orang, lalu 17 titik x (x, y, conf).
    xs = []
    ys = []
    for nomor in [7, 8, 9, 10]:
        awal = 5 + nomor * 3
        if pose[awal + 2] > 0.2:
            xs.append(pose[awal])
            ys.append(pose[awal + 1])
    if len(xs) == 0:
        return crop_orang(gambar, pose[0:4], acak)
    pusat_x = (max(xs) + min(xs)) / 2
    pusat_y = (max(ys) + min(ys)) / 2
    sisi = max(80.0, (max(xs) - min(xs)) * 1.4, (max(ys) - min(ys)) * 1.4)
    if acak is not None:
        sisi = sisi * acak.uniform(1 - JITTER_SKALA, 1 + JITTER_SKALA)
        pusat_x = pusat_x + acak.uniform(-JITTER_GESER, JITTER_GESER) * sisi
        pusat_y = pusat_y + acak.uniform(-JITTER_GESER, JITTER_GESER) * sisi
    kiri = int(max(0, pusat_x - sisi / 2))
    atas = int(max(0, pusat_y - sisi / 2))
    kanan = int(min(gambar.shape[1], pusat_x + sisi / 2))
    bawah = int(min(gambar.shape[0], pusat_y + sisi / 2))
    return gambar[atas:bawah, kiri:kanan]


def crop_kepala(gambar, pose, acak=None):
    # Crop persegi di sekitar KEPALA (hidung, mata, telinga = titik 0-4) dari YOLO-pose, untuk menangkap
    # arah kepala yang halus (Repeated_Peeking = kepala menoleh pelan lalu ditahan).
    # Ukuran crop ikut lebar bahu (titik 5, 6) supaya sedikit bahu ikut terlihat -> arah kepala relatif ke badan.
    xs = []
    ys = []
    for nomor in [0, 1, 2, 3, 4]:
        awal = 5 + nomor * 3
        if pose[awal + 2] > 0.2:
            xs.append(pose[awal])
            ys.append(pose[awal + 1])
    if len(xs) == 0:
        return crop_orang(gambar, pose[0:4], acak)
    pusat_x = (max(xs) + min(xs)) / 2
    pusat_y = (max(ys) + min(ys)) / 2
    # Lebar bahu (kalau kedua bahu terdeteksi); di kamera samping bahu bertumpuk -> pakai batas minimum.
    lebar_bahu = 0.0
    if pose[5 + 5 * 3 + 2] > 0.2 and pose[5 + 6 * 3 + 2] > 0.2:
        lebar_bahu = abs(pose[5 + 5 * 3] - pose[5 + 6 * 3])
    sisi = max(90.0, lebar_bahu * 1.3, (max(xs) - min(xs)) * 2.5)
    pusat_y = pusat_y + sisi * 0.1          # geser sedikit ke bawah supaya leher & bahu ikut masuk
    if acak is not None:
        sisi = sisi * acak.uniform(1 - JITTER_SKALA, 1 + JITTER_SKALA)
        pusat_x = pusat_x + acak.uniform(-JITTER_GESER, JITTER_GESER) * sisi
        pusat_y = pusat_y + acak.uniform(-JITTER_GESER, JITTER_GESER) * sisi
    kiri = int(max(0, pusat_x - sisi / 2))
    atas = int(max(0, pusat_y - sisi / 2))
    kanan = int(min(gambar.shape[1], pusat_x + sisi / 2))
    bawah = int(min(gambar.shape[0], pusat_y + sisi / 2))
    return gambar[atas:bawah, kiri:kanan]


class DatasetFrame(Dataset):
    def __init__(self, daftar_path, daftar_kotak, daftar_kelas, latih):
        self.daftar_path = daftar_path
        self.daftar_kotak = daftar_kotak
        self.daftar_kelas = daftar_kelas
        self.latih = latih

    def __len__(self):
        return len(self.daftar_path)

    def __getitem__(self, i):
        acak = np.random.default_rng() if self.latih else None
        gambar = cv2.cvtColor(cv2.imread(str(self.daftar_path[i])), cv2.COLOR_BGR2RGB)
        if MODE_CROP == "tangan":
            gambar = crop_tangan(gambar, self.daftar_kotak[i], acak)
        elif MODE_CROP == "kepala":
            gambar = crop_kepala(gambar, self.daftar_kotak[i], acak)
        else:
            gambar = crop_orang(gambar, self.daftar_kotak[i][0:4], acak)
        gambar = cv2.resize(gambar, (UKURAN, UKURAN), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        if self.latih:
            # augmentasi warna sederhana: terang & kontras sedikit berubah
            gambar = np.clip((gambar - 0.5) * acak.uniform(0.8, 1.2) + 0.5 + acak.uniform(-0.1, 0.1), 0, 1)
            if AUG == "kuat":
                # Warna tiap kanal (R, G, B) dikali acak sendiri-sendiri -> warna baju/kulit berubah.
                gambar = np.clip(gambar * acak.uniform(0.8, 1.2, size=3).astype(np.float32), 0, 1)
                # 20% gambar dijadikan abu-abu (warna hilang sama sekali).
                if acak.uniform() < 0.2:
                    abu = gambar.mean(axis=2, keepdims=True)
                    gambar = np.repeat(abu, 3, axis=2)
        gambar = (gambar - RATA) / STD
        return torch.from_numpy(gambar.transpose(2, 0, 1)), self.daftar_kelas[i]


@torch.no_grad()
def prediksi(model, daftar_path, daftar_kotak):
    loader = DataLoader(DatasetFrame(daftar_path, daftar_kotak, [0] * len(daftar_path), latih=False),
                        batch_size=128, num_workers=8)
    hasil = []
    model.eval()
    for x, _ in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            hasil.append(torch.softmax(model(x.cuda()).float(), dim=1).cpu().numpy())
    return np.concatenate(hasil)


def main():
    label = pd.read_csv(DATA / f"label_jendela_{VERSI_LABEL}.csv")
    print("Label:", VERSI_LABEL, "| crop:", MODE_CROP, "| aug:", AUG, flush=True)
    videos = pd.read_csv(DATA / "videos.csv")
    daftar_kelas = sorted(label["kelas9"].unique())
    nomor_kelas = {nama: i for i, nama in enumerate(daftar_kelas)}
    kolom_cheat = [nomor_kelas[n] for n in PERILAKU_CHEAT]
    fold_jendela = fold_per_subjek(label)
    fold_video = dict(zip(videos["video_id"], fold_per_subjek(videos)))

    # Daftar SEMUA frame train yang punya label (frame di dalam jendela): path, kotak orang, kelas, video.
    pose_video = {v: np.load(FEAT / "pose" / f"{v}.npy") for v in videos["video_id"]}
    frame_path = []
    frame_kotak = []
    frame_kelas = []
    frame_video = []
    for _, baris in label.iterrows():
        for f in range(30):
            nomor = baris["jendela_ke"] * 30 + f
            frame_path.append(FEAT / "frames_640" / baris["video_id"] / f"{nomor + 1:05d}.jpg")
            frame_kotak.append(pose_video[baris["video_id"]][nomor])          # 56 angka pose (kotak + 17 titik)
            frame_kelas.append(nomor_kelas[baris["kelas9"]])
            frame_video.append(baris["video_id"])
    frame_path = np.array(frame_path)
    frame_kotak = np.array(frame_kotak)
    frame_kelas = np.array(frame_kelas)
    frame_fold = np.array([fold_video[v] for v in frame_video])
    frame_ke = np.tile(np.arange(30), len(label))
    dinilai = np.isin(frame_ke, FRAME_DINILAI)

    # Frame test yang dinilai (10 per sequence).
    sub = pd.read_csv(DATA / "sample_submission.csv")
    pose_test = np.load(FEAT / "pose" / "test.npy")
    test_path = []
    test_kotak = []
    for i, id_seq in enumerate(sub["id"]):
        for f in FRAME_DINILAI:
            test_path.append(DATA / "test" / id_seq / f"{f + 1:02d}.jpg")
            test_kotak.append(pose_test[i, f])

    oof_frame = np.zeros((len(label), len(FRAME_DINILAI), len(daftar_kelas)), dtype=np.float32)
    pred_frame = np.zeros((len(sub), len(FRAME_DINILAI), len(daftar_kelas)), dtype=np.float32)
    mulai = time.time()
    rng = np.random.default_rng(42)
    for fold in range(N_FOLDS):
        torch.manual_seed(fold)
        model = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=True, num_classes=len(daftar_kelas),
                                  drop_path_rate=0.1).cuda()
        idx_latih_semua = np.where(frame_fold != fold)[0]
        langkah_per_epoch = (len(idx_latih_semua) // 5) // 64
        optim = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.05)
        jadwal = torch.optim.lr_scheduler.OneCycleLR(optim, max_lr=2e-4, total_steps=EPOCH * langkah_per_epoch, pct_start=0.1)
        fungsi_loss = nn.CrossEntropyLoss(label_smoothing=0.1)
        skala = torch.amp.GradScaler()

        for epoch in range(EPOCH):
            model.train()
            # Tiap epoch: acak 1/5 frame latih (frame tetangga sangat mirip, jadi tidak perlu semua).
            idx_epoch = rng.choice(idx_latih_semua, size=langkah_per_epoch * 64, replace=False)
            loader = DataLoader(DatasetFrame(frame_path[idx_epoch], frame_kotak[idx_epoch], frame_kelas[idx_epoch], latih=True),
                                batch_size=64, shuffle=True, num_workers=8, drop_last=True, persistent_workers=False)
            total_loss = 0.0
            for x, y in loader:
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = fungsi_loss(model(x.cuda(non_blocking=True)), y.cuda(non_blocking=True))
                optim.zero_grad()
                skala.scale(loss).backward()
                skala.step(optim)
                skala.update()
                jadwal.step()
                total_loss += loss.item()
            print(f"fold {fold} epoch {epoch} loss {total_loss / langkah_per_epoch:.4f} | {time.time() - mulai:.0f} dtk", flush=True)

        # Nilai: jendela fold validasi (10 frame tiap jendela) & test.
        idx_valid_frame = np.where((frame_fold == fold) & dinilai)[0]
        prob_valid = prediksi(model, frame_path[idx_valid_frame], frame_kotak[idx_valid_frame])
        idx_valid_jendela = np.where(fold_jendela == fold)[0]
        oof_frame[idx_valid_jendela] = prob_valid.reshape(len(idx_valid_jendela), len(FRAME_DINILAI), -1)
        prob_test = prediksi(model, test_path, test_kotak)
        pred_frame += prob_test.reshape(len(sub), len(FRAME_DINILAI), -1) / N_FOLDS
        lap = cv_report(label["label_jendela"].values[idx_valid_jendela],
                        oof_frame[idx_valid_jendela][:, :, kolom_cheat].sum(axis=2).mean(axis=1),
                        np.zeros(len(idx_valid_jendela), dtype=int))
        print(f"fold {fold} F1 valid {lap['mean']:.4f} | {time.time() - mulai:.0f} dtk", flush=True)
        torch.save(model.state_dict(), ROOT / "models" / f"{NAMA}_fold{fold}.pt")
        del model
        torch.cuda.empty_cache()

    oof_cheat = oof_frame[:, :, kolom_cheat].sum(axis=2).mean(axis=1)
    pred_cheat = pred_frame[:, :, kolom_cheat].sum(axis=2).mean(axis=1)
    print("CV:", cv_report(label["label_jendela"].values, oof_cheat, fold_jendela), flush=True)
    save_oof(NAMA, label["id"].values, oof_cheat, sub["id"].values, pred_cheat, overwrite=True)
    np.save(FEAT / f"{NAMA}_oof_frame.npy", oof_frame)
    np.save(FEAT / f"{NAMA}_pred_frame.npy", pred_frame)
    print("SELESAI")


if __name__ == "__main__":
    main()
