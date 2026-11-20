# Model temporal kecil (GPU) di atas fitur PER FRAME yang sudah diekstrak:
#   DINOv2 (1536) + pose ternormalisasi (11 titik x [x, y, conf] = 33)  -> 1569 angka per frame
# Target: 9 kelas (Netral + 8 perilaku) dari data/label_jendela_v1.csv (onset per video, FAQ 33).
# p(cheat) = jumlah prob 4 perilaku cheat.
# Latih  : potongan 30 frame ACAK dari video subjek latih (augmentasi posisi), folds terkunci per subjek.
# Nilai  : jendela 30 frame tidak tumpang tindih (sama seperti tabel OOF lain) -> oof/<nama>.csv, pred/<nama>.csv
# Jalankan dari folder lomba:  python scripts/train_temporal.py <nama_eksperimen> [jumlah_seed]

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import DATA, FEAT, N_FOLDS, cv_report, fold_per_subjek, save_oof

NAMA = sys.argv[1] if len(sys.argv) > 1 else "e010_temporal"
JUMLAH_SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 3
PERILAKU_CHEAT = ["Looking_Under_the_Desk", "Reading_Hidden_Notes", "Repeated_Peeking", "Using_Smartwatch"]
EPOCH = 20
CLIP_PER_EPOCH = 6000
UKURAN_BATCH = 128


# ---------------------------- fitur per frame ----------------------------
def pose_ternormalisasi(pose):
    # pose: (n, 56) -> (n, 33): 11 titik atas, x & y relatif tengah bahu dibagi tinggi kotak orang, + conf.
    tinggi = np.nanmedian(pose[:, 3] - pose[:, 1])
    pusat_x = (pose[:, 5 + 5 * 3] + pose[:, 5 + 6 * 3]) / 2
    pusat_y = (pose[:, 5 + 5 * 3 + 1] + pose[:, 5 + 6 * 3 + 1]) / 2
    kolom = []
    for nomor in range(11):
        awal = 5 + nomor * 3
        kolom.append((pose[:, awal] - pusat_x) / tinggi)
        kolom.append((pose[:, awal + 1] - pusat_y) / tinggi)
        kolom.append(pose[:, awal + 2])
    hasil = np.stack(kolom, axis=1)
    return np.nan_to_num(hasil, nan=0.0).astype(np.float32)


def fitur_frame(dino, pose):
    return np.concatenate([dino.astype(np.float32), pose_ternormalisasi(pose)], axis=1)


# ---------------------------- model ----------------------------
class ModelTemporal(nn.Module):
    def __init__(self, jumlah_input, jumlah_kelas, lebar=256):
        super().__init__()
        self.masuk = nn.Sequential(nn.Dropout(0.2), nn.Linear(jumlah_input, lebar), nn.LayerNorm(lebar), nn.GELU())
        # Conv1d melihat beberapa frame bertetangga sekaligus (pola gerak pendek).
        self.konv1 = nn.Conv1d(lebar, lebar, kernel_size=5, padding=2)
        self.konv2 = nn.Conv1d(lebar, lebar, kernel_size=5, padding=4, dilation=2)
        self.aktivasi = nn.GELU()
        self.dropout = nn.Dropout(0.3)
        self.keluar = nn.Linear(lebar * 2, jumlah_kelas)

    def forward(self, x):                      # x: (batch, 30, jumlah_input)
        h = self.masuk(x).transpose(1, 2)      # (batch, lebar, 30)
        h = h + self.aktivasi(self.konv1(h))
        h = h + self.aktivasi(self.konv2(h))
        rata = h.mean(dim=2)
        maks = h.max(dim=2).values             # max: perilaku singkat (mis. sekali menoleh) tetap terlihat
        return self.keluar(self.dropout(torch.cat([rata, maks], dim=1)))


def main():
    label = pd.read_csv(DATA / "label_jendela_v1.csv")
    videos = pd.read_csv(DATA / "videos.csv")
    daftar_kelas = sorted(label["kelas9"].unique())
    nomor_kelas = {nama: i for i, nama in enumerate(daftar_kelas)}
    kolom_cheat = [nomor_kelas[n] for n in PERILAKU_CHEAT]
    onset_video = label.groupby("video_id")["onset"].first()

    # Muat fitur & label per FRAME semua video.
    fitur_video = {}
    kelas_frame_video = {}
    for _, video in videos.iterrows():
        vid = video["video_id"]
        dino = np.load(FEAT / "dino" / f"{vid}.npy")
        pose = np.load(FEAT / "pose" / f"{vid}.npy")
        fitur_video[vid] = fitur_frame(dino, pose)
        kelas = np.full(len(dino), nomor_kelas["Netral"])
        # Writing_Answers seluruhnya Netral (tidak punya onset); video lain: sejak onset = perilakunya.
        if video["perilaku"] != "Writing_Answers":
            onset_frame = int(onset_video[vid] * 30)
            kelas[onset_frame:] = nomor_kelas[video["perilaku"]]
        kelas_frame_video[vid] = kelas
    dino_test = np.load(FEAT / "dino" / "test.npy")
    pose_test = np.load(FEAT / "pose" / "test.npy")
    fitur_test = np.stack([fitur_frame(dino_test[i], pose_test[i]) for i in range(len(dino_test))])

    # Jendela evaluasi (tidak tumpang tindih) - urutan sama dengan label_jendela_v1.csv.
    fitur_jendela = np.stack([fitur_video[v][k * 30:(k + 1) * 30] for v, k in zip(label["video_id"], label["jendela_ke"])])
    fold_jendela = fold_per_subjek(label)
    subjek_video = videos.set_index("video_id")["subjek"]
    fold_video = fold_per_subjek(videos)
    fold_video = dict(zip(videos["video_id"], fold_video))

    oof = np.zeros((len(label), len(daftar_kelas)))
    pred = np.zeros((len(fitur_test), len(daftar_kelas)))
    mulai = time.time()
    for seed in range(JUMLAH_SEED):
        for fold in range(N_FOLDS):
            torch.manual_seed(seed * 100 + fold)
            rng = np.random.default_rng(seed * 100 + fold)
            video_latih = [v for v in videos["video_id"] if fold_video[v] != fold]

            # Standarisasi: rata-rata & std dihitung HANYA dari frame video latih.
            semua_latih = np.concatenate([fitur_video[v] for v in video_latih])
            rata = semua_latih.mean(axis=0)
            std = semua_latih.std(axis=0) + 1e-6
            rata_t = torch.tensor(rata).cuda()
            std_t = torch.tensor(std).cuda()

            model = ModelTemporal(fitur_jendela.shape[2], len(daftar_kelas)).cuda()
            optim = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
            jadwal = torch.optim.lr_scheduler.OneCycleLR(optim, max_lr=1e-3, total_steps=EPOCH * (CLIP_PER_EPOCH // UKURAN_BATCH))
            fungsi_loss = nn.CrossEntropyLoss(label_smoothing=0.1)

            for epoch in range(EPOCH):
                model.train()
                for langkah in range(CLIP_PER_EPOCH // UKURAN_BATCH):
                    # Ambil potongan 30 frame acak; label = kelas mayoritas dalam potongan.
                    batch_x = []
                    batch_y = []
                    for _ in range(UKURAN_BATCH):
                        vid = video_latih[rng.integers(len(video_latih))]
                        awal = rng.integers(0, len(fitur_video[vid]) - 30)
                        batch_x.append(fitur_video[vid][awal:awal + 30])
                        batch_y.append(np.bincount(kelas_frame_video[vid][awal:awal + 30]).argmax())
                    x = (torch.tensor(np.stack(batch_x)).cuda() - rata_t) / std_t
                    x = x + 0.1 * torch.randn_like(x)                     # augmentasi: sedikit noise
                    y = torch.tensor(batch_y).cuda()
                    loss = fungsi_loss(model(x), y)
                    optim.zero_grad()
                    loss.backward()
                    optim.step()
                    jadwal.step()

            # Prediksi jendela validasi & test.
            model.eval()
            with torch.no_grad():
                idx_valid = np.where(fold_jendela == fold)[0]
                xv = (torch.tensor(fitur_jendela[idx_valid]).cuda() - rata_t) / std_t
                oof[idx_valid] += torch.softmax(model(xv), dim=1).cpu().numpy() / JUMLAH_SEED
                xt = (torch.tensor(fitur_test).cuda() - rata_t) / std_t
                pred += torch.softmax(model(xt), dim=1).cpu().numpy() / (JUMLAH_SEED * N_FOLDS)
            print(f"seed {seed} fold {fold} selesai | {time.time() - mulai:.0f} dtk", flush=True)

    oof_cheat = oof[:, kolom_cheat].sum(axis=1)
    pred_cheat = pred[:, kolom_cheat].sum(axis=1)
    laporan = cv_report(label["label_jendela"].values, oof_cheat, fold_jendela)
    print("CV:", laporan, flush=True)
    sub = pd.read_csv(DATA / "sample_submission.csv")
    save_oof(NAMA, label["id"].values, oof_cheat, sub["id"].values, pred_cheat, overwrite=True)
    np.save(FEAT / f"{NAMA}_oof9.npy", oof)
    np.save(FEAT / f"{NAMA}_pred9.npy", pred)
    print("SELESAI")


if __name__ == "__main__":
    main()
