# Ide #42: fine-tune MODEL VIDEO R(2+1)D-18 (torchvision, bobot Kinetics-400, diizinkan FAQ 10) per jendela 30 frame.
# Beda dengan ConvNeXt (per frame): model ini melihat GERAK antar frame -> pola lirikan berulang (Repeated_Peeking).
# - Input  : 16 frame dari jendela (merata dari frame 0..29), crop orang yang SAMA untuk semua frame
#            (gabungan kotak YOLO 30 frame), 160x160
# - Target : 9 kelas (Netral + 8 perilaku) label v4. p(curang) = jumlah prob 4 kelas curang.
# - Augmentasi kuat (ide #43): geser/skala crop, warna per kanal, abu-abu acak, balik waktu TIDAK dipakai.
# - Hasil  : oof/<NAMA>.csv, pred/<NAMA>.csv, features/<NAMA>_oof9.npy, features/<NAMA>_pred9.npy
# Jalankan dari folder lomba:  python scripts/train_video.py <NAMA> [epoch] [seed] [orang/tangan]
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import DATA, FEAT, N_FOLDS, cv_report, fold_per_subjek, save_oof

NAMA = sys.argv[1] if len(sys.argv) > 1 else "e036_video_r2p1d"
EPOCH = int(sys.argv[2]) if len(sys.argv) > 2 else 5
# Seed: 0 = run pertama (E036). Seed lain -> acakan berbeda (bobot kepala baru, urutan data, augmentasi) untuk dirata-rata.
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0
# Mode crop: "orang" (seluruh badan, E036/E038) atau "tangan" (area kedua siku & pergelangan, diperbesar,
# untuk objek kecil: kertas contekan & jam tangan -> Reading_Hidden_Notes / Using_Smartwatch).
MODE_CROP = sys.argv[4] if len(sys.argv) > 4 else "orang"
UKURAN = 160
JUMLAH_FRAME = 16
FRAME_DIPAKAI = np.round(np.linspace(0, 29, JUMLAH_FRAME)).astype(int)   # 16 frame merata dari 30
# Normalisasi Kinetics (dari bobot torchvision).
RATA = np.array([0.43216, 0.394666, 0.37645], dtype=np.float32)
STD = np.array([0.22803, 0.22145, 0.216989], dtype=np.float32)
PERILAKU_CHEAT = ["Looking_Under_the_Desk", "Reading_Hidden_Notes", "Repeated_Peeking", "Using_Smartwatch"]


class Conv3dLewat2D(nn.Module):
    # Di PC ini nn.Conv3d tidak memakai jalur cepat GPU (1.7 dtk/langkah, GPU menganggur).
    # R(2+1)D hanya punya kernel "ruang" (1,k,k) atau "waktu" (k,1,1), jadi bisa dihitung ulang dengan conv2d
    # yang cepat (0.48 dtk/langkah). Bobot Kinetics dipakai apa adanya; hasil sama (dicek: selisih ~pembulatan).
    def __init__(self, conv):
        super().__init__()
        self.weight = conv.weight
        self.bias = conv.bias
        self.kernel = conv.kernel_size
        self.stride = conv.stride
        self.padding = conv.padding

    def forward(self, x):
        b, c, t, h, w = x.shape
        kt = self.kernel[0]
        st, sh, sw = self.stride
        pt, ph, pw = self.padding
        if kt == 1:
            # Konvolusi RUANG: tiap frame diproses sendiri-sendiri (waktu dilipat ke batch).
            if st > 1:
                x = x[:, :, ::st]
                t = x.shape[2]
            x2 = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
            y = nn.functional.conv2d(x2, self.weight[:, :, 0], self.bias, (sh, sw), (ph, pw))
            y = y.reshape(b, t, y.shape[1], y.shape[2], y.shape[3]).permute(0, 2, 1, 3, 4)
            return y.contiguous()
        # Konvolusi WAKTU (k,1,1): tiap piksel diproses sepanjang waktu (ruang dilipat jadi satu sumbu).
        if sh > 1 or sw > 1:
            x = x[:, :, :, ::sh, ::sw]
            h = x.shape[3]
            w = x.shape[4]
        x2 = x.reshape(b, c, t, h * w)
        y = nn.functional.conv2d(x2, self.weight[:, :, :, :, 0], self.bias, (st, 1), (pt, 0))
        return y.reshape(b, y.shape[1], y.shape[2], h, w)


def ganti_conv3d(model):
    # Ganti semua nn.Conv3d di dalam model dengan Conv3dLewat2D (rekursif ke semua lapisan).
    for nama, anak in model.named_children():
        if isinstance(anak, nn.Conv3d):
            setattr(model, nama, Conv3dLewat2D(anak))
        else:
            ganti_conv3d(anak)
    return model


def kotak_tangan(pose_30):
    # Kotak yang mencakup kedua pergelangan (titik 9, 10) di SEMUA frame jendela, diperbesar 50%.
    # (Siku tidak dipakai: di kamera depan siku kiri-kanan berjauhan -> kotak 241 px ~ setinggi orang, tidak zoom.
    #  Pergelangan saja: kotak depan median 166 px, samping 100 px.)
    # pose = 56 angka per frame: [0:5] kotak orang, lalu 17 titik x (x, y, conf).
    xs = []
    ys = []
    for frame in pose_30:
        for nomor in [9, 10]:
            awal = 5 + nomor * 3
            if frame[awal + 2] > 0.2:
                xs.append(frame[awal])
                ys.append(frame[awal + 1])
    if len(xs) == 0:
        return None
    pusat_x = (max(xs) + min(xs)) / 2
    pusat_y = (max(ys) + min(ys)) / 2
    # Minimal 100 piksel supaya tangan yang diam tetap terlihat dengan sedikit konteks (meja, kertas).
    sisi = max(100.0, (max(xs) - min(xs)) * 1.5, (max(ys) - min(ys)) * 1.5)
    return np.array([pusat_x - sisi / 2, pusat_y - sisi / 2, pusat_x + sisi / 2, pusat_y + sisi / 2])


def kotak_gabungan(pose_30):
    # Kotak yang mencakup orang di SEMUA frame jendela (supaya crop tidak goyang antar frame).
    # Mode "tangan": kotak area tangan (lihat kotak_tangan); kalau tangan tidak terdeteksi -> kotak orang.
    if MODE_CROP == "tangan":
        hasil = kotak_tangan(pose_30)
        if hasil is not None:
            return hasil
    kotak = pose_30[:, 0:4]
    ada = ~np.isnan(kotak[:, 0])
    if ada.sum() == 0:
        return None
    return np.array([kotak[ada, 0].min(), kotak[ada, 1].min(), kotak[ada, 2].max(), kotak[ada, 3].max()])


class DatasetJendela(Dataset):
    def __init__(self, daftar_path, daftar_kotak, daftar_kelas, latih):
        self.daftar_path = daftar_path      # tiap item: list 16 path jpg
        self.daftar_kotak = daftar_kotak    # tiap item: kotak gabungan (4) atau None
        self.daftar_kelas = daftar_kelas
        self.latih = latih

    def __len__(self):
        return len(self.daftar_path)

    def __getitem__(self, i):
        acak = np.random.default_rng() if self.latih else None
        frames = []
        for p in self.daftar_path[i]:
            frames.append(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB))
        tinggi, lebar = frames[0].shape[0], frames[0].shape[1]
        kotak = self.daftar_kotak[i]
        if kotak is None:
            kotak = np.array([0, 0, lebar, tinggi], dtype=np.float32)
        # Crop persegi di sekitar kotak gabungan (diperbesar 10%), sama untuk semua frame.
        pusat_x = (kotak[0] + kotak[2]) / 2
        pusat_y = (kotak[1] + kotak[3]) / 2
        sisi = max(kotak[2] - kotak[0], kotak[3] - kotak[1]) * 1.1
        if acak is not None:
            sisi = sisi * acak.uniform(0.85, 1.15)
            pusat_x = pusat_x + acak.uniform(-0.08, 0.08) * sisi
            pusat_y = pusat_y + acak.uniform(-0.08, 0.08) * sisi
        kiri = int(max(0, pusat_x - sisi / 2))
        atas = int(max(0, pusat_y - sisi / 2))
        kanan = int(min(lebar, pusat_x + sisi / 2))
        bawah = int(min(tinggi, pusat_y + sisi / 2))
        hasil = []
        for gambar in frames:
            potong = cv2.resize(gambar[atas:bawah, kiri:kanan], (UKURAN, UKURAN), interpolation=cv2.INTER_AREA)
            hasil.append(potong)
        klip = np.stack(hasil).astype(np.float32) / 255.0          # (16, H, W, 3)
        if acak is not None:
            # Augmentasi warna SAMA untuk semua frame klip (supaya gerak tidak rusak).
            klip = np.clip((klip - 0.5) * acak.uniform(0.8, 1.2) + 0.5 + acak.uniform(-0.1, 0.1), 0, 1)
            klip = np.clip(klip * acak.uniform(0.8, 1.2, size=3).astype(np.float32), 0, 1)
            if acak.uniform() < 0.2:
                klip = np.repeat(klip.mean(axis=3, keepdims=True), 3, axis=3)
        klip = (klip - RATA) / STD
        # Bentuk yang diminta model video: (3, waktu, H, W).
        return torch.from_numpy(klip.transpose(3, 0, 1, 2).copy()), self.daftar_kelas[i]


@torch.no_grad()
def prediksi(model, daftar_path, daftar_kotak):
    loader = DataLoader(DatasetJendela(daftar_path, daftar_kotak, [0] * len(daftar_path), latih=False),
                        batch_size=8, num_workers=4)
    hasil = []
    model.eval()
    for x, _ in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            hasil.append(torch.softmax(model(x.cuda()).float(), dim=1).cpu().numpy())
    return np.concatenate(hasil)


def main():
    label = pd.read_csv(DATA / "label_jendela_v4.csv")
    videos = pd.read_csv(DATA / "videos.csv")
    daftar_kelas = sorted(label["kelas9"].unique())
    nomor_kelas = {}
    for i, nama in enumerate(daftar_kelas):
        nomor_kelas[nama] = i
    kolom_cheat = []
    for nama in PERILAKU_CHEAT:
        kolom_cheat.append(nomor_kelas[nama])
    fold_jendela = fold_per_subjek(label)
    print("Model video R(2+1)D-18 | label v4 | crop:", MODE_CROP, "| seed:", SEED, "| kelas:", daftar_kelas, flush=True)

    # Daftar jendela train: 16 path frame + kotak gabungan + kelas.
    pose_video = {}
    for v in videos["video_id"]:
        pose_video[v] = np.load(FEAT / "pose" / f"{v}.npy")
    jendela_path = []
    jendela_kotak = []
    jendela_kelas = []
    for _, baris in label.iterrows():
        awal = baris["jendela_ke"] * 30
        daftar = []
        for f in FRAME_DIPAKAI:
            daftar.append(FEAT / "frames_640" / baris["video_id"] / f"{awal + f + 1:05d}.jpg")
        jendela_path.append(daftar)
        jendela_kotak.append(kotak_gabungan(pose_video[baris["video_id"]][awal:awal + 30]))
        jendela_kelas.append(nomor_kelas[baris["kelas9"]])
    jendela_kelas = np.array(jendela_kelas)

    # Sequence test.
    sub = pd.read_csv(DATA / "sample_submission.csv")
    pose_test = np.load(FEAT / "pose" / "test.npy")
    test_path = []
    test_kotak = []
    for i, id_seq in enumerate(sub["id"]):
        daftar = []
        for f in FRAME_DIPAKAI:
            daftar.append(DATA / "test" / id_seq / f"{f + 1:02d}.jpg")
        test_path.append(daftar)
        test_kotak.append(kotak_gabungan(pose_test[i]))

    oof9 = np.zeros((len(label), len(daftar_kelas)), dtype=np.float32)
    pred9 = np.zeros((len(sub), len(daftar_kelas)), dtype=np.float32)
    mulai = time.time()
    for fold in range(N_FOLDS):
        torch.manual_seed(fold + 100 * SEED)
        model = ganti_conv3d(r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1))
        model.fc = nn.Linear(model.fc.in_features, len(daftar_kelas))   # ganti kepala 400 kelas -> 9 kelas
        model = model.cuda()
        path_model = ROOT / "models" / f"{NAMA}_fold{fold}.pt"
        idx_valid = np.where(fold_jendela == fold)[0]
        if path_model.exists():
            # LANJUT setelah PC mati: fold ini sudah pernah dilatih -> muat bobotnya, cukup prediksi ulang (±2 menit).
            model.load_state_dict(torch.load(path_model))
            oof9[idx_valid] = prediksi(model, [jendela_path[i] for i in idx_valid], [jendela_kotak[i] for i in idx_valid])
            pred9 += prediksi(model, test_path, test_kotak) / N_FOLDS
            lap = cv_report(label["label_jendela"].values[idx_valid], oof9[idx_valid][:, kolom_cheat].sum(axis=1),
                            np.zeros(len(idx_valid), dtype=int))
            print(f"fold {fold} DIMUAT dari {path_model.name} | F1 valid {lap['mean']:.4f}", flush=True)
            del model
            torch.cuda.empty_cache()
            continue
        idx_latih = np.where(fold_jendela != fold)[0]
        ukuran_batch = 8
        langkah_per_epoch = len(idx_latih) // ukuran_batch
        optim = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
        jadwal = torch.optim.lr_scheduler.OneCycleLR(optim, max_lr=1e-4, total_steps=EPOCH * langkah_per_epoch, pct_start=0.1)
        fungsi_loss = nn.CrossEntropyLoss(label_smoothing=0.1)
        skala = torch.amp.GradScaler()
        data_latih = DatasetJendela([jendela_path[i] for i in idx_latih], [jendela_kotak[i] for i in idx_latih],
                                    jendela_kelas[idx_latih], latih=True)
        for epoch in range(EPOCH):
            model.train()
            loader = DataLoader(data_latih, batch_size=ukuran_batch, shuffle=True, num_workers=4, drop_last=True)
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

        # Simpan model SEBELUM prediksi: kalau crash saat prediksi, training fold ini tidak perlu diulang.
        torch.save(model.state_dict(), path_model)
        oof9[idx_valid] = prediksi(model, [jendela_path[i] for i in idx_valid], [jendela_kotak[i] for i in idx_valid])
        pred9 += prediksi(model, test_path, test_kotak) / N_FOLDS
        lap = cv_report(label["label_jendela"].values[idx_valid], oof9[idx_valid][:, kolom_cheat].sum(axis=1),
                        np.zeros(len(idx_valid), dtype=int))
        print(f"fold {fold} F1 valid {lap['mean']:.4f} | {time.time() - mulai:.0f} dtk", flush=True)
        del model
        torch.cuda.empty_cache()

    oof_cheat = oof9[:, kolom_cheat].sum(axis=1)
    pred_cheat = pred9[:, kolom_cheat].sum(axis=1)
    print("CV:", cv_report(label["label_jendela"].values, oof_cheat, fold_jendela), flush=True)
    save_oof(NAMA, label["id"].values, oof_cheat, sub["id"].values, pred_cheat, overwrite=True)
    np.save(FEAT / f"{NAMA}_oof9.npy", oof9)
    np.save(FEAT / f"{NAMA}_pred9.npy", pred9)
    print("SELESAI")


if __name__ == "__main__":
    main()
