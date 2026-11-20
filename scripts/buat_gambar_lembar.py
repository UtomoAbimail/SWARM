# Buat ulang gambar lembar cek: SEMUA detik video ditampilkan (sampai 18 kotak), bukan hanya 16.
# Baris atas = kamera front, baris bawah = side. Bingkai merah = tebakan curang, hijau = tebakan netral.
# Judul tiap baris menuliskan panjang video (jumlah detik).
# Jalankan dari folder lomba:  python scripts/buat_gambar_lembar.py

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "lembar_cek"
JUMLAH_KOTAK = 18                     # video terpanjang = 18 detik


def gambar_pasangan(subjek, perilaku, mulai, selesai, videos):
    baris_gambar = []
    for angle in ["front", "side"]:
        video_id = f"s{subjek:02d}_{angle}_{perilaku}"
        jumlah_detik = int(videos.loc[videos["video_id"] == video_id, "n_frame"].iloc[0]) // 30
        kotak_list = []
        for detik in range(JUMLAH_KOTAK):
            if detik >= jumlah_detik:
                # Video sudah habis -> kotak putih kosong.
                kotak_list.append(np.full((191, 192, 3), 255, np.uint8))
                continue
            gambar = cv2.imread(str(ROOT / "features" / "frames_640" / video_id / f"{detik * 30 + 16:05d}.jpg"))
            gambar = cv2.resize(gambar[30:340, 140:500], (180, 155))
            # selesai >= 16 berarti "sampai video habis".
            if selesai >= 16:
                curang = detik >= mulai
            else:
                curang = mulai <= detik < selesai
            warna = (0, 0, 220) if curang else (0, 170, 0)
            gambar = cv2.copyMakeBorder(gambar, 6, 30, 6, 6, cv2.BORDER_CONSTANT, value=warna)
            cv2.putText(gambar, f"detik {detik}", (40, 186), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            kotak_list.append(gambar)
        judul = np.full((40, JUMLAH_KOTAK * 192, 3), 255, np.uint8)
        if selesai >= 16:
            teks_tebakan = f"curang detik {mulai} s/d habis"
        else:
            teks_tebakan = f"curang detik {mulai} s/d {selesai - 1}"
        cv2.putText(judul, f"{video_id}   (video {jumlah_detik} detik: detik 0-{jumlah_detik - 1} | tebakan: {teks_tebakan})",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 2)
        baris_gambar.append(np.vstack([judul, np.hstack(kotak_list)]))
    return np.vstack(baris_gambar)


if __name__ == "__main__":
    videos = pd.read_csv(ROOT / "data" / "videos.csv")
    # Hanya MEMBACA lembar cek (xlsx kalau ada, kalau tidak csv) untuk tahu tebakan & nama file gambar.
    if (FOLDER / "lembar_cek.xlsx").exists():
        lembar = pd.read_excel(FOLDER / "lembar_cek.xlsx")
    else:
        lembar = pd.read_csv(FOLDER / "lembar_cek.csv")
    baris_panjang = []
    for _, baris in lembar.iterrows():
        gambar = gambar_pasangan(int(baris["subjek"]), baris["perilaku"],
                                 int(baris["mulai_tebakan"]), int(baris["selesai_tebakan"]), videos)
        cv2.imwrite(str(FOLDER / baris["file_gambar"]), gambar, [cv2.IMWRITE_JPEG_QUALITY, 85])
        # Catat baris yang punya video > 16 detik (gambar lamanya terpotong).
        for angle in ["front", "side"]:
            vid = f"s{int(baris['subjek']):02d}_{angle}_{baris['perilaku']}"
            if int(videos.loc[videos["video_id"] == vid, "n_frame"].iloc[0]) // 30 > 16:
                baris_panjang.append(int(baris["no"]))
                break
    print("Gambar dibuat ulang:", len(lembar))
    print("Nomor baris yang videonya > 16 detik (gambar lama terpotong):", sorted(baris_panjang))
