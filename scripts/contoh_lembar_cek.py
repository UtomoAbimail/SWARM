# Contoh lembar cek untuk 1 pasangan (subjek, perilaku): baris atas kamera front, baris bawah kamera side.
# Bingkai MERAH = tebakan otomatis "sedang curang", HIJAU = "netral (menulis)".
import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
label = pd.read_csv(ROOT / "data" / "label_jendela_v3.csv")
subjek, perilaku = int(sys.argv[1]), sys.argv[2]
baris_gambar = []
for angle in ["front", "side"]:
    vid = f"s{subjek:02d}_{angle}_{perilaku}"
    data = label[label["video_id"] == vid].sort_values("jendela_ke")
    kotak = []
    for _, b in data.iterrows():
        g = cv2.imread(str(ROOT / "features" / "frames_640" / vid / f"{b['jendela_ke'] * 30 + 16:05d}.jpg"))
        g = cv2.resize(g[30:340, 140:500], (180, 155))
        warna = (0, 0, 220) if b["label_jendela"] == 1 else (0, 170, 0)
        g = cv2.copyMakeBorder(g, 6, 30, 6, 6, cv2.BORDER_CONSTANT, value=warna)
        cv2.putText(g, f"detik {b['jendela_ke']}", (40, 186), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        kotak.append(g)
    while len(kotak) < 16:
        kotak.append(np.full_like(kotak[0], 255))
    judul = np.full((40, 16 * kotak[0].shape[1], 3), 255, np.uint8)
    cv2.putText(judul, f"{vid}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    baris_gambar.append(np.vstack([judul, np.hstack(kotak[:16])]))
out = ROOT / "lembar_cek" / "contoh" / f"s{subjek:02d}_{perilaku}.jpg"
cv2.imwrite(str(out), np.vstack(baris_gambar), [cv2.IMWRITE_JPEG_QUALITY, 85])
print(out)
