# Fungsi bersama untuk fitur WAJAH & TANGAN (MediaPipe, pretrained, dipakai sebagai pengekstrak fitur saja).
#  - Face Landmarker: sudut kepala (yaw/pitch/roll) + 52 "blendshape" (mis. eyeLookOutLeft = mata melirik ke luar).
#  - Hand Landmarker: 21 titik per tangan (maks 2 tangan).
# Wajah & tangan kecil di gambar 640x360, jadi area kepala & tangan di-CROP lalu DIPERBESAR dulu.
# Posisi kepala & pergelangan diambil dari hasil YOLO-pose (features/pose/*.npy, 56 angka per frame).

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parents[1]
JUMLAH_BLENDSHAPE = 52
# 3 sudut kepala + 1 penanda wajah ketemu + 52 blendshape
JUMLAH_FITUR_WAJAH = 4 + JUMLAH_BLENDSHAPE
# per tangan: 1 penanda + 21 titik x 2 (x, y relatif pergelangan, dibagi ukuran tangan) + ukuran tangan + pusat x,y (relatif crop)
JUMLAH_FITUR_SATU_TANGAN = 1 + 42 + 1 + 2
JUMLAH_FITUR_TANGAN = 2 * JUMLAH_FITUR_SATU_TANGAN


def buat_detektor():
    opsi_wajah = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(ROOT / "models" / "face_landmarker.task")),
        output_face_blendshapes=True, output_facial_transformation_matrixes=True, num_faces=1,
        min_face_detection_confidence=0.3, min_face_presence_confidence=0.3)
    opsi_tangan = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(ROOT / "models" / "hand_landmarker.task")),
        num_hands=2, min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3)
    return vision.FaceLandmarker.create_from_options(opsi_wajah), vision.HandLandmarker.create_from_options(opsi_tangan)


def titik(pose, nomor):
    # Ambil (x, y, conf) titik ke-nomor dari baris pose 56 angka.
    awal = 5 + nomor * 3
    return pose[awal], pose[awal + 1], pose[awal + 2]


def crop_persegi(gambar, pusat_x, pusat_y, sisi, ukuran_keluar):
    # Potong kotak persegi (diisi hitam kalau keluar gambar), lalu perbesar ke ukuran_keluar.
    setengah = sisi / 2
    x1 = int(round(pusat_x - setengah))
    y1 = int(round(pusat_y - setengah))
    x2 = int(round(pusat_x + setengah))
    y2 = int(round(pusat_y + setengah))
    tinggi, lebar = gambar.shape[:2]
    kanvas = np.zeros((y2 - y1, x2 - x1, 3), dtype=np.uint8)
    sx1 = max(0, x1)
    sy1 = max(0, y1)
    sx2 = min(lebar, x2)
    sy2 = min(tinggi, y2)
    if sx2 > sx1 and sy2 > sy1:
        kanvas[sy1 - y1:sy2 - y1, sx1 - x1:sx2 - x1] = gambar[sy1:sy2, sx1:sx2]
    return cv2.resize(kanvas, (ukuran_keluar, ukuran_keluar), interpolation=cv2.INTER_CUBIC)


def crop_kepala(gambar, pose):
    # Pusat = rata-rata titik kepala (hidung, mata, telinga) yang cukup yakin; sisi = 1.6 x lebar bahu (min 60 px).
    xs = []
    ys = []
    for nomor in range(5):
        x, y, c = titik(pose, nomor)
        if c > 0.3:
            xs.append(x)
            ys.append(y)
    if len(xs) == 0:
        return None
    bahu_ki = titik(pose, 5)
    bahu_ka = titik(pose, 6)
    lebar_bahu = abs(bahu_ki[0] - bahu_ka[0])
    tinggi_badan = pose[3] - pose[1]
    sisi = max(60.0, 1.6 * lebar_bahu, 0.45 * tinggi_badan)
    return crop_persegi(gambar, np.mean(xs), np.mean(ys), sisi, 256)


def crop_tangan(gambar, pose):
    # Area yang mencakup kedua pergelangan & siku, diperbesar 40%.
    xs = []
    ys = []
    for nomor in [7, 8, 9, 10]:
        x, y, c = titik(pose, nomor)
        if c > 0.2:
            xs.append(x)
            ys.append(y)
    if len(xs) == 0:
        return None
    sisi = max(80.0, (max(xs) - min(xs)) * 1.4, (max(ys) - min(ys)) * 1.4)
    return crop_persegi(gambar, (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2, sisi, 384)


def sudut_kepala(matriks):
    # Matriks transformasi 4x4 dari MediaPipe -> yaw (kiri/kanan), pitch (atas/bawah), roll (miring), dalam derajat.
    R = np.array(matriks)[:3, :3]
    pitch = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    yaw = np.degrees(np.arctan2(-R[2, 0], np.sqrt(R[2, 1] ** 2 + R[2, 2] ** 2)))
    roll = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return yaw, pitch, roll


def fitur_wajah(detektor_wajah, crop):
    hasil = np.full(JUMLAH_FITUR_WAJAH, np.nan, dtype=np.float32)
    hasil[3] = 0.0
    if crop is None:
        return hasil
    gambar_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    deteksi = detektor_wajah.detect(gambar_mp)
    if len(deteksi.face_landmarks) == 0:
        return hasil
    hasil[0], hasil[1], hasil[2] = sudut_kepala(deteksi.facial_transformation_matrixes[0])
    hasil[3] = 1.0
    for i, kategori in enumerate(deteksi.face_blendshapes[0][:JUMLAH_BLENDSHAPE]):
        hasil[4 + i] = kategori.score
    return hasil


def fitur_tangan(detektor_tangan, crop):
    # Tangan diurutkan dari KIRI ke KANAN di gambar (bukan label kiri/kanan MediaPipe yang bisa tertukar).
    hasil = np.full(JUMLAH_FITUR_TANGAN, np.nan, dtype=np.float32)
    hasil[0] = 0.0
    hasil[JUMLAH_FITUR_SATU_TANGAN] = 0.0
    if crop is None:
        return hasil
    gambar_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    deteksi = detektor_tangan.detect(gambar_mp)
    daftar_tangan = []
    for titik_tangan in deteksi.hand_landmarks:
        koordinat = np.array([[t.x, t.y] for t in titik_tangan], dtype=np.float32)   # 0..1 relatif crop
        daftar_tangan.append(koordinat)
    daftar_tangan = sorted(daftar_tangan, key=lambda k: k[0, 0])[:2]
    for urutan, koordinat in enumerate(daftar_tangan):
        awal = urutan * JUMLAH_FITUR_SATU_TANGAN
        pergelangan = koordinat[0]
        ukuran = np.linalg.norm(koordinat[9] - pergelangan) + 1e-6           # pergelangan -> pangkal jari tengah
        relatif = (koordinat - pergelangan) / ukuran
        hasil[awal] = 1.0
        hasil[awal + 1:awal + 43] = relatif.flatten()
        hasil[awal + 43] = ukuran
        hasil[awal + 44] = pergelangan[0]
        hasil[awal + 45] = pergelangan[1]
    return hasil


def fitur_frame(detektor_wajah, detektor_tangan, gambar, pose):
    return np.concatenate([fitur_wajah(detektor_wajah, crop_kepala(gambar, pose)),
                           fitur_tangan(detektor_tangan, crop_tangan(gambar, pose))])
