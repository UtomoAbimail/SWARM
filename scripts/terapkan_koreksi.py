# Terapkan koreksi MANUAL dari lembar_cek/lembar_cek.csv ke label per jendela.
#   Masukan : data/label_jendela_v3.csv (label otomatis) + lembar_cek/lembar_cek.csv (diisi tim)
#   Keluaran: data/label_jendela_v4.csv (format sama dengan v3) + ringkasan perubahan di layar
# Aturan:
#   - Baris lembar cek yang kolom koreksinya KOSONG -> label otomatis v3 dipakai apa adanya.
#   - koreksi_mulai / koreksi_selesai diisi -> jendela detik [mulai, selesai) = curang, sisanya netral,
#     berlaku untuk KEDUA kamera (front & side direkam bersamaan). Kalau hanya salah satu diisi, yang lain
#     memakai tebakan. selesai = 16 artinya curang sampai akhir video.
#   - Label folder panitia (kolom 'label') TIDAK diubah (FAQ 30).
# Jalankan dari folder lomba:  python scripts/terapkan_koreksi.py

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def baca_angka(nilai):
    # Kolom koreksi bisa kosong (NaN), berisi tanda '-' (dianggap kosong), atau angka. Kembalikan int atau None.
    if pd.isna(nilai) or str(nilai).strip() in ["", "-"]:
        return None
    return int(float(nilai))


def main():
    label = pd.read_csv(ROOT / "data" / "label_jendela_v3.csv")
    # Utamakan lembar_cek.xlsx (yang diisi di Excel). Kalau tidak ada, pakai lembar_cek.csv.
    # sep=None: otomatis mengenali pemisah ',' atau ';' (Excel bahasa Indonesia sering menyimpan CSV dengan ';').
    path_xlsx = ROOT / "lembar_cek" / "lembar_cek.xlsx"
    if path_xlsx.exists():
        lembar = pd.read_excel(path_xlsx)
        print("Membaca:", path_xlsx.name)
    else:
        lembar = pd.read_csv(ROOT / "lembar_cek" / "lembar_cek.csv", sep=None, engine="python")
        print("Membaca: lembar_cek.csv")

    # 1) Cek isian: angka harus masuk akal sebelum dipakai.
    masalah = []
    koreksi = []
    for _, baris in lembar.iterrows():
        k_mulai = baca_angka(baris["koreksi_mulai"])
        k_selesai = baca_angka(baris["koreksi_selesai"])
        if k_mulai is None and k_selesai is None:
            continue
        mulai = k_mulai if k_mulai is not None else int(baris["mulai_tebakan"])
        selesai = k_selesai if k_selesai is not None else int(baris["selesai_tebakan"])
        # Panduan: 16 = kode "curang sampai video habis". Angka 17/18 (video lebih panjang) artinya sama -> jadikan 16.
        if selesai > 16:
            print(f"  catatan: no {baris['no']} selesai={selesai} dibaca sebagai 16 (sampai habis)")
            selesai = 16
        if not (0 <= mulai < selesai <= 16):
            masalah.append(f"no {baris['no']} (s{baris['subjek']} {baris['perilaku']}): mulai={mulai}, selesai={selesai} tidak valid")
            continue
        oleh = baris["dicek_oleh"] if not pd.isna(baris["dicek_oleh"]) else "-"
        koreksi.append((int(baris["subjek"]), baris["perilaku"], mulai, selesai, oleh))
    if masalah:
        print("ADA ISIAN YANG TIDAK VALID (perbaiki dulu di lembar_cek.csv):")
        for teks in masalah:
            print("  -", teks)
        return

    # 2) Terapkan ke kedua kamera.
    label_baru = label.copy()
    jumlah_berubah = 0
    for subjek, perilaku, mulai, selesai, oleh in koreksi:
        pilih = (label_baru["subjek"] == subjek) & (label_baru["perilaku"] == perilaku)
        detik = label_baru.loc[pilih, "jendela_ke"]
        if selesai >= 16:
            curang = detik >= mulai                          # sampai akhir video (termasuk detik ke-16 dst.)
        else:
            curang = (detik >= mulai) & (detik < selesai)
        lama = label_baru.loc[pilih, "label_jendela"].values
        label_baru.loc[pilih, "label_jendela"] = curang.astype(int).values
        label_baru.loc[pilih, "kelas9"] = np.where(curang, perilaku, "Netral")
        berubah = int((lama != curang.astype(int).values).sum())
        jumlah_berubah += berubah
        print(f"s{subjek:02d} {perilaku}: curang detik {mulai}-{selesai - 1} (oleh {oleh}) -> {berubah} jendela berubah")

    label_baru.to_csv(ROOT / "data" / "label_jendela_v4.csv", index=False)
    print()
    print(f"Pasangan dikoreksi: {len(koreksi)} | total jendela berubah: {jumlah_berubah}")
    print(f"Jendela curang v3: {label['label_jendela'].sum()} -> v4: {label_baru['label_jendela'].sum()}")
    print("Tersimpan: data/label_jendela_v4.csv")


if __name__ == "__main__":
    main()
