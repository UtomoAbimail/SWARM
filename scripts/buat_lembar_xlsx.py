# Ubah lembar_cek/lembar_cek.csv menjadi lembar_cek/lembar_cek.xlsx yang rapi untuk diisi di Excel:
# kolom sudah terpisah, header dibekukan, kolom isian diberi warna kuning, link ke gambar bisa diklik.
# Jalankan dari folder lomba:  python scripts/buat_lembar_xlsx.py

from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "lembar_cek"

lembar = pd.read_csv(FOLDER / "lembar_cek.csv", dtype=str).fillna("")
kolom_isian = ["koreksi_mulai", "koreksi_selesai", "dicek_oleh", "catatan"]
lebar_kolom = {"no": 5, "prioritas": 14, "subjek": 8, "perilaku": 24, "mulai_tebakan": 14, "selesai_tebakan": 15,
               "koreksi_mulai": 14, "koreksi_selesai": 15, "dicek_oleh": 14, "catatan": 35, "alasan": 60, "file_gambar": 40}

wb = Workbook()
ws = wb.active
ws.title = "lembar_cek"
ws.append(list(lembar.columns))
for _, baris in lembar.iterrows():
    nilai = []
    for kolom in lembar.columns:
        isi = baris[kolom]
        # Kolom angka disimpan sebagai angka supaya Excel tidak menganggapnya teks.
        if kolom in ["no", "subjek", "mulai_tebakan", "selesai_tebakan"] and isi != "":
            isi = int(isi)
        nilai.append(isi)
    ws.append(nilai)

kuning = PatternFill("solid", fgColor="FFF59D")
abu = PatternFill("solid", fgColor="E0E0E0")
for nomor_kolom, kolom in enumerate(lembar.columns, start=1):
    huruf = ws.cell(row=1, column=nomor_kolom).column_letter
    ws.column_dimensions[huruf].width = lebar_kolom.get(kolom, 12)
    sel_judul = ws.cell(row=1, column=nomor_kolom)
    sel_judul.font = Font(bold=True)
    sel_judul.fill = kuning if kolom in kolom_isian else abu
    sel_judul.alignment = Alignment(wrap_text=True)
    for nomor_baris in range(2, len(lembar) + 2):
        sel = ws.cell(row=nomor_baris, column=nomor_kolom)
        if kolom in kolom_isian:
            sel.fill = kuning
        if kolom == "file_gambar":
            # Link yang bisa diklik untuk membuka gambar.
            sel.hyperlink = sel.value
            sel.font = Font(color="0563C1", underline="single")

ws.freeze_panes = "A2"
ws.auto_filter.ref = ws.dimensions
wb.save(FOLDER / "lembar_cek.xlsx")
print("Tersimpan:", FOLDER / "lembar_cek.xlsx")
