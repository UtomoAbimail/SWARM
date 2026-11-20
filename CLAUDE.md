# Aturan kerja lomba ML (dibaca Claude setiap session)

Baca juga `COMPETITION.md` (metrik, deadline, aturan, noise floor) sebelum mulai kerja.

## Alur (6 langkah)

1. **Data Inspection** -> `DATA_REPORT.md` (+ notebook inspection, dibuat saat dibutuhkan)
   - Jenis data (tabular/teks/gambar/time series/gabungan), file & relasi antar tabel, ukuran, tipe kolom.
   - Target (tipe, distribusi, imbalance), metrik, format submission.
   - Kualitas: missing, duplikat, kolom konstan/kembar, typo kategori,
     **nilai isian palsu** (angka yang sering muncul = missing yang menyamar -> jadikan NaN / flag).
   - Train vs test: split acak / waktu / grup? distribusi sama? entitas muncul di keduanya?
   - Struktur tersembunyi: urutan id, entitas berulang, timestamp.
   - Tutup dengan baseline cepat (LightGBM default) sebagai titik acuan.
2. **Ideate All Approaches** (boleh lama) -> `APPROACHES.md`
   - Ide dari temuan data, checklist keluarga ide (di bawah), riset solusi juara lomba serupa, intuisi user.
   - User yang memilih prioritas.
3. **Kunci Validasi** -> `data/folds.csv`, noise floor di `COMPETITION.md`
   - Skema CV meniru cara test dipisah. Ukur noise floor (baseline 3-5 seed).
   - Setelah dikunci, folds TIDAK diubah sampai akhir.
4. **Perbaikan Data** -> fungsi `clean()` di notebook, dicatat di `experiments.csv`
5. **Loop Naikkan Skor** (70-80% waktu) - lihat di bawah.
6. **Finalisasi** (mulai H-2) -> `SUBMISSION.md`
   - Stop eksplorasi. Pilih 2 submission (CV terbaik + satu yang beda/aman).
   - Notebook final dijalankan ulang dari nol, hasil harus IDENTIK dengan file submission.

## Laporan setiap selesai satu langkah (WAJIB)

Setiap kali satu langkah (1-6) selesai, BERHENTI dan beri laporan ke user sebelum lanjut ke langkah berikutnya.
Untuk langkah 5 (loop), laporan diberikan setiap selesai satu putaran A-F.
Laporan dijelaskan PER BLOK (per cell notebook / per script / per bagian kerja), dengan bahasa sederhana:

```
## Laporan Langkah <n>: <nama langkah>

### Blok 1: <judul singkat>
- Yang dilakukan : apa yang dikerjakan blok ini (bukan kodenya, tapi maksudnya)
- Kenapa         : alasan blok ini perlu
- Hasil          : angka / temuan / plot penting
- Artinya        : apa implikasinya untuk lomba

### Blok 2: ...

### Ringkasan langkah
- Temuan terpenting (maks 5)
- File yang dibuat / diubah
- Keputusan yang diambil + keputusan yang perlu dari user
- Langkah berikutnya yang diusulkan
```

Tunggu persetujuan user sebelum masuk ke langkah berikutnya.

## Loop Naikkan Skor

A. **Diagnosa**: skor per segmen, 100 OOF dengan error terbesar, SHAP pada baris salah, adversarial validation.
   Hasilnya 1-3 hipotesis baru masuk `APPROACHES.md`.
B. **Pilih ide** dari backlog (dampak / biaya), utamakan yang menyasar segmen terburuk.
   4 tuas: data, fitur, model, post-processing.
C. **Implementasi**: SATU perubahan per eksperimen.
D. **Uji**: folds terkunci. Ide fitur/data pakai model acuan yang sama; ide model/blend dibanding blend terbaik.
   Kenaikan di bawah noise floor -> uji ulang dengan lebih banyak seed/repeat sebelum diputuskan.
E. **Putuskan**:
   - naik & konsisten >= 4/5 fold -> PAKAI, jadi baseline baru
   - naik kecil / tidak konsisten -> uji ulang lebih banyak seed; masih ragu -> simpan sebagai kandidat blend
   - turun / sama -> buang, catat alasannya
   - model lemah tapi beda (korelasi OOF < 0.98) -> simpan untuk blend
F. **Catat** satu baris di `experiments.csv` (pakai `src.common.log_experiment`). Kalau dipakai, kembali ke A.
G. **3 ide gagal berturut-turut dari keluarga yang sama** -> tandai keluarga itu jenuh sementara, pindah keluarga,
   laporkan ke user: sudah dicoba apa, sisa ide apa, potensi terbesar mana. User memutuskan arah.

Ritme: diagnosa ulang penuh tiap ~5 putaran. Submit LB maks ~1x/hari hanya untuk cek CV-LB searah, bukan untuk memilih.

## Protokol anti-mentok (WAJIB)

- DILARANG bilang "sudah mentok" / "tidak bisa naik lagi". Ganti dengan laporan status:
  sudah dicoba apa (keluarga apa), sisa ide apa, perkiraan potensi, usulan langkah berikutnya.
- Backlog `APPROACHES.md` minimal 10 ide berstatus "belum". Kalau kurang, tugas Claude menambah lewat diagnosa/riset.
- Kalau memang mendekati plafon, buktikan dengan angka (mis. % baris fitur identik tapi label beda), sebagai informasi, bukan alasan berhenti.
- Yang memutuskan berhenti hanya user, atau waktu (H-2).

### Checklist keluarga ide
| Keluarga | Pertanyaan pemicu |
|---|---|
| Analisis error | Segmen mana paling jelek? kenapa? |
| Perbaikan data | Label salah, nilai isian palsu, duplikat dengan label bertentangan? |
| Entitas berulang | Orang/objek yang sama muncul lagi (di tabel lain, di test, di waktu lain)? |
| Relatif | Dibanding dirinya sendiri? dibanding kelompoknya (kategori x waktu)? |
| Waktu | Tren, peluruhan, "sejak kapan", musim? |
| Reframing | Target bisa dipecah? prediksi di level lain lalu diagregasi? |
| Data tambahan | Pseudo-label, data historis jadi baris latih, data eksternal (kalau boleh)? |
| Model berbeda | GBDT lain, NN (GPU), model khusus segmen tersulit? |
| Post-processing | Blend, kalibrasi, threshold, koreksi per segmen/waktu? |
| Riset | Solusi juara lomba dengan data & metrik serupa? |

## Gaya kode: simple + ada notes (WAJIB)

User masih banyak belajar dan membaca setiap cell secara live, jadi kode harus mudah dibaca:
- Satu langkah per baris. Nama variabel yang jelas (`jumlah_baris`, bukan `n`).
- Pakai `for` loop biasa dan fungsi pandas sederhana. Hindari list comprehension bertingkat, `lambda` di dalam `agg`,
  walrus (`:=`), ternary berantai, dan trik unpacking.
- Setiap blok kecil diberi komentar `#` dalam bahasa Indonesia: apa yang dilakukan dan kenapa.
- Fungsi yang jarang dipakai dijelaskan singkat saat pertama muncul (mis. `groupby`, `merge`, `value_counts`, `pd.cut`).
- Cell panjang dipecah menjadi beberapa cell kecil.
- Simple bukan berarti asal: hasil tetap harus benar dan efisien.

Contoh:
```python
# Hitung rata-rata default per kota.
# groupby = kelompokkan baris berdasarkan kolom 'city', lalu hitung rata-rata 'target' tiap kelompok.
rata_per_kota = train.groupby("city")["target"].mean()
print(rata_per_kota)
```

## Aturan teknis

- **Notebook adalah sumber kebenaran sejak hari pertama.** Fitur ditulis sebagai fungsi di notebook, hasil di-cache ke `features/*.parquet`. Tidak ada perakitan ulang di akhir.
- **Training > ~2 menit dijalankan sebagai script di background** (`scripts/`), bukan di cell. Notebook cukup membaca `oof/` dan `pred/`.
- Semua model menyimpan OOF & prediksi test dengan `src.common.save_oof` (format seragam, nama unik).
- Hanya **1 jalur yang memakai GPU** (RTX 4060 8 GB) dalam satu waktu. Atur `n_jobs` per jalur.
- Notebook Jupyter MCP punya 1 kernel: jangan ada dua session mengedit notebook yang sama. Jalur paralel jalan sebagai script.
- NaN: GBDT (LightGBM/XGBoost) biarkan NaN (+ flag `is_missing_` kalau bermakna). NN/linear: imputasi + flag.
- Encoding yang memakai target (target encoding, fitur label entitas lain) dibuat DI DALAM fold.
- Tidak pernah menaruh token Kaggle / API key di file atau chat.

## Struktur folder

```
COMPETITION.md   metrik, deadline, aturan, noise floor, skema CV
DATA_REPORT.md   hasil langkah 1
APPROACHES.md    backlog ide (langkah 2 + tambahan dari loop)
SUBMISSION.md    submission yang dipilih + alasannya (langkah 6)
experiments.csv  log semua eksperimen
data/            data lomba mentah + folds.csv (jangan diubah)
features/        cache fitur (.parquet)
oof/  pred/      OOF train & prediksi test per model (format seragam)
subs/            file submission
src/common.py    helper: path, metrik, folds, save_oof, log_experiment
scripts/         script training untuk background
*.ipynb          notebook dibuat saat dibutuhkan (lewat Jupyter MCP), di root folder lomba
```
