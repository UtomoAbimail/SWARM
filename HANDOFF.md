# Serah-terima Data Slayer 4.0 (per 2026-11-20)

Dokumen untuk teman yang melanjutkan. Baca juga `COMPETITION.md` (aturan, kuota, noise floor), `PENJELASAN_MODEL.md`
(penjelasan model dengan bahasa sederhana), `experiments.csv` (log semua eksperimen), `APPROACHES.md` (backlog ide).

## 1. Posisi sekarang

| | |
|---|---|
| Submission terbaik | `subs/e042_rata5_videotangan_t035.csv` = **E042** |
| Skor | CV **0.8470** (fold 0.839 / 0.876 / 0.811 / 0.836 / 0.874), LB publik **0.8293** |
| Isi | rata-rata SEDERHANA (bobot sama) 5 anggota, threshold **0.35** (dipilih dari OOF train) |
| Membuat ulang | `python scripts/rata_final.py` -> harus mencetak "0 baris berbeda" |

5 anggota E042 (semua dilatih dengan label v4, folds terkunci per orang):

| Anggota | Melihat apa | CV sendiri | File |
|---|---|---|---|
| Pose LGBM 9 kelas | titik kerangka YOLO11-pose | 0.788 | `features/juri_S_cache.npz` (dibuat `scripts/juri_varian.py`) |
| ConvNeXt-Tiny badan | foto badan per frame | 0.798 | `features/e020_convnext_v4_*_frame.npy` |
| DINOv2 + logreg | ringkasan gambar beku | 0.717 | `features/juri_S_cache.npz` |
| Video R(2+1)D badan (2 seed dirata-rata = 1 anggota) | GERAK badan, 16 frame | 0.847 | `oof|pred/e036_video_r2p1d.csv` + `e038_video_r2p1d_s1.csv` |
| Video R(2+1)D tangan | GERAK tangan diperbesar | 0.811 | `oof|pred/e040_video_tangan.csv` |

Perjalanan LB: 0.597 (pose, label per video) -> 0.740 (label per jendela) -> 0.762 (+ConvNeXt) -> 0.7736 (rata-rata sederhana)
-> 0.7816 (+video badan) -> **0.8293** (ConvNeXt tangan diganti video tangan).

## 2. Temuan terpenting (bukti ada di experiments.csv)

1. **Label per jendela 1 detik** (FAQ 33: label = perilaku yang terlihat di 30 frame) adalah lompatan terbesar. Menulis di video curang = 0.
   Label yang dipakai sekarang: `data/label_jendela_v4.csv` (v3 otomatis + koreksi manual 39 pasangan).
2. **CV wajib per ORANG** (`data/folds.csv`, jangan diubah). Split acak memberi 0.99 palsu; per orang 0.52 (E001).
3. **Juri/stacking overfit ke label kita.** Semua juri (E026/E030/E033): CV 0.835-0.844 tapi LB 0.745-0.7515.
   Rata-rata sederhana dari model yang SAMA (E031): LB 0.7736. Keputusan: gabungan = rata-rata bobot sama, tanpa bobot dipelajari.
4. **Model video (melihat gerak) mengalahkan model per-frame**: video badan 0.839 vs ConvNeXt 0.798; video tangan 0.811 vs ConvNeXt tangan 0.790.
5. **GANTI lebih baik dari TAMBAH.** Menambah video tangan sebagai anggota ke-6 (E041) gagal (suara "tangan" jadi dobel, recall Repeated_Peeking turun 0.466 -> 0.323).
   Mengganti ConvNeXt tangan dengan video tangan (E042) = terbaik.
6. Untuk keluarga rata-rata, **CV dan LB searah** (E031 -> E037 -> E042). Gap CV-LB mengecil 0.06 -> 0.018.
7. **Label panitia tidak lebih ketat** dari label kita: membuang tuduhan di tepi segmen (E033) menurunkan LB. Rate tebakan curang lebih rendah tidak otomatis lebih baik.
8. **Kelemahan tersisa:** Repeated_Peeking (lirikan kepala halus; recall E039 0.466), pasangan mirip Looking_Around vs Repeated_Peeking
   dan Checking vs Using_Smartwatch. Fold 2-3 (orang 4,12,22,24,26 dan 1,2,11,15,21) paling sulit.

PERINGATAN LB: LB publik hanya ~2 orang. Lonjakan E042 (+0.048 LB dari +0.003 CV) hampir pasti tidak sebesar itu di private.
Per 2026-11-17 sudah ada >= 6 tim skor publik 1.0 -> juara ditentukan di private (70%). Pilih model dari CV, LB hanya cek arah.

## 3. Usulan langkah berikutnya (urut prioritas)

GPU hanya 1 jalur: jalankan ide GPU satu per satu; ide CPU boleh bersamaan. Aturan terima: naik > 0.015 DAN >= 4/5 fold;
di bawah itu = kandidat, uji ulang dengan seed lain.

| # | Ide | Jenis | Biaya | Perkiraan | Catatan |
|---|---|---|---|---|---|
| 1 | **Analisis error E042 per orang x perilaku x kamera + ablasi anggota** (buang 1 anggota bergantian) | CPU | 1-2 jam | menentukan arah | Catat recall per perilaku E042 sebagai acuan resmi. Tentukan anggota mana yang paling layak diganti. |
| 2 | **Video R(2+1)D crop KEPALA** untuk Repeated_Peeking | GPU | ~2.5-3 jam + 30 mnt kode | +0.005-0.015 CV | Mode `kepala` BELUM ada di `train_video.py`: tambah `kotak_kepala()` meniru `kotak_tangan()` (titik 0-4 + bahu 5-6, kotak gabungan 30 frame). Cek gambar crop dulu (lihat contoh `scripts/tes_crop_tangan_video.jpg`). Nilai sebagai PENGGANTI anggota (pilih dari ide 1, jangan otomatis DINOv2: DINOv2 meredam tuduhan berlebih di orang baru, E028). Crop kepala belum pernah diuji sama sekali (CNN maupun video). |
| 3 | **Script inferensi saja + script rata-rata yang bisa ganti anggota** | kode | 1-2 jam | wajib untuk final | `train_video.py` melatih+memprediksi sekaligus; notebook final butuh fungsi inferensi dari `models/*.pt`. Salin `rata_final.py` untuk varian ganti anggota. JANGAN pakai `rata_video.py` untuk ini (selalu memuat ConvNeXt tangan dan menulis nama file tetap `e041_...` -> bisa menimpa). |
| 4 | TTA per sequence untuk model video (subset 16 frame lain: `linspace(0,28,16)` dan `linspace(1,29,16)`, margin crop 1.0/1.2) | GPU inferensi | 20-40 mnt/model | 0-0.003 | Murah, tanpa training. Boleh (hanya frame dari sequence itu sendiri). Pilih ulang threshold dari OOF. |
| 5 | Video TANGAN seed ke-2 | GPU | ~2.5 jam | ~0 CV, stabilitas | `python scripts/train_video.py e044_video_tangan_s1 5 1 tangan`, rata-ratakan dengan e040 jadi 1 anggota. Kandidat submission cadangan. |
| 6 | Threshold per kamera (front/side) | CPU | 1 jam | 0-0.01, risiko overfit | Hanya kalau ide 1 menunjukkan salah tuduh terkumpul di side. Wajib nested CV. Pengklasifikasi angle dilatih di train saja. Bentuk ringan dari "bobot dipelajari" yang sudah terbukti overfit di LB. |
| 7 | Video badan 224px atau 32 frame | GPU | ~5 jam | +0.005-0.01 | Hanya kalau sisa waktu > 2 hari. |

TIDAK disarankan: label Repeated_Peeking lebih ketat (#29, berlawanan dengan bukti E033), spesialis pasangan dalam bentuk juri
(E034, +0.002), model video lain MViT/S3D (biaya rekayasa besar, conv3d lambat di PC ini), menambah anggota yang melihat hal sama.

## 4. Finalisasi (mulai H-2)

1. Isi deadline (tanggal, jam, zona) di `COMPETITION.md` -> tentukan H-2. Setelah H-2 tidak ada eksplorasi/training baru.
2. Pilih 2 submission di `SUBMISSION.md`: UTAMA = CV terbaik yang lolos aturan (sekarang E042);
   CADANGAN = yang berbeda/aman (mis. E039 tanpa video tangan, atau E042 dengan video tangan 2 seed).
3. Notebook final dijalankan ulang dari nol (kernel baru) dan hasil harus IDENTIK dengan file submit (selisih 0 sequence).
   Paling realistis: inference dari bobot `models/*.pt` (melatih ulang semua > 8 jam GPU dan GPU tidak dijamin deterministik).
4. Cek format: 1515 baris, kolom `id,label`, label 0/1. Cek aturan: tanpa pseudo-label, tanpa fit/statistik dari test
   (threshold HANYA dari OOF train; rate test hanya untuk sanity check), tiap sequence diprediksi sendiri (FAQ 27), tanpa VLM/data eksternal.
5. Paket: semua notebook + scripts yang dipakai (`extract_*.py`, `train_*.py`, `juri_varian.py`, `rata_final.py`, `src/common.py`),
   `data/label_jendela_v4.csv` + penjelasan proses anotasi manual (FAQ 30), bobot model.

## 5. Cara menjalankan

Folder kerja: `C:\Users\utomo\kaggle-jupyter\notebooks\dataslayer` (BUKAN `Desktop\DataSlayer`).
Python: `C:\Users\utomo\kaggle-jupyter\.venv\Scripts\python` (punya CUDA torch). Jalankan semua script dari folder lomba.

| Script | Kegunaan | Contoh |
|---|---|---|
| `scripts/rata_final.py` | Membuat ulang / verifikasi E042 | `python scripts/rata_final.py` |
| `scripts/train_video.py` | Model video R(2+1)D. Argumen: `<NAMA> [epoch=5] [seed=0] [orang/tangan]` | `python scripts/train_video.py e040_video_tangan 5 0 tangan > scripts/train_video_e040.log 2>&1` |
| `scripts/train_cnn.py` | ConvNeXt per frame. Argumen: `<NAMA> [epoch] [orang/tangan/kepala] [v3/v4] [biasa/kuat]` | `python scripts/train_cnn.py e020_convnext_v4 4 orang v4` |
| `scripts/juri_varian.py` | Varian juri E027-E033; juga membuat `features/juri_S_cache.npz` (pose9 + DINOv2) | `python scripts/juri_varian.py` |
| `scripts/extract_frames.py`, `extract_pose.py`, `extract_dino.py` | Ekstraksi frame 640x360, pose YOLO11, embedding DINOv2 | `python scripts/extract_pose.py` |
| `scripts/terapkan_koreksi.py` | Koreksi manual lembar cek -> `data/label_jendela_v4.csv` | `python scripts/terapkan_koreksi.py` |
| `src/common.py` | `fold_per_subjek`, `cv_report`, `save_oof`, `log_experiment` | |

## 6. Jebakan teknis

- **Jangan buka game (mis. VALORANT) saat training GPU.** Training video sempat crash 3x. VRAM 8 GB sudah ~7.5 GB terpakai.
- Training video ~2.5 jam. **Resume per fold**: jalankan perintah yang sama, fold yang punya `models/<NAMA>_fold<k>.pt` dimuat ulang.
  Fold yang sedang berjalan saat crash diulang dari awal. Model disimpan sebelum tahap prediksi.
- `nn.Conv3d` sangat lambat di PC ini; `train_video.py` menghitungnya lewat conv2d (`Conv3dLewat2D`, 3.5x lebih cepat, hasil sama). Jangan dihapus.
- Nomor E tidak selalu sama dengan nama file: E018 = file `e017_convnext_tangan` (di catatan disebut "ConvNeXt tangan E017"),
  E024 = file `e020_convnext_v4`, E035 = file `e028_convnext_v4_aug`.
- Kolom `cv_mean` di `experiments.csv` biasanya pada threshold 0.5; catatan sering menyebut CV di threshold terbaik. Jangan dicampur.
  Sejak E020 semua dinilai label v4.
- Test asli 640x360 JPG (deskripsi lomba menulis 1280x720). Crop resolusi penuh tidak mungkin.
- Kuota submit 3/hari (reset 07.00 WIB). Pakai maks ~1/hari untuk cek arah, sisakan kuota hari terakhir.
- Jupyter MCP hanya 1 kernel dan di sesi terakhir gagal tersambung. Training panjang selalu sebagai script di background.

## 7. Pertanyaan terbuka

- Deadline pasti belum tercatat.
- Berapa submission final yang boleh dipilih, dan apakah notebook harus dijalankan di Kaggle (batas waktu inferensi)?
- Aturan panitia untuk jendela campuran/tepi segmen belum pasti (forum/FAQ Kaggle belum dibaca; butuh login).
