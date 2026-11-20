# Data Slayer 4.0 — Honest Score, Equal Chance: Exam Cheating Detection

Link        : (Kaggle, diisi user)
Tim         :
Deadline    : (BELUM DIKETAHUI — tanggal + jam + zona waktu)
Mulai finalisasi (H-2):

## Tugas
- Prediksi apa  : apakah satu potongan video ujian (30 frame) berisi perilaku curang atau normal
- Target        : biner, 0 = normal, 1 = cheat
- Metrik        : F1-Macro (rata-rata F1 kelas 0 dan kelas 1) -> METRIC = "f1_macro" di src/common.py
- Format submit : (cek sample_submission.csv — kemungkinan id sequence + label 0/1, BUKAN probabilitas)

## Data (dari halaman lomba)
- Video sintetis 3D (karakter animasi di ruang kelas), 2 kamera: Front & Side.
- Train: 26 subjek x 16 video (2 kategori x 4 perilaku x 2 sudut) = 416 video.
  - Normal (0): Writing Answers, Thinking, Looking Around, Checking Smartwatch
  - Cheat  (1): Looking Under the Desk, Reading Hidden Notes, Repeated Peeking, Using Smartwatch
- Test: folder sequence, tiap sequence 30 frame (1 detik @30 FPS), satu sudut kamera, 1280x720 menurut deskripsi, tapi file test ASLI 640x360 JPG (dicek 2026-11-18; train sudah dikonversi ke 640x360 di features/frames_640).
- Pasangan sulit (mirip tapi beda label): Looking Around vs Repeated Peeking, Checking Smartwatch vs Using Smartwatch.

## Aturan
- Batas submit per hari : 3 (kuota reset 07.00 WIB = 00.00 UTC)
- Pilih berapa submission final : ? (notebook yang dikumpulkan = skor terbaik di LB)
- Dikumpulkan: notebook (.py/.ipynb) + file model, mendekati akhir babak penyisihan
- LB publik dihitung dari berapa % test : ~30% (final = 70% sisanya)
- Kondisi LB (2026-11-17): >= 6 tim skor 1.0000000 di publik dengan 4-6 entries -> lomba ditentukan di private & stabilitas
- BOLEH  : pretrained weights (HF, timm, PyTorch Hub, ImageNet, Kinetics, COCO), fine-tune, frozen encoder /
           feature extraction, YOLO pretrained tanpa fine-tune, ensemble, anotasi manual data TRAIN, GPU cloud
- DILARANG: data eksternal (dataset apa pun selain dari panitia), VLM (lokal/API), zero-shot tanpa training di data train,
           pseudo-labeling, transductive inference / inference memakai data test,
           menggabungkan prediksi sequence test yang mirip / dari video yang sama (FAQ 27), prediksi manual,
           kerja sama antar tim, upload ulang dataset (data wajah, privasi)
- **FAQ 33 (PENTING): label test = perilaku yang BENAR-BENAR terlihat di 30 frame itu.** Sequence netral (mis. menulis)
  dari video cheat berlabel NORMAL (0). Sequence diambil dari seluruh durasi video.
  -> label train per video (folder) SALAH untuk jendela netral di video cheat; harus dibuat label per jendela.
- FAQ 30: anotasi tambahan boleh (alat apa pun), asal ground truth panitia tidak diubah & prosesnya bisa diperiksa.
- FAQ 32: 8 sub-perilaku & angle dari nama file boleh jadi label bantu. FAQ 31: boleh banyak notebook (dikumpulkan zip).
- FAQ 28/29: fitur turunan (pose dll.) boleh disimpan & dipakai ulang asal kode ekstraksi disertakan; boleh training lokal.
- Konsekuensi: setiap sequence test harus diprediksi SENDIRI-SENDIRI. Normalisasi/statistik apa pun hanya dari train.
- Kode harus dijalankan di Kaggle (code competition)? : ?

## Validasi (diisi di langkah 3)
- Skema CV          : 5 fold per SUBJEK, acak seed 42 -> data/folds.csv (kolom subjek, fold). DIKUNCI 2026-11-17.
                      Fold 0: 3,6,7,8,9,20 | 1: 5,13,16,17,19 | 2: 4,12,22,24,26 | 3: 1,2,11,15,21 | 4: 10,14,18,23,25
                      Ambil fold: fold_per_subjek(tabel) di src/common.py (berlaku untuk cara potong jendela apa pun)
- Alasan            : test = ~6 orang baru (langkah 1). Split acak bocor (0.99 vs 0.53).
- Noise floor       : (baseline E001, 5 seed, bagging 0.8) std antar seed = 0.0075, std antar fold = 0.056
                      Simulasi dinilai pada k subjek: 2 subjek std 0.098, 4 subjek std 0.064, 6 subjek std 0.049
                      -> diukur ulang saat baseline pose sudah kuat (noise mengecil kalau skor mendekati 1)
- Kenaikan minimal yang dianggap nyata : > 0.015 (2x std seed) DAN naik di >= 4/5 fold
- LB publik ≈ 2 subjek -> sangat goyang. Jangan memilih model dari LB.
- CV vs LB searah?  : E001 - | E002 CV 0.616 -> LB 0.597 (2026-11-17, searah, selisih dalam noise ±0.1)
                      E009 CV 0.778 (label per jendela v1) -> LB 0.740 (2026-11-17). Label per jendela (FAQ 33) terbukti benar.
                      E015 CV 0.805 (label v3) -> LB 0.762 (2026-11-17, rank 25). Searah; gap CV-LB stabil ±0.04.
                      E019 CV 0.809 (label v3, t=0.40) -> LB 0.761 (2026-11-18). Seri dgn E015 (selisih 0.002, jauh di
                      bawah noise LB ±0.1). E015 tetap acuan; E019 kandidat finalisasi.
                      E026 CV 0.835 (label v4, stacking) -> LB 0.7515 (2026-11-18). CV naik +0.03 tapi LB -0.011 vs E015
                      (masih dalam noise). E026 menebak cheat 23.2% di test (E015 16.2%, label train v4 22%);
                      118 sequence beda vs E015, 112 di antaranya 0->1. 3 titik terakhir CV naik / LB turun tipis -> waspada.
                      E033 (juri label ketat, rate 17.6%) -> LB 0.7450 (2026-11-18). Beda dari E026 HANYA 85 sequence 1->0
                      (jendela tepi segmen) dan LB turun -0.0065 -> jendela tepi itu lebih banyak yang memang curang menurut
                      panitia. Hipotesis "label panitia lebih ketat" DITOLAK; "lebih sedikit menuduh = lebih baik" juga tidak berlaku.
                      E030 (juri TANPA ConvNeXt tangan) -> LB 0.7513 (2026-11-19) = E026 0.7515 -> "model tangan merusak" DITOLAK.
                      Pola: semua JURI (E026/E030/E033) 0.745-0.7515, semua BLEND rata-rata (E015/E019) 0.761-0.762.
                      E031 (RATA-RATA TETAP 4 model yang sama dengan juri E026, t=0.35) CV 0.828 -> LB 0.7736 (2026-11-19)
                      = LB TERBAIK (+0.011 vs E015, +0.022 vs juri E026). Terbukti: juri/stacking overfit ke label kita.
                      KEPUTUSAN: gabungan model = rata-rata sederhana, juri tidak dipakai. CV juri tidak bisa dipercaya untuk memilih.
                      E037 (rata-rata 5 = E031 + video R(2+1)D E036) CV 0.844 -> LB 0.7816 (2026-11-20) = LB TERBAIK (+0.008 vs E031).
                      CV naik +0.015 -> LB naik +0.008: searah. Untuk keluarga RATA-RATA, CV dan LB searah.
                      E039 (E037 dgn video 2 seed) CV 0.8444 -> LB 0.7782 (2026-11-20). Beda hanya 16 sequence (±5 di LB publik)
                      -> -0.0034 = noise. E037 tetap acuan LB; E039 kandidat final (lebih stabil secara teori).
                      E042 (rata-5, ConvNeXt tangan DIGANTI video tangan E040) CV 0.8470 -> LB 0.8293 (2026-11-20) = LB TERBAIK
                      (+0.048 vs E037). CV hanya +0.003 tapi LB +0.048: jauh melebihi perkiraan (47 sequence beda, ~14 di LB).
                      Kemungkinan 2 orang LB publik banyak kasus tangan (kertas/jam). Searah dgn CV, tapi besarnya jangan
                      dianggap berlaku di private LB. Gap CV-LB mengecil: 0.06 -> 0.018.
