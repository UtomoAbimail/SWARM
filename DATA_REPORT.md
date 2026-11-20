# Data Report (langkah 1)
Notebook: `01_inspection.ipynb` | Script: `scripts/extract_frames.py`

## Ringkasan 5 menit
- Jenis data : video (orang ASLI, bukan animasi 3D seperti ilustrasi lomba), klasifikasi biner per potongan 1 detik
- Ukuran     : train 416 video .MOV (26 subjek x 8 perilaku x 2 angle, ~16 dtk, ~480 frame, 1280x720, 30 FPS)
               test 1515 sequence x 30 frame JPG **640x360** (bukan 1280x720 seperti deskripsi)
- Target     : `label` 0 = normal / 1 = cheat, seimbang (208 vs 208 video; 3203 vs 3253 jendela)
- Temuan paling penting:
  1. **Test = orang BARU** (~6 subjek, tidak ada di train). Validasi wajib GroupKFold per subjek.
  2. **Perilaku curang hanya terjadi sebagian waktu** dalam video cheat (mis. Repeated Peeking: dtk 0-6 menulis biasa).
     Banyak jendela 1 detik berlabel 1 terlihat seperti menulis biasa -> label jendela "berisik".
  3. **Model gampang menghafal video/orang**: split acak F1 0.99 vs split per subjek 0.53. Fitur piksel mentah tidak general.
  4. Format test berbeda dari video train: 640x360 JPG q95 (4:2:0). Train sudah dikonversi ke format yang sama.
  5. LB publik: banyak tim 1.0 -> soal bisa dipecahkan dengan fitur yang tepat (pose / CNN / model video).

## File & relasi
| File | Rows | Kolom | Kunci | Relasi |
|---|---|---|---|---|
| data/train/<normal\|cheat>/subject_N/<angle>_<Perilaku>.MOV | 416 video | - | path | label dari folder |
| data/test/test_seq_XXXXX/01..30.jpg | 1515 seq | - | id folder | - |
| data/sample_submission.csv | 1515 | id, label | id | urutan = urutan folder test |
| data/videos.csv (buatan kita) | 416 | video_id, subjek, label, angle, perilaku, n_frame | video_id | |
| features/frames_640/<video_id>/*.jpg | 199.957 frame | - | | train dalam format test (13 GB) |
| features/small/*.npy, small_test.npy | | | | frame mini abu-abu 64x36 |

## Tipe kolom
| Kolom | Tipe | Missing % | Unik | Catatan |
|---|---|---|---|---|
| subjek | int | 0 | 26 | 16 video per subjek, lengkap |
| angle | kategori | 0 | 2 | front / side, seimbang |
| perilaku | kategori | 0 | 8 | 4 normal + 4 cheat, masing-masing 52 video |
| n_frame | int | 0 | | 407-558 (13.6-18.6 dtk) |

## Target
- Distribusi / imbalance : seimbang 50/50. Submission = label 0/1 (F1-macro).

## Kualitas data
- Missing : tidak ada video/frame hilang; semua sequence test tepat 30 frame.
- Duplikat : belum dicek antar video (tidak terlihat).
- Kolom konstan / kembar : n/a
- Typo / kategori tidak seragam : tidak ada (nama file konsisten).
- Nilai isian palsu : n/a. Masalah serupa: **label jendela tidak selalu sesuai isi** (perilaku sebagian waktu).
- FPS header 29.97-30.0; jumlah frame header = jumlah frame decode.

## Train vs test
- Cara split : per SUBJEK. Jarak tampilan test->train (rata2 212) setara antar-orang berbeda (191),
  jauh dari dalam-video-sama (24). Hanya 0.1% test mirip video train.
- 1515 seq / 15.5 jendela per video ≈ 98 video ≈ 6 subjek x 16 video.
- Urutan id test diacak (id berdekatan = orang/angle berbeda).
- Adversarial validation formal: belum (perbedaan sudah jelas dari jarak; ulang dengan fitur yang lebih baik nanti).
- ATURAN: menggabungkan prediksi sequence test yang mirip DILARANG (FAQ 27) -> tiap sequence diprediksi sendiri.

## Struktur tersembunyi
- Urutan id : acak, tidak bermakna.
- Entitas berulang : subjek (16 video/orang) -> sumber kebocoran kalau CV tidak per subjek.
- Waktu : di dalam video, perilaku curang muncul di sebagian detik saja (perlu anotasi / multiple-instance).
- Kamera: posisi & zoom angle front sedikit beda antar subjek.

## Baseline cepat (E001)
- Model / setelan : LightGBM default; 173 fitur dari frame mini 64x36 (gerakan antar frame total + grid 3x4, tampilan rata2 16x9);
  jendela 30 frame tidak tumpang tindih (6456 jendela), GroupKFold 5 per subjek (sementara)
- Skor CV (per fold) : 0.518 +- 0.035 (0.491, 0.554, 0.489, 0.567, 0.489) ≈ menebak acak
- Fitur terpenting : tidak bermakna (model menghafal tampilan orang)
- Segmen terburuk : Writing_Answers (0.45), Repeated_Peeking (0.47), Using_Smartwatch (0.49);
  terbaik Looking_Under_the_Desk (0.64)
