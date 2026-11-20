# Backlog ide (langkah 2 + tambahan dari loop)

Status: belum / sedang / dipakai / gagal / jenuh. Minimal 10 ide berstatus "belum".
Dampak & biaya: S (kecil) / M / L (besar).
Acuan saat ini: E001 (LGBM fitur piksel mini) CV 0.518 +- 0.035 (~acak). Target realistis: >= 0.95, stabil semua fold.

Tiga masalah inti dari langkah 1 (setiap ide menyasar minimal satu):
- [M1] Generalisasi ke ORANG BARU (split acak 0.99 vs per subjek 0.53 -> model menghafal tampilan)
- [M2] Label jendela berisik (perilaku curang hanya sebagian detik dalam video cheat)
- [M3] Pasangan mirip: Looking_Around vs Repeated_Peeking, Checking_Smartwatch vs Using_Smartwatch

| # | Ide | Keluarga | Alasan / bukti dari data | Dampak | Biaya | Risiko | Status | Exp id |
|---|---|---|---|---|---|---|---|---|
| 1 | **Pose keypoints** (YOLO11-pose COCO, 17 titik) per frame -> koordinat dinormalisasi thd bahu (pusat & lebar bahu) -> fitur jendela: posisi/kecepatan hidung-mata-telinga thd bahu (menunduk, menoleh), jarak pergelangan ke wajah / ke bawah meja, jumlah perubahan arah kepala -> LGBM | model berbeda / fitur | [M1] koordinat tubuh tidak tergantung baju/wajah/latar; perilaku = gerak kepala & tangan | L | M | pose meleset saat tangan di bawah meja / dari samping | dipakai | E002 (0.616) |
| 2 | **Crop orang** dengan bbox YOLO (+margin) sebelum fitur gambar apa pun | perbaikan data | [M1] zoom & posisi kamera beda antar subjek; latar kelas tidak relevan | M | S | bbox goyang antar frame -> pakai bbox gabungan 30 frame | belum | |
| 3 | **Embedding gambar pretrained beku** (DINOv2-S/B atau CLIP ViT-B) per frame dari crop -> pooling waktu (mean, std, max, mean selisih) -> logistic / LGBM | model berbeda | [M1] fitur semantik (tangan di wajah, kepala menunduk) lebih general dari piksel; diizinkan (FAQ 9) | L | M | embedding masih menyimpan identitas orang -> cek gap split acak vs grup | dipakai (dalam blend) | E007, E009 |
| 4 | **Latih 8 kelas perilaku**, p(cheat) = jumlah prob 4 perilaku cheat | reframing | [M3] model dipaksa belajar beda Looking_Around vs Repeated_Peeking secara eksplisit | M | S | kalau ide 6/7 belum ada, 8 kelas ikut berisik | kandidat blend (+0.011, 3/5 fold; uji ulang setelah label dibersihkan) | E003 (0.627) |
| 5 | **Anotasi manual** detik aktif perilaku di 208 video cheat (+ momen menoleh/cek jam di video normal); jendela tidak aktif dibuang / bobot kecil / kelas "netral" | perbaikan data | [M2] timeline subjek 1: Repeated_Peeking aktif hanya ~dtk 7-9, 13-14. Diizinkan (FAQ 11) | L | L (±2-3 jam kerja manual, bisa dibagi tim) | subjektif; anotasi kasar per detik sudah cukup | sedang (lembar cek prioritas, tim) | - |
| 6 | **Pembersihan label otomatis**: latih model -> jendela cheat dengan p sangat rendah di OOF diberi bobot kecil / dibuang, latih ulang (atau multiple-instance learning: label video = max jendela) | perbaikan data | [M2] alternatif murah untuk ide 5 | M | S | bisa membuang jendela cheat yang memang sulit | gagal (penilai terlalu lemah) | E004 |
| 7 | **Jendela tumpang tindih** (stride 5-10 frame) untuk train -> data latih 3-6x lebih banyak | data tambahan | data cuma 416 video; jendela test bisa jatuh di posisi mana saja dalam video | M | S | jendela tetangga hampir identik (aman karena fold per subjek) | belum | |
| 8 | **Model sekuens pada pose** (1D-CNN / GRU / Transformer kecil atas 30 frame x keypoint) | model berbeda | pola "berulang" (Repeated_Peeking) dan "lama vs sebentar" (smartwatch) = pola waktu | M | M | data kecil -> overfit; perlu augmentasi | belum | |
| 9 | **Fine-tune model video pretrained** (VideoMAE-S / X3D-S Kinetics, atau 2D CNN + TSM) pada crop 30 frame, GPU 4060 | model berbeda | paling kuat untuk aksi halus; bobot Kinetics diizinkan (FAQ 10) | L | L | VRAM 8 GB, rawan overfit ke 26 orang; butuh augmentasi kuat | belum | |
| 10 | **Optical flow** (Farneback) di crop: arah gerak dominan kepala (kiri-kanan berulang vs turun) & tangan | waktu / fitur | [M3] Repeated_Peeking = gerak lateral bolak-balik; Looking_Under = gerak ke bawah. Tanpa pretrained | M | M | sensitif ke gerak kamera / tangan menulis | belum | |
| 11 | **Fitur relatif terhadap diri sendiri dalam jendela**: posisi kepala/tangan dikurangi median jendela, amplitudo & frekuensi gerak | relatif | [M1] menghapus postur khas tiap orang (tinggi badan, cara duduk) | M | S | butuh ide 1 dulu | belum | |
| 12 | **Angle (front/side) sebagai fitur** atau model terpisah per angle; angle test ditebak model (mudah) | segmen | fitur pose beda makna di front vs side | S | S | angle salah tebak jarang | belum | |
| 13 | **Deteksi objek COCO** (cell phone, book/kertas, clock) & tangan (pergelangan) dekat wajah sebagai fitur | fitur | Reading_Hidden_Notes = kertas tambahan; smartwatch = pergelangan dekat wajah | S | M | jam tangan terlalu kecil di 640x360 | belum | |
| 14 | **Augmentasi** untuk NN: crop/scale jitter, brightness/kontras, sedikit rotasi, kecepatan temporal (sampling ulang), drop frame | data tambahan | [M1] 26 orang terlalu sedikit untuk NN | M | S | flip horizontal merusak arti angle side -> hindari / uji | belum | |
| 15 | **Optimasi threshold** F1-macro di OOF | post-processing | submission label 0/1; prob mungkin tidak terkalibrasi | S | S | overfit threshold -> pakai threshold global, cek per fold | dipakai (t dari OOF) | E009, E015 |
| 16 | **Blend / ensemble** pose-LGBM + embedding + model video | post-processing | model beda keluarga -> korelasi OOF rendah | M | S | | dipakai | E015 (0.805, LB 0.762) |
| 17 | **TTA per sequence** (crop/scale sedikit beda, rata-rata prob) | post-processing | diizinkan karena hanya 1 sequence (bukan antar-sequence) | S | S | | belum | |
| 19 | **YOLO11x-pose** (lebih akurat, ±2.5x lebih lambat): bandingkan dulu kualitas titik pergelangan di video smartwatch & under-desk | fitur | Checking_Smartwatch akurasi 0.45 (diagnosa E002); fitur pergelangan paling penting | S-M | M | | belum | |
| 20 | **Crop area tangan/pergelangan** (dari keypoint) -> embedding CNN pretrained | fitur | jam tangan & kertas contekan terlalu kecil untuk pose; beda Checking vs Using Smartwatch mungkin di layar jam / lamanya | M | M | | belum | |
| 21 | **Fitur pose dari jendela yang dilatih hanya pada momen aktif** (gabungan ide 5/6 dengan pose) | perbaikan data | Writing_Answers akurasi 0.47: jendela "menulis" di video cheat berlabel 1 mengajari model bahwa menulis = curang | L | S-L | | dipakai (label per jendela FAQ 33) | E006-E011 |
| 22 | **MediaPipe wajah & tangan** (sudut kepala, lirikan mata, 21 titik tangan) dari crop kepala/tangan + pose -> LGBM 9 kelas | model berbeda | FAQ 34: model pretrained sebagai ekstraktor fitur. Wajah hanya 10% terdeteksi di kamera side | M | M | | kandidat blend (+0.014 vs pose, tdk naikkan blend) | E016 (0.765) |
| 23 | **Model head-pose/gaze yang kuat untuk wajah menyamping** (mis. 6DRepNet / L2CS) sebagai pengganti MediaPipe di kamera side | fitur | MediaPipe gagal di side (10%); Repeated_Peeking error terbesar | M | M | cek izin panitia (FAQ 34) | belum | |
| 24 | **Label lunak di batas segmen** (jendela tepat di mulai/selesai = 0.5) | perbaikan data | error tertinggi di sekitar onset (±20%); batas ±1 dtk memang ambigu | S-M | S | | belum | |
| 25 | **ConvNeXt beberapa seed** (2-3) dirata-rata | model | 1 seed; std antar fold kecil tapi varians seed belum diukur | S-M | M (±1 jam/seed GPU) | | belum | |
| 26 | **Model temporal di atas fitur ConvNeXt fine-tune** (embedding per frame -> Conv1d/GRU 30 frame) | waktu | ConvNeXt menilai per frame; Repeated_Peeking = pola gerak | M | M | | belum | |
| 27 | **CNN fine-tune pada crop tangan (zoom)** untuk jam & kertas kecil | fitur | Reading_Hidden_Notes 48% & Using_Smartwatch 34% terlewat (E009) | M | M | | belum | |
| 28 | **Auxiliary target angle (front/side)** saat fine-tune CNN | reframing | FAQ 32: angle boleh jadi label bantu | S | S | | belum | |
| 29 | **Label Repeated_Peeking per detik "sedang menoleh"** (bukan satu segmen panjang): detik menulis di antara lirikan = 0, onset dimajukan. Manual via lembar cek atau otomatis dari puncak gerak kepala (yaw hidung thd bahu) | perbaikan data | Diagnosa 09: RP 65% terlewat di jendela jelas; frame s18 front: detik prob rendah = menulis (FAQ 33 -> label 0), d7 sudah menoleh tapi label 0 | L | S-M | cara panitia melabeli test tidak pasti; cek searah CV-LB | belum | |
| 30 | **Crop tangan resolusi penuh** (frame asli 1280x720, bukan 640) kedua tangan, untuk kertas contekan kecil | fitur | Diagnosa 09: Reading_Hidden_Notes 43% terlewat; fase membaca = menulis sambil pegang kertas kecil di tangan kiri, prob ~0.1 | M-L | M | | belum | |
| 31 | **Fitur "tangan non-tulis memegang sesuatu"** (jarak pergelangan kiri ke kertas/meja, posisi tangan diam terangkat) dari pose | fitur | sama dengan #30, versi murah tanpa CNN | S-M | S | | belum | |
| 32 | **CNN fine-tune pada crop KEPALA** (kepala + sedikit bahu, zoom) untuk arah kepala/mata yang halus | fitur | Diagnosa 2026-11-18 (E019 vs v4): RP aktif 64% terlewat, 198/384 jendela dikira "Netral" oleh ConvNeXt badan; di front RP = kepala menoleh pelan & ditahan 1-2 dtk, amplitudo kecil (±0.2 lebar bahu). Crop kepala memperlihatkan arah mata jelas (scripts/tes_crop_kepala_cnn.jpg) | M-L | M (±1 jam GPU) | | belum (TIDAK pernah dilatih; E023 adalah stacking, bukan crop kepala) | - |
| 33 | **Fitur yaw kepala dalam jendela** (hidung/telinga relatif bahu: nilai awal vs akhir, puncak, lama ditahan) + versi kamera samping (telinga-hidung, bukan lebar bahu) | fitur | Plot yaw: lirikan terlihat di front; di side proxy lebar-bahu rusak (bahu bertumpuk) | S-M | S | baseline yaw beda per orang, tidak boleh pakai jendela lain dari video test | ditunda (2026-11-18: peluang kecil - fitur hidung/telinga sudah ada di pose_v1; user: utamakan ide berpeluang besar) | |
| 34 | **Pisah per subjek: kenapa RP subjek 9/15 mudah (≤17% salah) tapi 2/5/7/8/12/19 hampir 100% salah?** Bandingkan amplitudo lirikan | analisis error | Variasi antar subjek sangat besar | S | S | | belum | |
| 18 | **Segmen terburuk** dari OOF tiap model -> model khusus pasangan sulit (Looking_Around vs Repeated_Peeking) | analisis error | [M3] E001 terburuk: Writing_Answers 0.45, Repeated_Peeking 0.47 | M | M | | belum | |
| 35 | **Stacking prob 9 kelas** (pose9 + ConvNeXt9 + DINOv2) -> logreg/LGBM kecil tingkat 2, di dalam fold, supaya bobot tiap model beda per perilaku | post-processing | Diagnosa 2026-11-18 (E015, label v4, jendela non-batas): 52% salah = RP aktif (214, 70% terlewat) + RHN aktif (113, 45%). Median p di jendela aktif: RP pose 0.45 vs ConvNeXt 0.14 (ConvNeXt buta RP); RHN pose 0.22 vs ConvNeXt 0.58. Blend 0.5/0.5 rata menenggelamkan model yang "melihat" | S-M | S (CPU menit) | OOF tingkat 1 harus dari fold yang sama (sudah) | kandidat (+0.011, 3/5 fold; RP recall 36->47%, Looking_Around salah tuduh 7->12%). Uji ulang dgn ConvNeXt v4 | E023 (experiments.csv) |

## Ideasi mendalam 2026-11-18 malam: gap CV-LB (setelah E026 LB 0.7515)

### Fakta dari diagnosa (tanpa training, hanya baca OOF/pred)
| # | Fakta | Angka |
|---|---|---|
| F1 | Gap LB **bukan kebetulan**. Simulasi: E026 dinilai pada 2 subjek train acak -> skor <= 0.7515 hanya terjadi 0.8% (median 0.850, p5 0.783) | sistematis |
| F2 | Di CV, E026 lebih baik dari E015 di 19/26 subjek; kalah di 2 subjek acak hanya 17% | E026 memang lebih baik *di label kita* |
| F3 | LB turun seiring makin seringnya model menebak "curang" di test: E015 16.2% -> 0.7625, E019 18.3% -> 0.7609, E026 23.2% -> 0.7515 (E009 16.6% -> 0.740, beda label) | 3 titik, searah |
| F4 | E026 menebak curang lebih sering di test (23.2%) daripada di OOF train (20.9%); E015 sebaliknya (16.2% vs 19.4%). Label train v4: 22% curang | stacking bergeser di orang baru |
| F5 | 118 sequence beda E026 vs E015, 112 di antaranya 0->1. Di OOF, E026 menambah salah tuduh Looking_Around (6.6% -> 10.8%) | tambahan "curang" = kandidat salah tuduh |
| F6 | Format test = train (30 frame berurutan 30 FPS, 640x360, gerak/frame sama). Orang asli, ruangan sama | bukan beda format |
| F7 | Animasi antar subjek TIDAK sama (korelasi gerak 0.1-0.5) -> tidak ada "jalan pintas" pencocokan gerak | hipotesis gugur |
| F8 | Adversarial AUC train vs test = 1.0, tapi antar subjek train juga 0.999-1.0 -> hanya efek "orang baru", bukan pergeseran domain | tidak informatif |
| F9 | CV E026 datar: t 0.35 -> 0.843, t 0.50 -> 0.835, t 0.52 (rate test = E015) -> ~0.833 | menaikkan threshold murah di CV |

### Hipotesis penyebab gap (diurutkan dari paling mungkin)
- **H1 Aturan label panitia beda dengan label kita (v3/v4).** Gap konstan ±0.05-0.09 di SEMUA model. Label v4 kita membuat
  CV naik tapi LB tidak -> kita mengoptimalkan ke aturan label kita sendiri. Contoh beda yang mungkin: panitia menandai jendela
  "curang" hanya kalau perilakunya jelas sepanjang jendela (lebih ketat), atau segmen curang lebih pendek dari batas kita.
  Didukung F3: makin banyak tebakan curang -> makin turun.
- **H2 Salah tuduh pada orang baru.** Orang test menoleh/melihat jam secara alami lebih banyak -> Looking_Around/Checking_Smartwatch
  dikira curang (F4, F5). Model yang belajar "gerak = curang" rapuh.
- **H3 Kebetulan 2 subjek LB sulit.** Ditolak sebagian oleh F1 (0.8%), kecuali orang test memang beda jauh dari 26 orang train.

### Ide baru (urut dampak / biaya). Status semua: belum
| # | Ide | Menyasar | Bukti | Dampak | Biaya | Catatan |
|---|---|---|---|---|---|---|
| 36 | **Submit diagnostik: E026 dengan threshold 0.52** (rate test = E015 16%). Kalau LB naik ke >= 0.76 -> masalahnya di jumlah tebakan curang (H1/H2), bukan modelnya | H1/H2 | F3, F9 | L (informasi) | S (1 submit) | threshold final tetap dipilih dari OOF/aturan train, bukan dari distribusi test (transductive dilarang) |
| 37 | **Cari aturan label panitia**: baca ulang FAQ/discussion Kaggle (cara sequence test dipotong & dilabeli: berapa frame perilaku minimal agar jendela = 1?). Lalu ubah aturan label v4 agar sama | H1 | gap konstan semua model | L | S (user baca forum) | paling penting; ≥6 tim skor 1.0 -> aturannya bisa ditebak dengan tepat |
| 38 | **Label "ketat"**: jendela = 1 hanya kalau perilaku curang terlihat >= X% frame (mis. 50/80/100%); jendela campuran = 0 atau dibuang. Latih ulang model cepat (pose9 + DINO, CPU) per varian, bandingkan prediksi rate test | H1 | F3 | M-L | M | butuh start/end per frame (v4 sudah ada) |
| 39 | **Bobot kelas / prior lebih rendah untuk curang** di semua model level-1 (bukan hanya threshold) supaya pola "ragu = normal" | H2 | F4, F5 | M | S | mirip #36 tapi di training |
| 40 | **Juri stacking yang lebih tahan orang baru**: input lebih sedikit (hanya model yang stabil antar subjek), regularisasi lebih kuat, atau rata-rata berbobot tetap per kelas | H2 | F4: hanya E026 yang bergeser ke atas di test | M | S (CPU menit) | cek: rate test vs rate OOF sebagai tanda pergeseran (boleh, karena tidak memakai label test) |
| 41 | **Model khusus pasangan sulit Looking_Around vs Repeated_Peeking** (+ Checking vs Using Smartwatch): biner, dilatih hanya di 2 perilaku itu, dipakai saat model utama ragu | H2 | F5; RP = error terbesar (diagnosa 09) | M | M | = ide #18, sekarang ada bukti |
| 42 | **Fine-tune model video (VideoMAE-S / X3D-S)** pada crop orang 16-30 frame + augmentasi kuat | H2 | per frame CNN tidak melihat "pola waktu"; RP = gerak berulang | L | L (GPU 2-4 jam) | = ide #9; tetap memakai label kita -> lakukan SETELAH #37/#38 |
| 43 | **Augmentasi kuat untuk ConvNeXt** (color jitter, random resized crop, mixup antar subjek) agar tidak menghafal penampilan orang | H2 | AUC antar subjek 1.0 (F8): embedding sangat menyimpan identitas | M | M (GPU ±1 jam) | = ide #14 |
| 44 | **2-3 seed ConvNeXt + TTA per sequence** untuk stabilitas | varians | 1 seed saja sejauh ini | S-M | M | = ide #17/#25 |
| 45 | **Cek kualitas label v4 vs v3 di jendela yang berubah**: lihat ulang 20 jendela yang labelnya berubah v3->v4, apakah konsisten dengan FAQ 33 | H1 | v4 menaikkan CV tapi LB tidak | M | S (lihat gambar) | |

### Status ide #36-#45 (update 2026-11-18 22:30)
- #36 sedang: file `subs/e026_stack_v4_t052_diag.csv` (rate 16.0%), menunggu LB.
- #37 sedang: tidak ada di catatan FAQ proyek; halaman Kaggle butuh login/link -> user.
- #45 selesai: v3->v4 terutama menambah curang di Repeated_Peeking (56 jendela 0->1), RHN/US +/- seimbang. Rate v1 25.1%, v3 21.4%, v4 22.0%.
- #38 gagal: E033 juri label ketat -> LB 0.7450 (< E026 0.7515). Hanya membuang 85 tuduhan di tepi segmen dan LB turun
  -> panitia menghitung tepi segmen sebagai curang (kalau ada beda, label panitia justru LEBIH LONGGAR). Ide baru: #46.
- #46 belum: label LONGGAR (segmen curang +1 dtk di kedua sisi) untuk juri -> kebalikan #38, diuji di LB.
- #39 gagal: E032 bobot kelas = sama dengan menggeser threshold, geser test tetap +0.027.
- #40: E027 C kecil gagal, E028 tanpa DINOv2 gagal (geser naik), E029 tanpa pose gagal, E031 rata-rata tetap = kandidat aman (CV -0.016).
  **E030 tanpa ConvNeXt tangan**: geser +0.026 -> +0.006, CV -0.006 -> `subs/e030_juri_tanpa_tangan_t040.csv`, menunggu LB.
  Per model: tangan E017 prob rata-rata naik +0.024 di test; DINOv2 & E009 justru turun (-0.06).
- #41 kandidat: E034 spesialis pasangan +0.002 (3/5), salah tuduh LA 12.3->10.1%.
- #43 kandidat: E035 ConvNeXt aug kuat CV 0.785 (< E024 0.798, naik 1/5). Di juri sebagai pengganti badan: CV 0.841 (-0.003) dan geser test hilang (+0.026 -> -0.001).
- #42 dipakai: E036 video R(2+1)D badan CV 0.839 -> E037 LB 0.7816; seed ke-2 E038 -> E039. Video crop TANGAN E040 -> E042 LB 0.8293 (TERBAIK).
- #44 sebagian: seed ke-2 video badan (E038) selesai; video tangan baru 1 seed.

Urutan usulan: #37 (cari aturan) + #36 (1 submit diagnostik) dulu karena murah & menentukan arah; lalu #38/#39 tergantung hasil;
#42/#43 setelah label sudah sesuai aturan panitia.

DILARANG (jangan masuk backlog): pseudo-label test, transductive / fit apa pun pada test, menggabungkan sequence test yang mirip (FAQ 27),
VLM, zero-shot tanpa training, data eksternal.

Keluarga: analisis error, perbaikan data, entitas berulang, relatif, waktu, reframing,
data tambahan, model berbeda, post-processing, riset.

## Riset solusi lomba serupa
| Lomba | Kemiripan | Trik utama juara | Bisa dipakai? |
|---|---|---|---|
| State Farm Distracted Driver (Kaggle 2016) | foto perilaku pengemudi, test = ORANG BARU | CV per pengemudi wajib; CNN pretrained fine-tune + augmentasi; crop area relevan. (KNN antar foto test juga dipakai juara -> di sini DILARANG) | ya: ide 2, 3, 9, 14 |
| Google Isolated Sign Language Recognition (Kaggle 2023) | gerak tubuh/tangan pendek dari video, orang baru | landmark (MediaPipe) dinormalisasi -> 1D-CNN + Transformer kecil, augmentasi landmark kuat, ensemble | ya: ide 1, 8, 11, 14 |
| CMI Detect Behavior with Sensor Data (Kaggle 2025) | gestur BFRB vs non-BFRB (biner + 8 gestur target), mirip pasangan sulit | latih multikelas, skor biner dari agregasi kelas; CV grup per subjek; model sekuens + GBDT di-blend | ya: ide 4, 8, 16 |
| Paper deteksi kecurangan ujian (pose + LSTM, berbagai 2019-2024) | domain sama | OpenPose kepala & tangan -> sudut kepala, jarak tangan-wajah -> LSTM/SVM | ya: ide 1, 8, 10 |
| Action recognition umum (Kinetics / VideoMAE) | aksi halus dalam klip pendek | fine-tune backbone video pretrained, sampling 16 frame, mixup | ya: ide 9 (kalau ide 1/3 belum cukup) |
