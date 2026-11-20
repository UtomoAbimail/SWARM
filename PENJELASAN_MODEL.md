

## 0. Istilah dasar dulu

| Istilah | Arti sederhana |
|---|---|
| **Sequence / jendela** | Potongan video 30 frame (= 1 detik). Test berisi 1515 sequence. Di train, tiap video kita potong jadi jendela-jendela 30 frame. |
| **Label 0 / 1** | 0 = normal, 1 = curang. Yang harus kita tebak untuk tiap sequence test. |
| **9 kelas** | "Netral" + 8 perilaku (4 normal: Writing_Answers, Thinking, Looking_Around, Checking_Smartwatch; 4 curang: Looking_Under_the_Desk, Reading_Hidden_Notes, Repeated_Peeking, Using_Smartwatch). Model diajari 9 kelas, lalu p(curang) = jumlah peluang 4 kelas curang. Analogi: lebih mudah belajar "ini orang sedang melihat jam" daripada langsung "ini curang", karena tiap perilaku punya ciri sendiri. |
| **Probabilitas (prob)** | Angka 0 sampai 1: seberapa yakin model bahwa jendela itu curang. 0.9 = sangat yakin curang. |
| **Threshold (t)** | Batas untuk mengubah prob jadi 0/1. Prob >= t -> 1 (curang). t kecil (0.35) = gampang menuduh; t besar (0.52) = hanya menuduh kalau yakin. t dipilih dari data train (OOF), tidak boleh dari test. |
| **F1-macro** | Metrik lomba. F1 dihitung dua kali: sekali untuk kelas "normal", sekali untuk kelas "curang", lalu dirata-rata. Analogi: guru menilai murid dari dua ujian, matematika dan bahasa, nilai akhir = rata-rata keduanya. Jadi model yang selalu menebak "normal" tetap jelek, karena nilai "curang"-nya 0. F1 sendiri menyeimbangkan dua kesalahan: **salah tuduh** (normal ditebak curang) dan **terlewat** (curang ditebak normal). |
| **CV (cross-validation)** | Ujian latihan di rumah. 26 orang train dibagi 5 kelompok (fold). Model dilatih pakai 4 kelompok, diuji di kelompok ke-5 yang orangnya belum pernah dilihat. Diulang 5 kali. Skor CV = rata-rata 5 ujian itu. Pembagian kelompok dikunci di `data/folds.csv`. |
| **OOF (out-of-fold)** | Tebakan model untuk tiap jendela train, dibuat saat jendela itu sedang jadi "ujian" (model belum pernah melihatnya). Dipakai untuk menilai CV dan melatih juri. |
| **LB (leaderboard)** | Ujian sebenarnya di Kaggle. LB publik hanya ~30% test (≈ 2 orang), jadi sangat goyang (±0.1). |
| **Fine-tune** | Mengambil model yang sudah pintar melihat gambar umum (dilatih di jutaan foto ImageNet), lalu melatih ulang sedikit supaya pintar di tugas kita. Analogi: dokter umum yang ikut kursus singkat jadi spesialis. |
| **Beku (frozen)** | Model pretrained dipakai apa adanya, tidak dilatih ulang. Hanya diambil "ringkasan angka"-nya (embedding). |

---

## 1. Label per jendela (v1, v3, v4) – kenapa penting

**Masalahnya (FAQ 33):** panitia menilai test berdasarkan perilaku yang BENAR-BENAR terlihat di 30 frame itu.
Video "Repeated_Peeking" tidak berisi orang melirik terus selama 15 detik; sebagian besar waktunya dia menulis biasa.
Kalau semua jendela di video curang kita beri label 1, model belajar "menulis = curang". Salah besar.

Analogi: foto album liburan berjudul "Pantai". Tidak semua foto di album itu foto pantai; ada foto di bandara dan di mobil.
Kalau kita bilang ke anak kecil "semua foto ini adalah pantai", dia akan mengira bandara = pantai.

Jadi kita membuat label sendiri **per jendela**:

| Versi | Cara membuat | Rate curang di train | Dipakai di |
|---|---|---|---|
| (lama) per video | Semua jendela ikut label video | 50% | E001-E004 (CV ±0.6) |
| **v1** | Cari "titik mulai" (onset) perilaku per video memakai DINOv2: sebelum onset = netral (0), sesudah = curang (1) | 25.1% | E006-E010 |
| **v3** | Segmen netral -> aktif -> netral (perilaku bisa berhenti lagi), kamera depan & samping digabung | 21.4% | E011-E019, ConvNeXt E014 |
| **v4** | v3 + koreksi manual 39 pasangan video lewat lembar cek (`lembar_cek/`, `scripts/terapkan_koreksi.py`). Terutama menambah 56 jendela curang di Repeated_Peeking | 22.0% | E020 ke atas, juri E026 |

Bukti label per jendela benar: begitu dipakai (E009), LB naik dari 0.597 (E002) ke 0.740.
Catatan penting: skor CV dengan label berbeda **tidak bisa dibandingkan langsung** (ujiannya beda kunci jawaban).
Karena itu di `experiments.csv` selalu ditulis "CV dinilai label v…".

Notebook: `07_labels.ipynb`.

---

## 2. Diagram alur keseluruhan

```mermaid
flowchart LR
    V[Video / sequence 30 frame<br/>640x360] --> Y[YOLO11-pose<br/>kotak orang + 17 titik tubuh]
    Y --> P[Fitur pose jendela] --> M1[Pose LGBM 9 kelas]
    Y --> C1[Crop orang] --> D[DINOv2 beku] --> M2[Logistic regression]
    C1 --> M3[ConvNeXt badan<br/>fine-tune]
    Y --> C2[Crop tangan] --> M4[ConvNeXt tangan<br/>fine-tune]
    Y --> C3[Crop kepala & tangan] --> MP[MediaPipe wajah/tangan] --> M5[LGBM wajah+tangan]
    P --> SP[Spesialis pasangan sulit]
    M1 --> J{Juri stacking<br/>logreg}
    M2 --> J
    M3 --> J
    M4 --> J
    SP -. opsional E034 .-> J
    J --> T[Threshold] --> S[submission 0/1]
```

Versi teks (kalau mermaid tidak tampil):

```
video 30 frame
   |
   +--> YOLO-pose (kotak orang + 17 titik) --+--> fitur pose -----------> Pose LGBM ----------+
   |                                         +--> crop orang --> DINOv2 beku --> logreg -----+
   |                                         +--> crop orang --> ConvNeXt badan -------------+--> JURI --> threshold --> 0/1
   |                                         +--> crop tangan --> ConvNeXt tangan ------------+
   |                                         +--> crop kepala/tangan --> MediaPipe --> LGBM   (kandidat, tidak masuk juri)
```

Langkah persiapan (dipakai semua model):
- `scripts/extract_frames.py` – memotong video train jadi JPG 640x360 kualitas 95, **sama persis** dengan format test.
- `scripts/extract_pose.py` – YOLO11m-pose di semua frame (GPU). Menyimpan kotak orang + 17 titik tubuh per frame.
  Kalau ada lebih dari 1 orang, diambil yang kotaknya paling besar (subjek paling dekat kamera).

---

## 3. Model satu per satu

### Model 1 – Pose LGBM (kerangka tubuh -> pohon keputusan)

- **Input**: 17 titik tubuh dari YOLO11-pose (hidung, mata, telinga, bahu, siku, pergelangan, ...) di 30 frame.
  Koordinat dinormalisasi terhadap bahu (pusat & lebar bahu) supaya tinggi badan / jarak kamera tidak berpengaruh.
  Dari situ dibuat fitur jendela: posisi & kecepatan kepala relatif bahu (menunduk, menoleh), jarak pergelangan ke wajah,
  tangan di bawah meja, dll.
- **Cara kerja (analogi)**: seperti pelatih senam yang hanya melihat **stik figur** (gambar orang dari lidi), bukan foto.
  Lalu LightGBM = ratusan pertanyaan ya/tidak bertingkat ("kepala turun lebih dari X? tangan kiri dekat wajah?"),
  dan jawaban ratusan pohon kecil itu dijumlahkan. Dilatih 9 kelas, dirata-rata 3-5 seed.
- **Kelebihan**: tidak peduli baju, wajah, warna kulit, latar -> cocok untuk orang baru. Paling peka ke **gerak kepala**
  (Repeated_Peeking: median prob 0.45 vs ConvNeXt 0.14). CPU, cepat.
- **Kelemahan**: tidak bisa melihat **benda kecil** (jam tangan, kertas contekan). Titik meleset saat tangan di bawah meja
  atau dari kamera samping (bahu bertumpuk). Checking vs Using_Smartwatch sulit.
- **Skor**: E002 (biner, label per video) CV 0.616 -> LB 0.597 | E008 (9 kelas, v1) CV 0.764 | E011 (v3) 0.752 | E020 (v4) 0.775.
- **File**: `scripts/extract_pose.py`, `05_pose.ipynb` (fitur pose_v1 & training), `scripts/train_lgb.py` (template LGBM background),
  `oof/` & `pred/` dengan nama e0xx_*.

### Model 2 – DINOv2 + logistic regression (foto -> ringkasan angka -> garis pemisah)

- **Input**: crop area orang (kotak YOLO diperbesar 15%, persegi, 224x224) di tiap frame.
- **Cara kerja**: DINOv2 ViT-B/14 adalah model pretrained yang **tidak dilatih ulang**. Ia mengubah setiap foto jadi
  1536 angka ("sidik jari" isi gambar). 30 frame diringkas jadi rata-rata + simpangan baku. Lalu logistic regression
  (model paling sederhana: mencari "garis" terbaik yang memisahkan curang vs normal) dengan regularisasi kuat (C=0.002).
  Analogi: orang yang sudah melihat jutaan foto dan bisa mendeskripsikan foto apa pun dengan kata-kata kunci; kita hanya
  mengajari asisten kecil "kalau kata kuncinya begini, berarti curang".
- **Kelebihan**: murah (ekstraksi sekali, latih logreg hitungan detik), melihat isi gambar (bukan hanya kerangka),
  cara pandangnya **beda** dari pose (korelasi OOF 0.61) -> bagus untuk digabung. Di test justru meredam tuduhan (stabil).
- **Kelemahan**: sidik jarinya juga menyimpan **identitas orang** (siapa orangnya, bajunya) -> rawan menghafal 26 orang.
  Skor sendirian paling rendah. Tidak berubah dengan label lebih baik (v1/v3/v4 semua ±0.715).
- **Skor**: E007 (v1) 0.719 | E012 (v3) 0.722 | E021 (v4) 0.714.
- **File**: `scripts/extract_dino.py`, `06_dino.ipynb`, `features/dino/`.

### Model 3 – ConvNeXt-Tiny fine-tune, crop orang (melihat foto per frame)

- **Input**: crop orang 224x224 dari frame satu per satu (bukan video). Saat menilai jendela: 10 frame (tiap frame ke-3)
  diprediksi, lalu prob curangnya **dirata-rata**.
- **Cara kerja**: ConvNeXt-Tiny (pretrained ImageNet-22k) dilatih ulang 4 epoch untuk menebak 9 kelas dari satu foto.
  Analogi: dokter umum yang ikut kursus singkat jadi "spesialis pengawas ujian", tapi ia hanya diberi **foto**, bukan video.
  Karena 10 foto dirata-rata, ia seperti pengawas yang mengintip 10 kali dalam 1 detik dan menjawab berdasarkan suara terbanyak.
- **Augmentasi** (gambar latih diacak sedikit supaya model tidak menghafal):
  - **biasa** (E014/E024): crop digeser ±5% dan diskala ±10%, terang & kontras diubah sedikit.
  - **kuat** (argumen ke-5 = `kuat`, ide #43, sedang dilatih di sesi utama): geser ±10%, skala ±20%, warna tiap kanal R/G/B
    dikali acak sendiri-sendiri (warna baju/kulit berubah), dan 20% gambar dijadikan abu-abu.
    Tujuannya: model dipaksa melihat **pose dan benda**, bukan "orang berbaju merah ini suka curang".
    Analogi: latihan mengenali teman dengan memakai kacamata hitam dan topi berbeda-beda.
- **Kelebihan**: model tunggal paling stabil (std antar fold 0.014), bisa melihat benda kecil yang terlihat (kertas,
  meja, posisi tangan) -> kuat di Reading_Hidden_Notes (median prob 0.58 vs pose 0.22). Pandangan beda dari pose (korelasi 0.62).
- **Kelemahan**: **buta waktu** – satu foto tidak bisa membedakan "melirik sekali" vs "melirik berulang".
  Repeated_Peeking sering dikira Netral (198/384 jendela). Butuh GPU (±1 jam).
- **Skor**: E014 (v3) 0.775 | E024 (v4) 0.798. Augmentasi kuat: belum ada hasil (file `e028_convnext_v4_aug`).
- **File**: `scripts/train_cnn.py` (argumen: `<NAMA> [epoch] [orang|tangan|kepala] [v3|v4] [biasa|kuat]`),
  log `scripts/train_cnn_e0xx.log`. Hasil: `oof/e014_convnext.csv`, `oof/e020_convnext_v4.csv` (= E024, nama file lama),
  `features/<NAMA>_oof_frame.npy` (prob tiap frame).

### Model 4 – ConvNeXt crop tangan (zoom ke tangan)

- **Input**: crop **area kedua pergelangan & siku** (lokasinya dari titik YOLO-pose), diperbesar ke 224x224.
- **Cara kerja**: resep sama dengan Model 3, hanya fotonya di-zoom ke tangan. Analogi: pengawas yang membawa **kaca pembesar**
  dan hanya melihat tangan murid – jam tangan dan kertas kecil jadi terlihat jelas.
- **Kelebihan**: model tunggal **terbaik** di CV (0.785 > badan 0.775). Melihat jam & kertas contekan yang terlalu kecil
  di crop badan.
- **Kelemahan**: tidak melihat kepala (melirik). Di test prob rata-ratanya naik paling banyak (+0.024) -> diduga ikut
  menyebabkan juri terlalu sering menuduh di orang baru (lihat E030).
- **Skor**: E018 CV 0.785 (label v3). Korelasi dengan ConvNeXt badan 0.81.
- **File**: `scripts/train_cnn.py <NAMA> 4 tangan v3`, log `scripts/train_cnn_e017.log`, hasil `oof/e017_convnext_tangan.csv`
  (nama file E017, tapi baris eksperimennya E018). Contoh crop: `scripts/tes_crop_tangan_cnn.jpg`.

### Model 5 – MediaPipe wajah & tangan

- **Input**: crop kepala dan tangan (dari YOLO) -> MediaPipe menghasilkan 148 angka per frame: arah kepala (yaw/pitch/roll),
  52 "blendshape" wajah (mis. arah lirikan mata), dan 21 titik jari per tangan. Digabung dengan fitur pose -> LGBM 9 kelas.
- **Cara kerja**: MediaPipe = alat siap pakai yang menggambar "jaring" di wajah dan jari. Analogi: Model 1 melihat stik figur
  seluruh badan; ini menambah **stik figur jari dan peta wajah**.
- **Kelebihan**: detail mata & jari yang tidak ada di pose. +0.014 dibanding pose saja.
- **Kelemahan**: wajah hanya terdeteksi **10%** di kamera samping. Tidak menaikkan blend (0.803 vs 0.805), jadi tidak dipakai.
- **Skor**: E016 CV 0.765 (v3). Status: kandidat blend.
- **File**: `scripts/extract_face_hand.py`, `scripts/face_hand_common.py`, `scripts/eval_facehand.py`, `features/facehand/`.

### Model 6 – Blend (rata-rata prob)

- **Input**: prob curang dari beberapa model.
- **Cara kerja**: dirata-rata begitu saja (mis. 0.5 x A + 0.5 x B), lalu threshold. Analogi: **minta pendapat 2-3 dokter**
  lalu ambil rata-ratanya. Kalau dokter-dokter itu punya cara pandang berbeda, kesalahan mereka saling menutupi.
- **Resep**:
  - E009 = 0.5 pose9 (E008) + 0.5 DINOv2 (E007), label v1 -> CV 0.776, **LB 0.740**
  - E015 = 0.5 ConvNeXt badan (E014) + 0.5 E009, t 0.45 -> CV 0.805, **LB 0.7625 (LB terbaik sampai sekarang)**
  - E019 = 0.5 x rata(ConvNeXt badan, ConvNeXt tangan) + 0.5 x E009, t 0.40 -> CV 0.809, **LB 0.761** (seri dgn E015)
  - E025 = resep E019 dengan ConvNeXt badan v4 -> CV 0.820 (v4), tidak disubmit
- **Kelebihan**: sangat sederhana, sulit overfit, paling stabil di LB. Hanya menebak curang ±16% di test.
- **Kelemahan**: bobot sama untuk semua perilaku. Contoh: di Repeated_Peeking pose "melihat" (0.45) tapi ConvNeXt "buta" (0.14);
  rata-rata menenggelamkan model yang tahu jawabannya.
- **File**: notebook `07_labels.ipynb` / `08_stack.ipynb`, submission `subs/e009_*.csv`, `subs/e015_*.csv`, `subs/e019_*.csv`.

### Model 7 – Stacking "juri" (logistic regression di atas prob tiap model)

- **Input**: bukan gambar, tapi **prob 8 kelas dari tiap model** (pose9 v4, ConvNeXt badan v4, ConvNeXt tangan, DINOv2 v4)
  -> ±32 angka per jendela. Semuanya OOF, jadi juri tidak "nyontek".
- **Cara kerja**: juri = logistic regression kecil (C=0.1) yang **belajar kapan percaya model mana**.
  Analogi: ketua juri lomba masak yang tahu bahwa juri A jago menilai rasa, juri B jago menilai tampilan; ia tidak merata-rata
  semua nilai sama rata, tapi memberi bobot lebih ke juri yang ahli di aspek itu.
- **Kelebihan**: CV tertinggi. E026 CV **0.835** (naik 4/5 fold vs E023, 5/5 vs E019). Recall Repeated_Peeking naik 36% -> 47%.
- **Kelemahan**: di orang baru juri **lebih sering menuduh** (23.2% di test vs 20.9% di OOF), salah tuduh Looking_Around naik
  (6.6% -> 10.8%). Hasilnya **LB 0.7515**, sedikit di bawah blend E015 (0.7625).
- **Varian yang dicoba** (`scripts/juri_varian.py`, satu perubahan dari E026 tiap kali):

  | Exp | Perubahan | CV (v4) | Geser rate test-OOF | Keputusan |
  |---|---|---|---|---|
  | E026 | acuan | 0.835 | +0.026 | pakai CV terbaik, LB 0.7515 |
  | E027 | C=0.01 (regularisasi lebih kuat) | 0.831 | +0.026 | buang |
  | E028 | tanpa DINOv2 | 0.834 | +0.036 | buang (DINOv2 ternyata meredam tuduhan) |
  | E029 | tanpa pose9 | 0.817 | +0.016 | buang |
  | E030 | tanpa ConvNeXt tangan | 0.830 | **+0.006** | kandidat submit, menunggu LB |
  | E031 | rata-rata tetap 4 model | 0.808 | -0.003 | kandidat aman |
  | E032 | bobot kelas curang 0.7 | 0.824 | +0.027 | buang (sama dengan geser threshold) |
  | E033 | juri dilatih label ketat (tepi segmen = 0) | 0.791 | +0.026 | gagal, **LB 0.7450** |

- **File**: `scripts/stack_v4.py` (E025/E026), `scripts/juri_varian.py` (E027-E033), `08_stack.ipynb`,
  submission `subs/e026_stack_v4_t035.csv`, `subs/e026_stack_v4_t052_diag.csv` (diagnostik t 0.52, menunggu LB),
  `subs/e030_juri_tanpa_tangan_t040.csv`, `subs/e033_juri_label_ketat_t030.csv`.

### Model 8 – Spesialis pasangan sulit

- **Input**: fitur pose (pose_v1). Spesialis A dilatih **hanya** di video Looking_Around (normal) vs Repeated_Peeking (curang);
  spesialis B hanya Checking_Smartwatch vs Using_Smartwatch. LGBM biner, 3 seed, label v4.
- **Cara kerja**: analogi: dokter umum ragu antara flu dan demam berdarah -> panggil **dokter spesialis** yang seumur hidup
  hanya membedakan dua penyakit itu. Hasil spesialis jadi 2 kolom tambahan untuk juri E026.
- **Kelebihan**: salah tuduh Looking_Around turun 12.3% -> 10.1%, rate test turun 24.7% -> 22.6%.
- **Kelemahan**: spesialisnya sendiri lemah (F1 0.687 di wilayahnya, karena hanya melihat pose). Kenaikan +0.002 (3/5 fold),
  di bawah noise floor 0.015.
- **Skor**: E034 CV 0.837 (v4). Status: kandidat, di bawah noise.
- **File**: `scripts/spesialis.py` (butuh `features/juri_S_cache.npz` dari `juri_varian.py`).

### Model 9 – Model video R(2+1)D-18 (belum dilatih)

- **Input**: **16 frame sekaligus** dari jendela (merata dari frame 0-29), crop orang yang sama untuk semua frame
  (kotak gabungan 30 frame), 160x160.
- **Cara kerja**: R(2+1)D-18 adalah model pretrained Kinetics-400 (video aksi manusia). Berbeda dengan ConvNeXt yang melihat
  foto satu per satu, model ini melihat **gerak antar frame**. Analogi: ConvNeXt = melihat 10 foto lepas; model video =
  menonton **klip film**-nya. "Melirik berulang" (Repeated_Peeking) adalah gerak, jadi hanya terlihat di klip.
  Target 9 kelas label v4, augmentasi kuat (geser/skala crop, warna per kanal, abu-abu acak; balik waktu tidak dipakai).
- **Kelebihan (harapan)**: menutup kelemahan terbesar ConvNeXt (buta waktu) dan pasangan sulit LA vs RP.
- **Kelemahan (risiko)**: data cuma 26 orang -> rawan menghafal; GPU berat (8 GB, 2-4 jam).
- **Skor**: belum ada. Antre setelah ConvNeXt augmentasi kuat (ide #42), nama file `e035_video_r2p1d`.
- **File**: `scripts/train_video.py <NAMA> [epoch]`.

### (Tambahan kecil) Model yang sudah dibuang / pembanding
- E001 LGBM piksel mini (64x36) – CV 0.518, praktis menebak acak: model menghafal tampilan orang.
- E010 Conv1d temporal di atas DINOv2+pose per frame – CV 0.701, lebih jelek dari pose LGBM (`scripts/train_temporal.py`).
- E017 stacking pola waktu prob ConvNeXt per frame – CV 0.782, dibuang (hanya 10 frame tersimpan, pola terlalu kasar).

---

## 4. Ringkasan skor

| Model | Exp | CV | Label CV | LB publik |
|---|---|---|---|---|
| Pose LGBM biner (label per video) | E002 | 0.616 | per video | 0.597 |
| Blend pose9 + DINOv2 | E009 | 0.776 | v1 | 0.740 |
| **Blend ConvNeXt + E009** | **E015** | 0.805 | v3 | **0.7625 (terbaik LB)** |
| Blend 2 ConvNeXt + E009 | E019 | 0.809 | v3 | 0.761 |
| **Juri stacking** | **E026** | **0.835 (terbaik CV)** | v4 | 0.7515 |
| Juri label ketat | E033 | 0.791 | v4 | 0.7450 |
| Juri tanpa tangan | E030 | 0.830 | v4 | menunggu |
| Juri + spesialis | E034 | 0.837 | v4 | belum |
| ConvNeXt aug kuat / model video | - | belum | v4 | - |

---

## 5. Kenapa CV ±0.84 tapi LB ±0.75?


**Bukan kebetulan.** Kalau E026 dinilai pada 2 orang train acak (seukuran LB publik), skor ≤ 0.7515 hanya muncul 0.8% kali.
Jadi ada sesuatu yang sistematis.

**Pola yang terlihat:** makin sering model menebak "curang" di test, makin turun LB:
E015 menebak 16.2% curang -> 0.7625; E019 18.3% -> 0.761; E026 23.2% -> 0.7515.
Juri E026 menebak curang lebih sering di test (23.2%) daripada di train (20.9%) – ia "bergeser" di orang baru.

**Tiga dugaan (paling mungkin dulu):**
1. **Aturan label panitia beda dengan label kita (v3/v4).** Kita belajar untuk ujian dengan kunci jawaban buatan sendiri.
   Kalau kunci kita sedikit beda dari kunci panitia, nilai latihan (CV) bagus tapi nilai ujian (LB) tidak ikut naik.
   Tes E033 (label lebih ketat) justru membuat LB turun -> kalau ada beda, label panitia malah **lebih longgar** di tepi segmen
   (ide #46: coba label longgar, segmen curang +1 detik di kedua sisi).
2. **Salah tuduh pada orang baru.** Orang test mungkin lebih sering menoleh / melihat jam secara alami -> Looking_Around dan
   Checking_Smartwatch dikira curang. Model yang belajar "banyak gerak = curang" rapuh.
3. **2 orang di LB publik memang sulit.** Sebagian besar ditolak oleh simulasi 0.8% di atas.

**Yang sudah dipastikan bukan penyebab:** format test sama dengan train (30 frame, 640x360); animasi antar orang tidak sama
(tidak ada jalan pintas pencocokan gerak).

**Langkah yang sedang/akan dicoba:** submit diagnostik E026 t 0.52 (menebak curang 16% seperti E015), E030 juri tanpa tangan,
ConvNeXt augmentasi kuat (supaya tidak menghafal penampilan orang), model video, dan mencari aturan label panitia di forum Kaggle.

Analogi penutup: CV adalah ujian latihan yang kita buat dan nilai sendiri; LB adalah ujian dari guru. Nilai latihan 84 dan
nilai ujian 75 bukan berarti kita bodoh, tapi tanda bahwa **soal latihan atau kunci jawaban kita sedikit berbeda** dari punya guru.
Yang perlu dikejar sekarang adalah menyamakan kunci jawaban (label) dan membuat model tidak gampang menuduh orang baru.
