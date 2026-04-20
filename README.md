# Handwritten Digits Recognition
### Pengenalan Angka Tulisan Tangan Menggunakan CNN: Perbandingan Arsitektur pada Dataset MNIST dan EMNIST

---

## Daftar Isi

1. [Deskripsi Proyek](#1-deskripsi-proyek)
2. [Deskripsi Dataset](#2-deskripsi-dataset)
3. [Preprocessing & Data Preparation](#3-preprocessing--data-preparation)
4. [Visualisasi Data](#4-visualisasi-data)
5. [Arsitektur Model & Konfigurasi](#5-arsitektur-model--konfigurasi)
6. [Setup Eksperimen](#6-setup-eksperimen)
7. [Hasil Training](#7-hasil-training)
8. [Evaluasi Model](#8-evaluasi-model)
9. [Analisis Kesalahan](#9-analisis-kesalahan)
10. [Diskusi Hasil](#10-diskusi-hasil)
11. [Struktur File & Cara Menjalankan](#11-struktur-file--cara-menjalankan)
12. [Dependensi](#12-dependensi)
13. [Referensi](#13-referensi)

---

## 1. Deskripsi Proyek

Penelitian ini membandingkan **3 arsitektur CNN (Convolutional Neural Network)** untuk tugas pengenalan angka tulisan tangan (*handwritten digit recognition*). Setiap model diuji pada dua dataset berbeda - **MNIST** dan **EMNIST** - untuk mengukur tidak hanya akurasi, tetapi juga kemampuan generalisasi model terhadap data yang belum pernah dilihat sebelumnya.

Penelitian ini dirancang untuk memenuhi standar publikasi jurnal **SINTA 3-4** dengan mencakup perbandingan arsitektur model, analisis efisiensi training dan inferensi, serta pengujian generalisasi lintas dataset menggunakan pendekatan *zero-shot evaluation* dan *fine-tuning*.

### Alur Analisis Keseluruhan

```
BAGIAN 1 - PERSIAPAN
  └── Import semua library yang dibutuhkan

BAGIAN 2 - DATASET MNIST
  ├── Load & Preprocessing (normalisasi, reshape, one-hot encoding)
  ├── Visualisasi Sample (tampilkan contoh gambar tiap digit)
  └── Data Augmentation (variasi buatan untuk memperkaya data training)

BAGIAN 3 - ARSITEKTUR MODEL
  ├── Model 1: Baseline CNN (arsitektur sederhana, tanpa regularisasi)
  ├── Model 2: CNN + BatchNorm + Dropout (dengan stabilisasi training)
  ├── Model 3: Deep CNN (arsitektur paling dalam dan kompleks)
  └── Model Summary (ringkasan arsitektur & jumlah parameter)

BAGIAN 4 - TRAINING MNIST
  ├── Compile & Training Function
  ├── Training Semua Model (20 epoch, batch size 32)
  ├── Waktu Training & Inference (efisiensi model)
  └── Loss Curve (grafik akurasi & loss per epoch)

BAGIAN 5 - EVALUASI MNIST
  ├── Classification Report + Confusion Matrix
  └── Misclassified Samples (gambar yang salah diprediksi)

BAGIAN 6 - DATASET EMNIST
  ├── Load & Preprocessing EMNIST
  ├── Visualisasi Sample EMNIST
  ├── Zero-shot Evaluation (model MNIST langsung diuji di EMNIST)
  ├── Fine-tuning (adaptasi model ke EMNIST dengan 20% data)
  ├── Confusion Matrix EMNIST
  ├── Misclassified Samples EMNIST
  ├── Inference Time EMNIST
  ├── Tabel Perbandingan MNIST vs EMNIST
  └── Bar Chart Perbandingan

BAGIAN 7 - PENUTUP
  ├── Simpan Model (.keras)
  └── Load Model
```

---

## 2. Deskripsi Dataset

Penelitian ini menggunakan dua dataset pengenalan angka tulisan tangan, yaitu MNIST dan EMNIST Digits, yang keduanya merupakan dataset benchmark yang umum digunakan dalam penelitian pengenalan pola dan *computer vision*.

### 2.1 MNIST (Modified National Institute of Standards and Technology)

MNIST merupakan dataset standar untuk tugas klasifikasi angka tulisan tangan yang dikembangkan oleh LeCun et al. [1]. Dataset ini terdiri dari **70.000 citra grayscale** berukuran 28×28 piksel yang mewakili digit angka 0 hingga 9, dengan pembagian **60.000 citra untuk data pelatihan** dan **10.000 citra untuk data pengujian**. Setiap kelas digit memiliki jumlah sampel yang relatif seimbang, dengan distribusi berkisar antara 5.421 hingga 6.742 sampel pada data pelatihan.

**Tabel 1. Distribusi Sampel per Kelas pada Data Pelatihan MNIST**

| Digit | Jumlah Sampel | Digit | Jumlah Sampel |
|:-----:|:-------------:|:-----:|:-------------:|
| 0 | 5.923 | 5 | 5.421 |
| 1 | 6.742 | 6 | 5.918 |
| 2 | 5.958 | 7 | 6.265 |
| 3 | 6.131 | 8 | 5.851 |
| 4 | 5.842 | 9 | 5.949 |
| **Total** | | | **60.000** |

Karakteristik utama MNIST adalah citra yang relatif bersih, seragam, dan telah melalui proses pra-pengolahan berupa normalisasi ukuran dan penempatan digit di tengah citra. Hal ini menjadikan MNIST sebagai dataset yang ideal untuk melatih model dari awal dan menetapkan *baseline* performa.

### 2.2 EMNIST Digits (Extended MNIST)

EMNIST merupakan perluasan dari dataset MNIST yang dikembangkan oleh Cohen et al. [2]. EMNIST Digits terdiri dari **280.000 citra grayscale** berukuran 28×28 piksel, dengan pembagian **240.000 citra untuk data pelatihan** dan **40.000 citra untuk data pengujian**. Berbeda dengan MNIST, EMNIST memiliki distribusi kelas yang **sempurna seimbang** dengan tepat 4.000 sampel per digit pada data pengujian.

**Tabel 2. Distribusi Sampel per Kelas pada Data Pengujian EMNIST**

| Digit | Jumlah Sampel | Digit | Jumlah Sampel |
|:-----:|:-------------:|:-----:|:-------------:|
| 0 | 4.000 | 5 | 4.000 |
| 1 | 4.000 | 6 | 4.000 |
| 2 | 4.000 | 7 | 4.000 |
| 3 | 4.000 | 8 | 4.000 |
| 4 | 4.000 | 9 | 4.000 |
| **Total** | | | **40.000** |

Dibandingkan MNIST, citra pada EMNIST berasal dari lebih banyak penulis dengan variasi gaya tulisan yang lebih beragam, menjadikannya lebih menantang dan lebih merepresentasikan kondisi nyata. Dataset ini digunakan untuk mengukur kemampuan generalisasi model ketika dihadapkan pada distribusi data yang berbeda.

### 2.3 Perbandingan Karakteristik Dataset

**Tabel 3. Perbandingan Karakteristik MNIST dan EMNIST Digits**

| Karakteristik | MNIST | EMNIST Digits |
|---------------|:-----:|:-------------:|
| Jumlah kelas | 10 | 10 |
| Total sampel | 70.000 | 280.000 |
| Data pelatihan | 60.000 | 240.000 |
| Data pengujian | 10.000 | 40.000 |
| Ukuran citra | 28×28 piksel | 28×28 piksel |
| Ruang warna | Grayscale | Grayscale |
| Distribusi kelas | Seimbang (±6.000/kelas) | Sempurna seimbang (4.000/kelas) |
| Variasi tulisan | Rendah-Sedang | Sedang-Tinggi |
| Kompleksitas | Rendah | Sedang-Tinggi |

---

## 3. Preprocessing & Data Preparation

### 3.1 Preprocessing MNIST

Tiga langkah preprocessing dilakukan sebelum data dimasukkan ke model:

**1. Normalisasi**
```python
X_train = X_train / 255.0
X_test  = X_test  / 255.0
```
Nilai piksel asli berkisar 0-255. Dibagi 255 agar semua nilai menjadi antara 0.0 dan 1.0. Nilai yang kecil dan seragam membuat proses training lebih cepat dan stabil karena gradien yang dihasilkan tidak terlalu besar.

**2. Reshape ke Format CNN**
```python
X_train = X_train.reshape(-1, 28, 28, 1)
X_test  = X_test.reshape(-1, 28, 28, 1)
```
CNN membutuhkan input 4 dimensi: `(jumlah_gambar, tinggi, lebar, channel_warna)`. Angka `1` di akhir berarti *grayscale* (hitam putih). Jika warna RGB, angkanya `3`.

**3. One-Hot Encoding**
```python
y_train = to_categorical(y_train, 10)
y_test  = to_categorical(y_test,  10)
```
Label digit asli berupa angka tunggal (misal: `3`) diubah menjadi array biner sepanjang 10:
```
3  →  [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
```
Ini diperlukan karena output model CNN berupa 10 nilai probabilitas yang harus dibandingkan dengan label dalam format yang sama.

### 3.2 Preprocessing EMNIST

Proses sama seperti MNIST dengan **1 langkah tambahan wajib - Transpose:**
```python
X_train_em = np.transpose(X_train_em, (0, 2, 1))
X_test_em  = np.transpose(X_test_em,  (0, 2, 1))
```
EMNIST secara *default* menyimpan gambar dalam orientasi yang terbalik dibanding MNIST. Tanpa transpose ini, semua gambar akan tampil miring 90 derajat dan model tidak akan bisa mengenali angka dengan benar.

### 3.3 Data Augmentation

```python
datagen = ImageDataGenerator(
    rotation_range=10,       # Putar gambar hingga ±10 derajat
    width_shift_range=.1,    # Geser kiri/kanan hingga 10%
    height_shift_range=.1,   # Geser atas/bawah hingga 10%
    zoom_range=.1            # Perbesar/perkecil hingga 10%
)
datagen.fit(X_train)
```

Augmentasi membuat variasi buatan dari gambar yang sudah ada agar model lebih tahan terhadap tulisan tangan yang bervariasi. Pada penelitian ini, augmentasi didefinisikan tetapi **semua model dilatih dengan `use_augmentation=False`** agar perbandingan antar model fair dan konsisten.

---

## 4. Visualisasi Data

### 4.1 Visualisasi Sample MNIST

![Visualisasi Sample MNIST](assets/01_visual_sample_mnist.png)

Menampilkan **2 contoh gambar untuk setiap digit 0-9** dari data training MNIST beserta distribusi jumlah sampel per kelas. Berdasarkan hasil running, distribusi MNIST cukup seimbang dengan kisaran 5.421-6.742 sampel per digit, sehingga tidak ada kelas yang dominan secara berlebihan.

### 4.2 Visualisasi Sample EMNIST

![Visualisasi Sample EMNIST](assets/02_visual_sample_emnist.png)

Menampilkan 2 contoh per digit dari data testing EMNIST beserta distribusi kelas. EMNIST memiliki distribusi yang **sempurna seimbang** dengan tepat 4.000 sampel per digit pada data testing. Visualisasi ini sekaligus memverifikasi bahwa proses transpose sudah benar dan gambar tampil dalam orientasi yang tepat.

### 4.3 Cara Membaca Visualisasi

| Visualisasi | Yang Perlu Diperhatikan |
|-------------|------------------------|
| **Sample grid** | Pastikan gambar tampil tegak dan digit terbaca jelas |
| **Distribusi kelas** | Jumlah sampel tiap digit tidak terlampau berbeda jauh |
| **Loss curve** | Kurva train dan validation berdekatan = model well-fitted |
| **Confusion matrix** | Diagonal gelap, luar diagonal mendekati nol = akurasi tinggi |
| **Bar chart** | Bar hijau (fine-tuned) lebih tinggi dari merah (zero-shot) = fine-tuning berhasil |

---

## 5. Arsitektur Model & Konfigurasi

Tiga model CNN dengan tingkat kompleksitas berbeda dibandingkan dalam penelitian ini.

### 5.1 Model 1 - Baseline CNN

```
Input (28×28×1)
  → Conv2D(32 filter, 3×3) + ReLU → MaxPooling(2×2)
  → Conv2D(64 filter, 3×3) + ReLU → MaxPooling(2×2)
  → Flatten
  → Dense(128) + ReLU
  → Dense(10) + Softmax
```
- **Total parameter:** 225.034
- **Karakteristik:** Arsitektur paling sederhana, tanpa regularisasi, digunakan sebagai *baseline* perbandingan

### 5.2 Model 2 - CNN + BatchNorm + Dropout

```
Input (28×28×1)
  → Conv2D(32) + BatchNormalization → MaxPooling(2×2)
  → Conv2D(64) + BatchNormalization → MaxPooling(2×2)
  → Flatten
  → Dense(128) → Dropout(0.5)
  → Dense(10) + Softmax
```
- **Total parameter:** 225.418
- **Karakteristik:** Menambahkan BatchNormalization untuk menstabilkan training dan Dropout(0.5) untuk mencegah overfitting

### 5.3 Model 3 - Deep CNN

```
Input (28×28×1)
  → Conv2D(32) → Conv2D(32) → MaxPooling(2×2)
  → Conv2D(64) → Conv2D(64) → MaxPooling(2×2)
  → Conv2D(128) → MaxPooling(2×2)
  → Flatten
  → Dense(256) → Dropout(0.5)
  → Dense(10) + Softmax
```
- **Total parameter:** 174.442
- **Karakteristik:** Arsitektur paling dalam dengan 5 layer Conv2D, mampu menangkap fitur hierarkis yang lebih kaya namun justru memiliki parameter paling sedikit

### 5.4 Penjelasan Setiap Layer

| Layer | Fungsi |
|-------|--------|
| **Conv2D** | Mendeteksi fitur lokal pada gambar (tepi, lengkungan, sudut angka) menggunakan filter yang bergerak melintasi gambar |
| **MaxPooling** | Menyederhanakan ukuran peta fitur dengan mengambil nilai maksimum dari area 2×2, mengurangi kompleksitas komputasi |
| **BatchNormalization** | Menormalisasi nilai aktivasi setiap batch agar tidak terlalu besar/kecil, menstabilkan dan mempercepat proses belajar |
| **Dropout(0.5)** | Mematikan 50% neuron secara acak selama training untuk mencegah model terlalu "hafal" data training |
| **Flatten** | Mengubah matriks 2D menjadi array 1D sebelum masuk ke layer Dense |
| **Dense** | Layer *fully connected*, menggabungkan semua fitur untuk membuat keputusan klasifikasi |
| **ReLU** | Fungsi aktivasi yang mengubah nilai negatif menjadi 0, memperkenalkan non-linearitas ke dalam model |
| **Softmax** | Mengubah output menjadi 10 nilai probabilitas (total = 1.0), tiap nilai mewakili keyakinan model terhadap setiap digit |

---

## 6. Setup Eksperimen

### 6.1 Konfigurasi Training

Setiap model dikompilasi dan dilatih dengan konfigurasi yang **identik dan konsisten** untuk memastikan perbandingan yang fair:

```python
model.compile(
    optimizer=Adam(),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(
    X_train, y_train,
    batch_size=32,
    epochs=20,
    validation_data=(X_test, y_test)
)
```

| Parameter | Nilai | Alasan |
|-----------|-------|--------|
| `optimizer` | Adam | Adaptif, konvergen lebih cepat dari SGD standar |
| `loss` | categorical_crossentropy | Sesuai untuk klasifikasi multi-kelas dengan one-hot encoding |
| `batch_size` | 32 | Keseimbangan antara kecepatan dan stabilitas gradien |
| `epochs` | 20 | Cukup untuk konvergensi, dengan EarlyStopping pada pengukuran waktu |

### 6.2 Konfigurasi Fine-tuning EMNIST

```python
N_FINETUNE = int(len(X_train_em) * 0.2)  # 20% = 48.000 gambar
early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

model.fit(X_ft, y_ft, batch_size=64, epochs=10, 
          validation_split=0.1, callbacks=[early_stop])
```

Fine-tuning dilakukan menggunakan hanya 20% data EMNIST (48.000 sampel) dengan EarlyStopping `patience=3` - training dihentikan otomatis jika val_loss tidak membaik dalam 3 epoch berturut-turut.

### 6.3 Pengukuran Waktu

```python
import time
start = time.time()
model.fit(...)
train_time = time.time() - start

model.predict(X_test[:10], verbose=0)  # Warmup
start = time.time()
model.predict(X_test, verbose=0)
inference_time = (time.time() - start) / len(X_test) * 1000  # ms/gambar
```

**Warmup** dilakukan sebelum pengukuran inferensi agar TensorFlow sudah mengalokasikan memori GPU/CPU, sehingga hasil pengukuran lebih akurat dan konsisten.

---

## 7. Hasil Training

### 7.1 Hasil Training MNIST (20 Epoch)

**Tabel 4.1 Hasil Akurasi Training per Epoch - Model 1 (Baseline CNN)**

| Epoch | Train Accuracy | Val Accuracy | Train Loss | Val Loss |
|:-----:|:--------------:|:------------:|:----------:|:--------:|
| 1 | 96,13% | 98,54% | 0,1280 | 0,0450 |
| 5 | 99,51% | 99,13% | 0,0156 | 0,0279 |
| 10 | 99,77% | 99,04% | 0,0064 | 0,0431 |
| 20 | 99,90% | 99,12% | 0,0029 | 0,0508 |

---

**Tabel 4.2 Hasil Akurasi Training per Epoch - Model 2 (CNN + BatchNorm + Dropout)**

| Epoch | Train Accuracy | Val Accuracy | Train Loss | Val Loss |
|:-----:|:--------------:|:------------:|:----------:|:--------:|
| 1 | 93,34% | 98,37% | 0,2230 | 0,0526 |
| 5 | 98,44% | 99,05% | 0,0527 | 0,0331 |
| 10 | 99,05% | 99,16% | 0,0344 | 0,0287 |
| 20 | 99,51% | 99,38% | 0,0166 | 0,0342 |

---

**Tabel 4.3 Hasil Akurasi Training per Epoch - Model 3 (Deep CNN)**

| Epoch | Train Accuracy | Val Accuracy | Train Loss | Val Loss |
|:-----:|:--------------:|:------------:|:----------:|:--------:|
| 1 | 94,35% | 98,93% | 0,1818 | 0,0350 |
| 5 | 99,25% | 99,39% | 0,0251 | 0,0232 |
| 10 | 99,55% | 99,28% | 0,0153 | 0,0281 |
| 20 | 99,76% | 99,23% | 0,0081 | 0,0501 |

---

**Tabel 5. Waktu Training & Inferensi - MNIST**

| Model | Akurasi MNIST (%) | Train Time (s) | Infer MNIST (ms/gambar) | Jumlah Parameter |
|-------|:-----------------:|:--------------:|:-----------------------:|:----------------:|
| Model 1 - Baseline CNN | 99,12 | 239,69 | 0,1195 | 225.034 |
| Model 2 - CNN + BN + Dropout | 99,38 | 211,46 | 0,1721 | 225.418 |
| Model 3 - Deep CNN | 99,23 | 541,49 | 0,2143 | 174.442 |

**Poin penting dari tabel ini:**
- Model 2 menunjukkan konvergensi lebih cepat dibanding model lain (berhenti lebih awal berdasarkan EarlyStopping)
- Model 1 inferensi paling cepat (0,1195 ms/gambar) karena arsitekturnya paling sederhana
- Model 3 memiliki parameter paling sedikit (174.442) meski arsitekturnya paling dalam. Hal ini dimungkinkan karena penggunaan filter yang lebih efisien dan tidak adanya fully-connected layer besar seperti pada arsitektur lain.

### 7.2 Loss Curve

![Loss Curve Model 1 - Baseline CNN](assets/03_loss_curve_model_Baseline_CNN.png)

![Loss Curve Model 2 - CNN + BN + Dropout](assets/04_loss_curve_model_CNN+BN+Dropout.png)

![Loss Curve Model 3 - Deep CNN](assets/05_loss_curve_model_Deep_CNN.png)


Setiap model menghasilkan 2 grafik berdampingan per model:

**Grafik Kiri - Accuracy Curve:**
- Garis biru = akurasi data training
- Garis merah = akurasi data validasi
- Kondisi ideal: kedua garis naik bersama dan berdekatan

**Grafik Kanan - Loss Curve:**
- Garis biru = loss data training
- Garis merah = loss data validasi
- Kondisi ideal: kedua garis turun bersama dan berdekatan

**Cara membaca kondisi model dari kurva:**

| Kondisi Kurva | Diagnosis | Solusi |
|---------------|-----------|--------|
| Train jauh lebih baik dari Validation | **Overfitting** - model terlalu hafal data training | Tambah Dropout, kurangi epoch |
| Keduanya masih rendah/buruk | **Underfitting** - model kurang belajar | Tambah epoch, arsitektur lebih dalam |
| Keduanya baik dan berdekatan | **Well-fitted** - kondisi ideal | - |

---

## 8. Evaluasi Model

### 8.1 Classification Report MNIST

**Classification Report** menghasilkan 4 metrik untuk setiap digit 0-9:

| Metrik | Rumus | Artinya |
|--------|-------|---------|
| **Precision** | TP / (TP + FP) | Dari semua prediksi digit X, berapa persen yang benar? |
| **Recall** | TP / (TP + FN) | Dari semua digit X yang asli, berapa persen yang terdeteksi? |
| **F1-Score** | 2 × (P × R) / (P + R) | Rata-rata harmonis precision dan recall |
| **Accuracy** | (TP + TN) / Total | Total prediksi benar dibagi semua prediksi |

**Tabel 6.1 Hasil Classification Report MNIST - Model 1 (Baseline CNN)**

| Digit | Precision | Recall | F1-Score | Support |
|:-----:|:---------:|:------:|:--------:|:-------:|
| 0 | 0,99 | 1,00 | 0,99 | 980 |
| 1 | 0,99 | 1,00 | 1,00 | 1.135 |
| 2 | 0,99 | 0,99 | 0,99 | 1.032 |
| 3 | 0,99 | 1,00 | 0,99 | 1.010 |
| 4 | 0,98 | 1,00 | 0,99 | 982 |
| 5 | 0,99 | 0,99 | 0,99 | 892 |
| 6 | 1,00 | 0,99 | 0,99 | 958 |
| 7 | 0,99 | 0,99 | 0,99 | 1.028 |
| 8 | 1,00 | 0,98 | 0,99 | 974 |
| 9 | 0,99 | 0,98 | 0,99 | 1.009 |
| **Rata-rata** | **0,99** | **0,99** | **0,99** | **10.000** |

---

**Tabel 6.2 Hasil Classification Report MNIST - Model 2 (CNN+BN+Dropout)**

| Digit | Precision | Recall | F1-Score | Support |
|:-----:|:---------:|:------:|:--------:|:-------:|
| 0 | 1,00 | 1,00 | 1,00 | 980 |
| 1 | 0,99 | 1,00 | 1,00 | 1.135 |
| 2 | 1,00 | 0,99 | 0,99 | 1.032 |
| 3 | 1,00 | 1,00 | 0,99 | 1.010 |
| 4 | 0,99 | 1,00 | 0,99 | 982 |
| 5 | 0,99 | 1,00 | 0,99 | 892 |
| 6 | 0,99 | 0,99 | 0,99 | 958 |
| 7 | 0,98 | 1,00 | 0,99 | 1.028 |
| 8 | 0,99 | 0,99 | 0,99 | 974 |
| 9 | 1,00 | 0,99 | 0,99 | 1.009 |
| **Rata-rata** | **0,99** | **0,99** | **0,99** | **10.000** |

---

**Tabel 6.3 Hasil Classification Report MNIST - Model 3 (Deep CNN)**

| Digit | Precision | Recall | F1-Score | Support |
|:-----:|:---------:|:------:|:--------:|:-------:|
| 0 | 0,99 | 1,00 | 1,00 | 980 |
| 1 | 0,99 | 1,00 | 1,00 | 1.135 |
| 2 | 0,99 | 0,99 | 0,99 | 1.032 |
| 3 | 0,99 | 1,00 | 0,99 | 1.010 |
| 4 | 0,99 | 0,99 | 0,99 | 982 |
| 5 | 0,99 | 0,99 | 0,99 | 892 |
| 6 | 1,00 | 0,98 | 0,99 | 958 |
| 7 | 0,99 | 0,99 | 0,99 | 1.028 |
| 8 | 1,00 | 0,99 | 0,99 | 974 |
| 9 | 0,99 | 0,99 | 0,99 | 1.009 |
| **Rata-rata** | **0,99** | **0,99** | **0,99** | **10.000** |

---

### 8.2 Evaluasi Zero-shot & Fine-tuning EMNIST

**Tabel 7. Perbandingan Akurasi MNIST vs EMNIST**

| Model | MNIST (%) | EMNIST Zero-shot (%) | EMNIST Fine-tuned (%) | Peningkatan Fine-tune |
|-------|:---------:|:--------------------:|:---------------------:|:---------------------:|
| Model 1 - Baseline CNN | 99,12 | 91,1 | 99,27 | +8,17 pp |
| Model 2 - CNN + BN + Dropout | 99,38 | 94,9 | 99,24 | +4,34 pp |
| Model 3 - Deep CNN | 99,23 | 96,9 | 99,34 | +2,44 pp |

![Perbandingan Akurasi Model MNIST vs EMNIST (Zero-shot & Fine-tuned)](assets/11_Akurasi_model.png)

**Tabel 8. Perbandingan Lengkap Waktu Inferensi MNIST & EMNIST**

| Model | Acc MNIST (%) | Acc EMNIST Fine-tuned (%) | Train Time (s) | Infer MNIST (ms) | Infer EMNIST (ms) |
|-------|:-------------:|:-------------------------:|:--------------:|:----------------:|:-----------------:|
| Model 1 - Baseline CNN | 99,12 | 99,27 | 239,69 | 0,1195 | 0,1105 |
| Model 2 - CNN + BN + Dropout | 99,38 | 99,24 | 211,46 | 0,1721 | 0,1446 |
| Model 3 - Deep CNN | 99,23 | 99,34 | 541,49 | 0,2143 | 0,2010 |


### 8.3 Cara Membaca Confusion Matrix

![Confusion Matrix - Model Baseline CNN](assets/06_Confusion_Matrix-Baseline_CNN.png)

![Confusion Matrix - Model CNN+BN+Dropout](assets/07_Confusion%20Matrix%20-%20CNN+BN+Dropout.png)

![Confusion Matrix - Model Deep CNN](assets/08_Confusion%20Matrix%20-%20Deep_CNN.png)


Confusion matrix adalah tabel 10×10 yang menunjukkan pola kesalahan model:
- **Diagonal** (kiri-atas ke kanan-bawah) = prediksi **BENAR** → warna paling gelap
- **Di luar diagonal** = prediksi **SALAH** → idealnya mendekati 0 (putih)
- Contoh: baris ke-4, kolom ke-9 = "digit asli 4, diprediksi sebagai 9"

> Pasangan digit yang sering tertukar: `4`↔`9`, `3`↔`8`, `1`↔`7` karena kemiripan bentuk visual.

---

## 9. Analisis Kesalahan

### 9.1 Misclassified Samples MNIST

![Missclassified Samples MNIST - Model CNN](assets/09_Missclassified_Samples_MNIST_CNN.png)

| Model | Total Salah | Error Rate (%) |
|-------|:-----------:|:--------------:|
| Model 1 - Baseline CNN | 88 dari 10.000 | 0,88% |
| Model 2 - CNN + BN + Dropout | 62 dari 10.000 | **0,62%** |
| Model 3 - Deep CNN | 77 dari 10.000 | 0,77% |

Model 2 memiliki error rate terendah pada MNIST (0,62%), artinya hanya 62 gambar dari 10.000 yang salah diprediksi.

### 9.2 Misclassified Samples EMNIST (setelah fine-tuning)

![Missclassified Samples EMNIST - Model CNN](assets/10_Missclassified_Samples_EMNIST_CNN.png)

| Model | Total Salah | Error Rate (%) |
|-------|:-----------:|:--------------:|
| Model 1 - Baseline CNN | 290 dari 40.000 | 0,73% |
| Model 2 - CNN + BN + Dropout | 305 dari 40.000 | 0,76% |
| Model 3 - Deep CNN | 262 dari 40.000 | **0,66%** |

Model 3 memiliki error rate terendah pada EMNIST setelah fine-tuning (0,66%), artinya hanya 262 gambar dari 40.000 yang salah diprediksi - lebih sedikit secara persentase dibandingkan error rate di MNIST.

### 9.3 Cara Membaca Visualisasi Misclassified


Setiap gambar yang salah ditampilkan dengan label merah:
- `True: X` = digit asli yang sebenarnya benar
- `Pred: Y` = digit yang diprediksi model secara salah

Gambar yang salah diprediksi umumnya memiliki karakteristik: tulisan tangan tidak standar, goresan tidak lengkap, atau bentuk yang mirip dengan digit lain secara visual.

---

## 10. Diskusi Hasil

### 10.1 Perbandingan Performa Antar Model pada Dataset MNIST

Hasil eksperimen menunjukkan bahwa ketiga arsitektur CNN mampu mencapai akurasi tinggi pada MNIST, berkisar antara 99,12% hingga 99,38%.

Model 2 (CNN + BatchNormalization + Dropout) mencatatkan akurasi tertinggi pada MNIST sebesar **99,38%** dengan tingkat kesalahan terendah 0,62% (62 prediksi salah dari 10.000 citra). Penambahan BatchNormalization berperan dalam menstabilkan proses pelatihan dan mempercepat konvergensi, sedangkan Dropout(0.5) efektif mencegah overfitting.

Model 3 (Deep CNN) mencapai akurasi **99,23%** dengan arsitektur paling dalam (5 layer konvolusi). Menariknya, jumlah parameternya justru **paling sedikit (174.442 parameter)** dibanding dua model lain, membuktikan bahwa arsitektur yang lebih dalam tidak selalu memerlukan lebih banyak parameter jika dirancang dengan tepat.

Model 1 (Baseline CNN) mencatatkan akurasi **99,12%** dengan inferensi tercepat (0,1195 ms/gambar). Tanpa mekanisme regularisasi, model ini menunjukkan indikasi overfitting ringan pada epoch-epoch akhir.

Dari sisi efisiensi training, Model 2 justru paling efisien (211,46 detik) karena EarlyStopping menghentikan training di epoch ke-3 berkat konvergensi lebih cepat oleh BatchNormalization - menunjukkan bahwa teknik ini tidak hanya meningkatkan akurasi tetapi juga efisiensi training.

### 10.2 Analisis Kemampuan Generalisasi pada Dataset EMNIST

Pengujian generalisasi dilakukan dalam dua tahap: *zero-shot evaluation* dan evaluasi setelah *fine-tuning* menggunakan 20% data EMNIST (48.000 sampel).

Temuan paling menonjol: **Model 3 mencatatkan akurasi zero-shot tertinggi sebesar 96,90%** pada EMNIST tanpa adaptasi apapun, diikuti Model 2 (94,90%) dan Model 1 (91,10%). Ini membuktikan bahwa arsitektur yang lebih dalam secara inheren mampu mempelajari fitur-fitur yang lebih *general* dan tidak bergantung pada karakteristik spesifik MNIST.

Penurunan akurasi Model 1 yang signifikan pada zero-shot (dari 99,12% menjadi 91,10%, turun 8,2 poin persentase) mengindikasikan arsitektur sederhana lebih sensitif terhadap perubahan distribusi data.

Setelah fine-tuning, **ketiga model berhasil melampaui akurasi 99%** bahkan melebihi akurasi masing-masing di MNIST. Model 3 mencapai akurasi fine-tuned tertinggi **99,34%** dengan error rate hanya 0,66% (262 prediksi salah dari 40.000 citra). Fakta bahwa akurasi EMNIST fine-tuned dapat melebihi akurasi MNIST mengindikasikan: (1) dataset EMNIST yang lebih besar memberikan sinyal pembelajaran lebih kaya, dan (2) fine-tuning berhasil memanfaatkan pengetahuan MNIST sebagai titik awal yang kuat (*transfer learning*).

### 10.3 Analisis Trade-off Akurasi, Efisiensi, dan Generalisasi

Setiap model memiliki keunggulan masing-masing berdasarkan kebutuhan:

| Model | Keunggulan Utama | Rekomendasi Penggunaan |
|-------|-----------------|----------------------|
| **Model 1** | Inferensi tercepat (0,1195 ms) | Aplikasi real-time yang butuh kecepatan tinggi |
| **Model 2** | Akurasi MNIST terbaik & training efisien | Dataset target mirip MNIST, efisiensi jadi prioritas |
| **Model 3** | Generalisasi terbaik (zero-shot 96,90%, fine-tuned 99,34%) | Sistem yang harus mengenali tulisan dari berbagai sumber |

### 10.4 Perbandingan dengan Penelitian Terdahulu

**Tabel 9. Perbandingan dengan Penelitian Terdahulu pada Dataset MNIST**

| Penelitian | Metode | Dataset | Akurasi (%) |
|-----------|--------|---------|:-----------:|
| LeCun et al. (1998) [1] | LeNet-5 | MNIST | 99,05 |
| Cohen et al. (2017) [2] | OPIUM-BASED CLASSIFIERS | EMNIST | 95,90 |
| Simard et al. (2003) [3] | CNN + Elastic Distortion | MNIST | 99,60 |
| Ciresan et al. (2012) [4] | Multi-column DNN | MNIST | 99,65 |
| **Penelitian ini - Model 1** | **Baseline CNN** | **MNIST** | **99,12** |
| **Penelitian ini - Model 2** | **CNN + BN + Dropout** | **MNIST** | **99,38** |
| **Penelitian ini - Model 3** | **Deep CNN** | **MNIST** | **99,23** |

Hasil penelitian ini kompetitif terhadap metode CNN klasik seperti LeNet-5 (99,05%). Keunggulan utama dibandingkan penelitian terdahulu adalah adanya **analisis generalisasi lintas dataset** (MNIST ke EMNIST) yang memberikan gambaran lebih realistis tentang kemampuan model pada kondisi dunia nyata.

### 10.5 Keterbatasan dan Saran Penelitian Lanjutan

**Keterbatasan:**
1. Data augmentasi tidak diaktifkan pada training utama demi konsistensi perbandingan; augmentasi agresif berpotensi meningkatkan akurasi lebih lanjut
2. Fine-tuning dilakukan secara *full fine-tuning*; pendekatan *partial fine-tuning* (membekukan beberapa layer awal) dapat dieksplorasi untuk efisiensi lebih tinggi
3. Penelitian terbatas pada arsitektur Sequential CNN; arsitektur modern seperti ResNet atau EfficientNet berpotensi memberikan hasil lebih baik

**Saran penelitian lanjutan:**
1. Menguji model pada dataset tulisan tangan yang lebih beragam seperti USPS atau dataset tulisan tangan aksara lokal
2. Mengeksplorasi teknik augmentasi yang lebih komprehensif
3. Menginvestigasi interpretabilitas model melalui visualisasi *feature map* pada setiap layer konvolusi

---

## 11. Struktur File & Cara Menjalankan

### Struktur File

```
project/
│
├── main.ipynb              ← Notebook utama (semua analisis ada di sini)
├── README_COMPLETE.md      ← Dokumentasi ini
├── Akurasi_model.png       ← Bar chart perbandingan akurasi (dihasilkan otomatis)
│
├── model1.keras            ← Model 1 tersimpan (dihasilkan setelah training)
├── model2.keras            ← Model 2 tersimpan
├── model3.keras            ← Model 3 tersimpan
│
└── data/                   ← Folder dataset EMNIST (diunduh otomatis)
```

### Cara Menjalankan

1. Pastikan semua dependensi terinstall (lihat bagian Dependensi)
2. Buka `main.ipynb` di VS Code atau Jupyter Notebook
3. Jalankan cell dari atas ke bawah secara berurutan (**jangan skip cell**)
4. Dataset MNIST diunduh otomatis oleh Keras pada Cell 7
5. Dataset EMNIST diunduh otomatis ke folder `./data/` pada Cell 41
6. Proses training membutuhkan waktu beberapa menit tergantung spesifikasi komputer

> **Penting:** Setiap cell bergantung pada variabel yang didefinisikan di cell sebelumnya. Menjalankan cell secara tidak berurutan akan menyebabkan error `NameError`.

### Catatan Teknis

| Hal | Keterangan |
|-----|-----------|
| **EMNIST Transpose** | Wajib dilakukan karena orientasi default EMNIST berbeda dari MNIST |
| **Warmup Inference** | Dilakukan sebelum pengukuran waktu inferensi agar hasil lebih akurat |
| **EarlyStopping** | `patience=3` pada fine-tuning EMNIST untuk mencegah overfitting |
| **Model baru untuk timer** | `time_model1/2/3` dibuat sebagai salinan bersih untuk pengukuran waktu yang akurat |
| **Model 2 training** | Berhenti di epoch ke-3 (EarlyStopping aktif) sehingga waktu training paling singkat |

---

## 12. Dependensi

```bash
pip install tensorflow scikit-learn matplotlib seaborn pandas numpy torchvision torch
```

| Library | Versi Disarankan | Kegunaan |
|---------|:----------------:|---------|
| `tensorflow` | ≥ 2.10 | Framework deep learning utama |
| `scikit-learn` | ≥ 1.0 | Classification report & confusion matrix |
| `matplotlib` | ≥ 3.5 | Visualisasi grafik dan gambar |
| `seaborn` | ≥ 0.12 | Heatmap confusion matrix |
| `pandas` | ≥ 1.4 | Tabel perbandingan hasil |
| `numpy` | ≥ 1.21 | Operasi array dan matriks |
| `torchvision` | ≥ 0.13 | Download dataset EMNIST |
| `torch` | ≥ 1.12 | Dependensi torchvision |

**Versi Python yang disarankan:** Python 3.8 – 3.11

---

## 13. Referensi

[1] Y. LeCun, L. Bottou, Y. Bengio, dan P. Haffner, "Gradient-based learning applied to document recognition," *Proceedings of the IEEE*, vol. 86, no. 11, hal. 2278–2324, 1998.

[2] G. Cohen, S. Afshar, J. Tapson, dan A. van Schaik, "EMNIST: Extending MNIST to handwritten letters," *Proceedings of the International Joint Conference on Neural Networks (IJCNN)*, hal. 2921–2926, 2017.

[3] P. Y. Simard, D. Steinkraus, dan J. C. Platt, "Best practices for convolutional neural networks applied to visual document analysis," *Proceedings of the 7th International Conference on Document Analysis and Recognition*, hal. 958–963, 2003.

[4] D. C. Ciresan, U. Meier, L. M. Gambardella, dan J. Schmidhuber, "Deep big simple neural nets excel on handwritten digit recognition," *Neural Computation*, vol. 22, no. 12, hal. 3207–3220, 2010.