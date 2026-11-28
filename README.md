# Prediksi Return Harian Cryptocurrency dengan RNN dan LSTM

Praktik implementasi **SimpleRNN** dan **LSTM** pada kasus nyata: peramalan *return* harian cryptocurrency (default: Bitcoin) menggunakan data time series dari Kaggle, dijalankan di Google Colab.

- Notebook: `RNN_LSTM_Crypto_Kaggle_ID.ipynb`
- Dataset: [Cryptocurrency Historical Prices (Kaggle)](https://www.kaggle.com/datasets/sudalairajkumar/cryptocurrencypricehistory)
- Framework: TensorFlow / Keras

---

## 1. Introduction

*Recurrent Neural Network* (RNN) adalah arsitektur jaringan saraf untuk data berurutan. RNN menyimpan informasi dari langkah waktu sebelumnya melalui *hidden state*, tetapi RNN standar (SimpleRNN) sulit mempelajari ketergantungan jangka panjang karena masalah *vanishing gradient*.

*Long Short-Term Memory* (LSTM) memperbaiki hal ini dengan *cell state* dan tiga gerbang (*forget*, *input*, *output*) yang mengatur informasi apa yang disimpan, ditambahkan, atau dikeluarkan.

Proyek ini membandingkan keduanya pada data harga cryptocurrency, yaitu data time series yang volatil dan banyak dipakai sebagai studi kasus peramalan.

**Tujuan:**
1. Mengimplementasikan SimpleRNN dan LSTM pada kasus nyata.
2. Membandingkan performa keduanya terhadap baseline sederhana.
3. Menganalisis secara jujur seberapa besar sinyal yang dapat dipelajari dari data harga historis.

---

## 2. Case Description

**Masalah:** memprediksi *log return* harian berikutnya dari sebuah cryptocurrency berdasarkan data pasar 30 hari terakhir, lalu mengubahnya menjadi prediksi harga hari berikutnya.

**Jenis tugas:** regresi time series multivariat (30 langkah waktu, 5 fitur, 1 target).

**Mengapa return, bukan harga?** Harga bersifat non-stasioner (tren dan skala berubah drastis dari 2013 sampai 2021). Model yang diberi harga mentah akan tampak akurat hanya karena harga besok mirip harga hari ini. Dengan memodelkan return, evaluasi lebih adil.

**Rumusan:**

```
return_t = ln(Close_t / Close_{t-1})
Input    : fitur hari t-29 ... t   -> tensor (30, 5)
Target   : return_{t+1}            -> skalar
Harga    : Close_{t+1} = Close_t * exp(prediksi return)
```

**Baseline pembanding:**
- RMSE: prediksi return = 0 (harga besok = harga hari ini)
- Akurasi arah: selalu menebak naik
- MAE harga: harga besok = harga hari ini

---

## 3. Data Description

**Sumber:** [Cryptocurrency Historical Prices](https://www.kaggle.com/datasets/sudalairajkumar/cryptocurrencypricehistory) (Kaggle, `sudalairajkumar/cryptocurrencypricehistory`).

Satu file CSV per koin (misalnya `coin_Bitcoin.csv`, `coin_Ethereum.csv`, `coin_Litecoin.csv`), berisi data harian mulai tahun 2013. File Bitcoin berisi sekitar 2.991 baris.

**Kolom asli:**

| Kolom | Keterangan |
|---|---|
| `Date` | Tanggal observasi |
| `High`, `Low` | Harga tertinggi dan terendah hari itu (USD) |
| `Open`, `Close` | Harga pembukaan dan penutupan (USD) |
| `Volume` | Volume perdagangan |
| `Marketcap` | Kapitalisasi pasar |

**Fitur turunan (input model):**

| Fitur | Rumus | Makna |
|---|---|---|
| `ret` | ln(Close_t / Close_{t-1}) | Return harian |
| `range` | ln(High / Low) | Rentang harga intraday |
| `gap` | ln(Open_t / Close_{t-1}) | Selisih pembukaan terhadap penutupan kemarin |
| `vol_chg` | Δ ln(1 + Volume) | Perubahan volume |
| `vol7` | std return 7 hari | Volatilitas jangka pendek |

**Target:** `ret` pada hari berikutnya (digeser -1 agar tidak terjadi *data leakage*).

**Pra-pemrosesan:**
1. Urutkan berdasarkan tanggal, hapus duplikat.
2. Hitung fitur turunan, buang nilai NaN/inf.
3. Pembagian kronologis: 70% train, 15% validasi, 15% test (tanpa mengacak antar waktu).
4. Standardisasi (z-score) dengan mean dan standar deviasi data **train saja**.
5. *Sliding window* panjang 30 hari.

---

## 4. Performance Analysis

**Metrik evaluasi (data test):**

| Metrik | Penjelasan |
|---|---|
| RMSE return | Galat prediksi return (lebih kecil lebih baik) |
| Akurasi arah (%) | Persentase hari dengan arah naik/turun benar |
| MAE harga (USD) | Galat rata-rata prediksi harga hari berikutnya |

**Hasil** *(isi setelah menjalankan notebook; angka bisa berbeda tiap run)*:

| Model | RMSE return | Akurasi arah (%) | MAE harga (USD) |
|---|---|---|---|
| Baseline (return nol / selalu naik) | ... | ... | ... |
| SimpleRNN | ... | ... | ... |
| LSTM | ... | ... | ... |

**Grafik yang dihasilkan notebook:** kurva loss train vs validasi, return aktual vs prediksi LSTM, dan harga hari berikutnya hasil rekonstruksi (aktual vs SimpleRNN vs LSTM).

**Panduan analisis:**
- Bandingkan setiap model dengan baseline, bukan hanya antar model.
- Return harian crypto sangat noisy. Akurasi arah mendekati 50% dan RMSE mendekati baseline adalah temuan yang wajar dan sejalan dengan pasar yang mendekati efisien.
- Grafik harga hasil rekonstruksi akan terlihat bagus untuk model apa pun karena harga besok dekat dengan harga hari ini. Pembanding yang adil adalah MAE harga terhadap baseline.
- Bila LSTM lebih baik dari SimpleRNN, gerbang memori kemungkinan membantu pada window 30 hari. Bila tidak, sinyalnya terlalu lemah untuk keduanya.
- Periksa kurva loss untuk melihat *overfitting* (loss train turun, loss validasi naik).

**Keterbatasan:** hanya data harga historis (tanpa sentimen/berita), satu pembagian train/test (bukan *walk-forward*), dan data berakhir sekitar pertengahan 2021. Proyek ini bersifat edukasi, bukan saran trading.

**Pengembangan:** tambah fitur (sentimen, return koin lain), prediksi volatilitas, GRU atau LSTM bertumpuk, *walk-forward validation*, dan uji koin lain lewat variabel `COIN`.

---

## 5. Coding

### Struktur repositori

```
.
├── RNN_LSTM_Crypto_Kaggle_ID.ipynb   # notebook utama (Google Colab)
└── README.md                          # dokumentasi ini
```

### Cara menjalankan

1. Buka [Google Colab](https://colab.research.google.com), pilih **File > Upload notebook**, unggah `RNN_LSTM_Crypto_Kaggle_ID.ipynb`.
2. (Opsional) **Runtime > Change runtime type > GPU**.
3. Jalankan semua sel (**Runtime > Run all**). Dataset diunduh otomatis lewat `kagglehub`. Bila gagal, jalankan sel *fallback* dan unggah `coin_Bitcoin.csv` secara manual dari halaman Kaggle.
4. Ganti koin dengan mengubah `COIN = "Bitcoin"` (misalnya `"Ethereum"`).

### Alur notebook

1. Impor pustaka dan set seed
2. Unduh dan baca dataset
3. Eksplorasi (harga log-scale dan return harian)
4. Rekayasa fitur dan target
5. Pembagian kronologis dan standardisasi
6. Pembuatan sliding window
7. Pelatihan SimpleRNN dan LSTM
8. Evaluasi terhadap baseline dan visualisasi

### Cuplikan kode utama

**Fitur dan target**

```python
d["ret"]     = np.log(raw["Close"]).diff()
d["range"]   = np.log(raw["High"] / raw["Low"])
d["gap"]     = np.log(raw["Open"] / raw["Close"].shift(1))
d["vol_chg"] = np.log1p(raw["Volume"]).diff()
d["vol7"]    = d["ret"].rolling(7).std()
d["target"]  = d["ret"].shift(-1)   # return hari berikutnya
```

**Sliding window**

```python
SEQ_LEN, BATCH = 30, 32
ds = keras.utils.timeseries_dataset_from_array(
    X, targets=y[SEQ_LEN-1:], sequence_length=SEQ_LEN,
    batch_size=BATCH, shuffle=shuffle, seed=SEED)
```

**Arsitektur model (sama untuk SimpleRNN dan LSTM)**

```python
def build(cell, units=32):
    inp = keras.Input(shape=(SEQ_LEN, len(FEATS)))
    x = cell(units)(inp)            # layers.SimpleRNN atau layers.LSTM
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1)(x)
    m = keras.Model(inp, out)
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return m
```

**Pelatihan**

```python
EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
model.fit(train_ds, validation_data=val_ds, epochs=60, callbacks=cb)
```

### Hyperparameter

| Parameter | Nilai |
|---|---|
| Panjang window | 30 hari |
| Unit RNN/LSTM | 32 |
| Dropout | 0.3 |
| Optimizer | Adam (lr 1e-3) |
| Loss | MSE |
| Batch size | 32 |
| Epoch maksimum | 60 (early stopping, patience 8) |
| Seed | 42 |

### Kebutuhan

Python 3, TensorFlow/Keras, NumPy, pandas, matplotlib, kagglehub (semua tersedia atau terpasang otomatis di Colab).

---

## Referensi

- Dataset: https://www.kaggle.com/datasets/sudalairajkumar/cryptocurrencypricehistory
- Hochreiter, S. & Schmidhuber, J. (1997). *Long Short-Term Memory*. Neural Computation.
