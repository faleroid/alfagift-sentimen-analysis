# Dokumentasi Eksperimen Clustering Ulasan Alfagift

## 1. Tujuan

Eksperimen ini membandingkan tiga representasi teks—TF-IDF, Word2Vec, dan IndoBERT—dengan dua metode clustering, K-Means dan Agglomerative Clustering. Fokusnya adalah mengevaluasi struktur cluster, kesesuaian cluster dengan label polarity yang tersedia, distribusi ukuran cluster, dan contoh ulasan di tiap cluster.

Ruang lingkup notebook adalah eksperimen MVP pada sampel maksimal 2.500 ulasan. Enam kombinasi (3 representasi × 2 algoritma) memakai sampel data yang sama dan jumlah cluster yang ditetapkan sebanyak lima.

## 2. Data yang digunakan

Notebook membaca `output/data_clean.csv` dengan kolom:

- `text_final`: teks yang dipakai sebagai input representasi.
- `polarity`: label sentimen yang hanya dipakai untuk evaluasi eksternal ARI/NMI.

`polarity` tidak digunakan dalam pembentukan cluster. Label berasal dari lexicon proyek, bukan anotasi manual, sehingga kesesuaian cluster dengannya bukan ukuran akurasi terhadap ground truth manusia.

Tahap persiapan data dalam notebook:

1. Membaca dua kolom tersebut.
2. Menghapus baris kosong.
3. Mengubah teks menjadi huruf kecil dan menghapus spasi di tepi.
4. Menghapus teks kosong dan duplikat.
5. Mengambil sampel acak hingga 2.500 baris (`random_state=42`).

Kolom `text_final` telah melewati preprocessing pada pipeline proyek sebelumnya. Notebook clustering tidak mengulang normalisasi slang, stopword removal, atau stemming.

## 3. Konfigurasi eksperimen

| Parameter | Nilai |
|---|---:|
| Seed | 42 |
| Batas ulasan | 2.500 |
| Jumlah cluster | 5 |
| Maksimum fitur TF-IDF | 5.000 |
| Dimensi Word2Vec | 100 |
| Model IndoBERT | `indobenchmark/indobert-base-p1` |
| Panjang token maksimal IndoBERT | 256 |
| Batch IndoBERT | 16 |
| Silhouette sample maksimum | 1.500 |

Dependensi utama: pandas, NumPy, SciPy, scikit-learn, gensim, PyTorch, dan Transformers. Model IndoBERT diunduh pada eksekusi pertama. Agglomerative pada 2.500 dokumen masih lebih berat daripada K-Means dalam waktu dan memori.

## 4. Pipeline representasi fitur

### 4.1 TF-IDF

`TfidfVectorizer` dikonfigurasi dengan unigram dan bigram, maksimum 5.000 fitur, `min_df=2`, `max_df=0.95`, dan `sublinear_tf=True`. Hasil berupa matriks sparse dengan satu baris per ulasan. TF-IDF mengutamakan term yang khas dalam korpus, tetapi tidak memahami makna kontekstual atau sinonim secara langsung.

### 4.2 Word2Vec

Token diperoleh dengan pemisahan spasi dari `text_final`. Model Word2Vec dilatih pada korpus eksperimen dengan 100 dimensi, window 5, `min_count=2`, Skip-gram (`sg=1`), 15 epoch, dan seed 42. Representasi dokumen adalah rata-rata embedding kata yang dikenal model.

Jika semua kata dalam sebuah ulasan tidak ada di vocabulary (OOV), notebook menggunakan rata-rata seluruh embedding vocabulary (`corpus_mean`). Tujuannya agar setiap ulasan tetap memiliki vektor berdimensi 100 dan tidak menghasilkan vektor nol yang tidak dapat dipakai cosine Agglomerative. Ini fallback sederhana untuk MVP; ulasan tersebut tetap memiliki representasi yang kurang spesifik.

### 4.3 IndoBERT

Notebook menggunakan tokenizer dan model `indobenchmark/indobert-base-p1` tanpa fine-tuning. Teks dipotong hingga 256 token dan diproses per batch berukuran 16. Vektor `[CLS]` dari `last_hidden_state` menjadi representasi dokumen (768 dimensi pada model ini).

IndoBERT membawa representasi kontekstual pretrained, tetapi tidak dilatih khusus pada tugas clustering/sentimen Alfagift. Karena itu, embedding kontekstual tidak menjamin cluster selaras dengan polarity.

## 5. Pipeline clustering

Ketiga representasi dinormalisasi L2 sebelum clustering.

### K-Means

- `n_clusters=5`
- `random_state=42`
- `n_init=10`

K-Means dijalankan pada masing-masing matriks representasi. Setiap ulasan masuk ke cluster dengan centroid terdekat. Jumlah cluster dipatok lima untuk membandingkan representasi secara konsisten.

### Agglomerative Clustering

- `n_clusters=5`
- `metric="cosine"`
- `linkage="average"`

Agglomerative menggabungkan kelompok bertahap berdasarkan rata-rata jarak cosine. Cosine tidak terdefinisi untuk vektor nol, sehingga notebook mendeteksi baris nol sebelum metode ini dijalankan. Baris nol diberi label `-1` dan dilewati pada evaluasi Agglomerative. Ukuran cluster yang dicetak dapat memuat label `-1`; label tersebut bukan cluster hasil Agglomerative dan perlu dibaca sebagai ulasan yang dikecualikan.

Vektor Word2Vec OOV ditangani dengan `corpus_mean`. TF-IDF tetap dapat menghasilkan vektor nol bila teks tidak mempunyai term yang masuk vocabulary.

## 6. Metrik evaluasi

| Metrik | Cara membaca |
|---|---|
| Silhouette cosine | Lebih tinggi biasanya menunjukkan cluster lebih kompak dan terpisah menurut cosine. Dihitung pada sampel acak maksimum 1.500 dokumen. |
| Davies–Bouldin | Lebih rendah biasanya lebih baik; memakai geometri Euclidean. |
| Calinski–Harabasz | Lebih tinggi biasanya lebih baik; memakai geometri Euclidean. |
| ARI vs polarity | Kesesuaian partisi cluster dengan label polarity, disesuaikan terhadap kecocokan acak. Lebih tinggi berarti partisi lebih selaras. |
| NMI vs polarity | Mengukur informasi bersama cluster dan polarity; lebih tinggi berarti hubungan lebih kuat. |

Metrik internal tidak mengukur sentimen secara langsung. Silhouette memakai cosine, sementara Davies–Bouldin dan Calinski–Harabasz memakai Euclidean, sehingga nilainya perlu dibaca bersama. ARI dan NMI memakai polarity lexicon yang berpotensi memiliki kesalahan label.

## 7. Hasil eksperimen yang tercatat

Tabel berikut adalah hasil numerik yang sebelumnya diperoleh pada sampel 2.500 ulasan. Setelah perubahan pada notebook (terutama penanganan vektor nol dan alur inspeksi), jalankan ulang evaluasi untuk menghasilkan hasil terbaru yang tersimpan di `output/clustering_comparison.csv`.

| Representasi | Algoritma | Silhouette cosine | Davies–Bouldin | Calinski–Harabasz | Cluster | ARI vs polarity | NMI vs polarity |
|---|---|---:|---:|---:|---:|---:|---:|
| Word2Vec | Agglomerative | **0.394580** | **1.534227** | 407.947571 | 5 | **0.406515** | **0.296255** |
| IndoBERT | Agglomerative | 0.379714 | 1.680461 | 23.927763 | 5 | 0.013471 | 0.019105 |
| Word2Vec | K-Means | 0.242070 | 2.207105 | **554.775818** | 5 | 0.230545 | 0.253406 |
| IndoBERT | K-Means | 0.166900 | 2.330410 | 251.446793 | 5 | 0.086040 | 0.114387 |
| TF-IDF | K-Means | 0.014916 | 8.676529 | 16.016459 | 5 | 0.234877 | 0.259431 |
| TF-IDF | Agglomerative | 0.003612 | 6.177484 | 6.186604 | 5 | 0.391999 | 0.283837 |

### Interpretasi hasil numerik

- Word2Vec + Agglomerative memperoleh Silhouette tertinggi, Davies–Bouldin terendah, serta ARI/NMI tertinggi pada hasil tercatat. Ini kandidat terbaik jika mempertimbangkan pemisahan internal dan kesesuaian dengan polarity secara bersamaan.
- Word2Vec + K-Means mempunyai Calinski–Harabasz tertinggi, tetapi metrik lainnya tidak paling baik. Perbedaan geometri metrik perlu diperhatikan.
- IndoBERT + Agglomerative menghasilkan Silhouette yang baik, tetapi ARI/NMI sangat rendah. Pemisahan embedding tidak berarti cluster mengikuti sentimen.
- TF-IDF menghasilkan Silhouette rendah, tetapi ARI TF-IDF + Agglomerative cukup tinggi. Artinya kesesuaian dengan label polarity dan pemisahan internal tidak selalu sejalan.
- Jumlah lima cluster pada tabel berasal dari parameter yang ditentukan; bukan hasil pencarian jumlah cluster alami.

## 8. Distribusi cluster dan contoh ulasan

Notebook kini memiliki sel inspeksi yang menghitung ulang dan menampilkan **ukuran cluster serta tiga contoh ulasan untuk keenam kombinasi**. Jalankan setelah evaluasi/representasi terbentuk. Dengan demikian, distribusi yang pernah diamati untuk satu kombinasi tidak boleh diasumsikan berlaku pada lima kombinasi lainnya.

Distribusi ekstrem pernah terlihat pada Agglomerative:

| Representasi | Ukuran cluster yang pernah tercatat |
|---|---|
| TF-IDF | 1.313, 1.175, 3, 3, 5; satu baris nol dikecualikan |
| Word2Vec | 1.276, 1.221, 1, 1, 1 |
| IndoBERT | 4, 14, 2.452, 6, 24 |

Angka di atas adalah keluaran pemeriksaan terdahulu dan perlu diverifikasi ulang setelah menjalankan versi notebook terkini. Distribusi tersebut menunjukkan pembagian sangat timpang: Agglomerative tetap membuat lima cluster, tetapi sebagian cluster hanya berisi sedikit ulasan atau hampir semua ulasan terkumpul di satu kelompok. Karena itu, contoh singleton bukan dasar yang cukup untuk menyimpulkan sebuah tema umum.

Interpretasi tema berdasarkan contoh yang pernah diberikan:

| Cluster | Perkiraan tema dari contoh | Catatan |
|---:|---|---|
| 0 | Keterlambatan pesanan dan masalah layanan/pengembalian dana | Contoh cenderung berisi keluhan pengiriman. |
| 1 | Apresiasi terhadap promosi, voucher, dan kemudahan belanja | Contoh cenderung positif. |
| 2 | Pengalaman campuran tentang transaksi, voucher, kurir, dan pesanan | Cluster terbesar dan heterogen. |
| 3 | Pengiriman serta performa aplikasi | Ada ulasan keluhan dan pujian. |
| 4 | Fitur aplikasi dan kemudahan penggunaan | Contoh membahas navigasi, fitur, kepraktisan, dan pembayaran. |

Tema di atas hanya interpretasi manual dari sejumlah kecil contoh, dan konfigurasi representasi/algoritma harus dipastikan dari sel inspeksi ketika contoh tersebut dibuat. Nomor cluster hanyalah ID arbitrer, bukan urutan sentimen.

## 9. Kesimpulan dan batasan

Hasil numerik terdahulu mendukung Word2Vec + Agglomerative sebagai kombinasi terbaik di antara konfigurasi yang diuji. Namun, distribusi cluster Agglomerative yang sangat timpang merupakan batasan penting: skor metrik saja tidak cukup untuk menyatakan cluster mudah ditafsirkan atau bermanfaat. Notebook sekarang menampilkan distribusi dan contoh untuk seluruh kombinasi sehingga K-Means dan Agglomerative dapat dinilai berdampingan.

Batasan eksperimen:

- Sampel maksimum 2.500 ulasan dan satu seed.
- `k=5` ditentukan di awal, belum dibandingkan dengan beberapa nilai k.
- Word2Vec dilatih dari korpus terbatas dan memakai rata-rata vektor kata.
- IndoBERT tidak di-fine-tune pada domain Alfagift.
- Polarity berasal dari lexicon, bukan label manual.
- Metrik Euclidean dan cosine tidak mengukur geometri yang sama.
- Agglomerative cenderung mahal dan dapat membentuk ukuran cluster sangat timpang.
- Contoh ulasan tiap cluster perlu ditinjau bersama distribusi ukuran dan kata/frasa khasnya.

## 10. Menjalankan notebook dan menyimpan hasil

Jalankan sel notebook secara berurutan dari atas:

1. Import dan konfigurasi.
2. Memuat serta mengambil sampel data.
3. Membentuk TF-IDF, Word2Vec, dan IndoBERT.
4. Menjalankan enam kombinasi clustering dan evaluasi.
5. Membandingkan distribusi serta contoh cluster.
6. Menjalankan sel simpan hasil.

Tabel metrik disimpan pada `output/clustering_comparison.csv`. Sel inspeksi distribusi menampilkan hasil di notebook; hasil detail distribusi/contoh tidak disimpan ke CSV.

## 11. Berkas terkait

- Notebook: `eksperimen_clustering_alfagift.ipynb`
- Data bersih: `output/data_clean.csv`
- Hasil metrik: `output/clustering_comparison.csv`
- Data ulasan mentah proyek: `df_alfagift.csv`
