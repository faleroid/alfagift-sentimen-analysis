# Dokumentasi Eksperimen Clustering Ulasan Alfagift

## 1. Ringkasan

Eksperimen ini membandingkan tiga cara merepresentasikan teks ulasan aplikasi Alfagift—TF-IDF, Word2Vec, dan IndoBERT—serta dua algoritma clustering, K-Means dan Agglomerative Clustering. Tujuan utamanya adalah melihat representasi dan algoritma mana yang menghasilkan kelompok ulasan dengan pemisahan internal yang baik, lalu membandingkannya secara eksploratif dengan label sentimen `polarity` yang sudah tersedia.

Eksperimen dijalankan pada 2.500 ulasan yang dipilih dari `output/data_clean.csv`, menggunakan kolom `text_final`. Keenam kombinasi clustering menggunakan kumpulan ulasan yang sama dan jumlah cluster yang sama, yaitu lima. Hasil lengkap yang dirujuk dalam dokumen ini juga tersedia di notebook `eksperimen_clustering_alfagift.ipynb`.

> **Catatan reproduksi penting:** sel pemeriksaan contoh cluster pada notebook saat ini memiliki konfigurasi awal `INSPECT_REPRESENTATION = "IndoBERT"` dan `INSPECT_ALGORITHM = "K-Means"`. Tabel jumlah dan contoh cluster yang diberikan untuk dokumentasi perlu dicocokkan dengan pasangan representasi/algoritma yang benar sebelum dianggap sebagai keluaran Word2Vec + Agglomerative. Nama tema cluster di bawah ini adalah interpretasi kualitatif atas contoh yang diberikan, bukan label yang dihasilkan otomatis oleh model.

## 2. Data dan label

### Sumber

- Berkas utama: `output/data_clean.csv`.
- Kolom teks yang dipakai: `text_final`, yaitu teks setelah preprocessing pada pipeline proyek.
- Fallback jika berkas bersih tidak ada: `df_alfagift.csv`, kolom `content`.
- Kolom `polarity` dipakai hanya untuk evaluasi eksternal. Label tersebut tidak dipakai untuk melatih representasi atau membentuk cluster.

Pada eksekusi yang tercatat di notebook, distribusi `polarity` dalam sampel 2.500 ulasan adalah:

| Label polarity | Jumlah |
|---|---:|
| positive | 1.390 |
| negative | 1.043 |
| neutral | 67 |

Label ini berasal dari pelabelan lexicon pada proyek dan bukan anotasi manual independen. Oleh karena itu, ARI/NMI mengukur kesesuaian cluster dengan label lexicon, bukan akurasi terhadap ground truth manusia.

### Pembersihan di notebook eksperimen

1. Teks kosong dihapus.
2. Teks dikonversi menjadi huruf kecil dan spasi tepi dihapus.
3. Duplikasi teks dibuang.
4. Ulasan dengan kurang dari dua token dibuang.
5. Jika jumlah data melebihi 2.500, diambil sampel acak tetap dengan `random_state=42`.

Semua metode menerima teks yang sama agar hasil perbandingan tidak dipengaruhi perbedaan sampel. Data `text_final` sudah melalui preprocessing yang dijelaskan dalam notebook ekstraksi proyek (termasuk normalisasi dan penghapusan stopword/stemming sesuai pipeline sebelumnya). Pada notebook clustering, tidak ada stemming atau normalisasi slang baru yang dijalankan.

## 3. Pipeline eksperimen

### 3.1 Persiapan dan kontrol eksperimen

Konfigurasi utama:

| Parameter | Nilai |
|---|---:|
| Seed sampling dan K-Means | 42 |
| Jumlah ulasan maksimum | 2.500 |
| Jumlah cluster (`k`) | 5 |
| Batas fitur TF-IDF | 5.000 |
| Dimensi Word2Vec | 100 |
| Model IndoBERT | `indobenchmark/indobert-base-p1` |
| Panjang token maksimum IndoBERT | 256 |
| Batch inferensi IndoBERT | 16 |

`k=5` ditetapkan sama untuk semua kombinasi agar perbandingan langsung lebih konsisten. Ini bukan bukti bahwa lima adalah jumlah cluster paling tepat. Eksperimen belum melakukan pencarian nilai `k`.

### 3.2 Representasi TF-IDF

Teks diubah menjadi matriks bobot TF-IDF menggunakan `TfidfVectorizer` dengan pengaturan berikut:

- unigram dan bigram (`ngram_range=(1, 2)`),
- maksimum 5.000 fitur,
- `min_df=2` untuk mengabaikan fitur yang hanya muncul pada satu dokumen,
- `max_df=0.95` untuk mengabaikan fitur yang muncul pada hampir seluruh dokumen,
- `sublinear_tf=True` untuk mengurangi pengaruh frekuensi term yang sangat tinggi.

Dimensi hasil pada eksekusi tercatat adalah **2.500 × 5.000**. Matriks TF-IDF bersifat sparse. Vektor dinormalisasi dengan norma L2 sebelum clustering.

TF-IDF memberi bobot berdasarkan kekhasan term dalam korpus. Representasi ini tidak secara langsung memahami sinonim atau konteks; kata-kata berbeda dengan makna serupa dapat berjauhan.

### 3.3 Representasi Word2Vec

Word2Vec dilatih langsung pada token dari korpus ulasan eksperimen. Pengaturan utama:

- 100 dimensi,
- `window=5`,
- `min_count=2`,
- Skip-gram (`sg=1`),
- 15 epoch,
- seed 42.

Setiap ulasan direpresentasikan dengan rata-rata vektor Word2Vec untuk kata-kata yang ada di vocabulary. Kata di luar vocabulary diabaikan. Pada eksekusi tercatat, matriksnya berukuran **2.500 × 100**, dan tidak ada ulasan yang seluruh tokennya gagal ditemukan di vocabulary.

Rata-rata vektor menghasilkan satu embedding per ulasan dengan cara sederhana. Urutan kata dan komposisi kalimat tidak dipertahankan sepenuhnya, sehingga negasi atau hubungan antarfrasa bisa kurang terwakili.

### 3.4 Representasi IndoBERT

Tokenizer dan model `indobenchmark/indobert-base-p1` dimuat melalui Transformers. Model digunakan dalam mode evaluasi/inferensi tanpa fine-tuning. Setiap ulasan ditokenisasi dengan truncation maksimum 256 token. Vektor token `[CLS]` dari keluaran hidden state digunakan sebagai representasi seluruh ulasan.

Dimensi hasil pada eksekusi tercatat **2.500 × 768**. Inferensi tercatat dijalankan pada CPU. IndoBERT memberi representasi kontekstual, tetapi dalam eksperimen ini model tidak dilatih khusus untuk sentimen atau clustering Alfagift. Karena itu, embedding yang baik secara umum tidak otomatis membentuk kelompok yang sesuai dengan polarity.

### 3.5 Normalisasi dan algoritma clustering

Sebelum clustering, semua representasi dinormalisasi ke norma L2.

**K-Means** dijalankan dengan lima cluster, `random_state=42`, dan `n_init=10`. Algoritma ini membentuk centroid dan mengalokasikan tiap ulasan ke centroid terdekat. K-Means meminimalkan variasi dalam cluster menurut geometri yang digunakan, dan biasanya paling sesuai untuk cluster yang relatif kompak.

**Agglomerative Clustering** dijalankan dengan lima cluster, cosine distance, dan average linkage. Algoritma ini mulai dari kelompok-kelompok kecil lalu menggabungkannya bertahap berdasarkan jarak rata-rata antarkelompok. Cosine distance dipilih agar kemiripan arah vektor teks menjadi dasar pengelompokan.

### 3.6 Evaluasi

Metrik yang dicatat:

- **Silhouette cosine**: mengukur kerapatan dalam cluster dan jarak terhadap cluster terdekat. Lebih tinggi biasanya lebih baik; nilai mendekati nol menunjukkan overlap atau pemisahan lemah.
- **Davies–Bouldin**: membandingkan sebaran intra-cluster dengan jarak antar-cluster. Lebih rendah biasanya lebih baik.
- **Calinski–Harabasz**: rasio dispersi antar-cluster terhadap dispersi dalam cluster. Lebih tinggi biasanya lebih baik.
- **ARI vs polarity**: kesesuaian partisi cluster dengan label `polarity`, dengan penyesuaian terhadap kecocokan acak. Nilai lebih tinggi menunjukkan kesesuaian lebih besar.
- **NMI vs polarity**: informasi bersama yang dinormalisasi antara cluster dan polarity. Nilai lebih tinggi menunjukkan hubungan yang lebih kuat.

Silhouette dihitung dengan cosine distance dan memakai sampel internal maksimum 1.500 baris bila diperlukan. Davies–Bouldin serta Calinski–Harabasz memakai geometri Euclidean. Karena metrik internal tersebut memakai sudut pandang geometri berbeda, nilainya perlu dibaca bersama, bukan dijadikan satu peringkat tunggal. ARI/NMI bersifat eksternal dan memakai label lexicon yang tidak sepenuhnya independen.

## 4. Hasil kuantitatif

| Representasi | Algoritma | Silhouette (cosine) | Davies–Bouldin | Calinski–Harabasz | Cluster terbentuk | ARI vs polarity | NMI vs polarity |
|---|---|---:|---:|---:|---:|---:|---:|
| Word2Vec | Agglomerative | **0.394580** | **1.534227** | 407.947571 | 5 | **0.406515** | **0.296255** |
| IndoBERT | Agglomerative | 0.379714 | 1.680461 | 23.927763 | 5 | 0.013471 | 0.019105 |
| Word2Vec | K-Means | 0.242070 | 2.207105 | **554.775818** | 5 | 0.230545 | 0.253406 |
| IndoBERT | K-Means | 0.166900 | 2.330410 | 251.446793 | 5 | 0.086040 | 0.114387 |
| TF-IDF | K-Means | 0.014916 | 8.676529 | 16.016459 | 5 | 0.234877 | 0.259431 |
| TF-IDF | Agglomerative | 0.003612 | 6.177484 | 6.186604 | 5 | 0.391999 | 0.283837 |

### Ringkasan temuan

1. **Word2Vec + Agglomerative** mendapat Silhouette tertinggi (0.394580), Davies–Bouldin terendah (1.534227), serta ARI (0.406515) dan NMI (0.296255) tertinggi. Di antara konfigurasi yang diuji, ini kandidat paling seimbang untuk pemisahan internal dan kesesuaian terhadap polarity.
2. **IndoBERT + Agglomerative** memiliki Silhouette cukup tinggi (0.379714), tetapi ARI/NMI hampir nol. Ini menandakan struktur cluster menurut cosine cukup terpisah, namun pembagiannya nyaris tidak mengikuti label polarity. Cluster dapat menangkap kesamaan konteks/topik lain, tetapi hal itu perlu diperiksa dari isi ulasan dan tidak bisa disimpulkan dari metrik saja.
3. **Word2Vec + K-Means** memperoleh Calinski–Harabasz tertinggi (554.775818), tetapi Silhouette dan ARI lebih rendah daripada Word2Vec + Agglomerative. CH menggunakan geometri Euclidean, sedangkan Silhouette di sini memakai cosine, sehingga perbedaan peringkat tidak mengejutkan.
4. **TF-IDF** memiliki Silhouette yang sangat rendah untuk kedua algoritma (0.014916 dan 0.003612). Namun, TF-IDF + Agglomerative memperoleh ARI 0.391999, mendekati Word2Vec + Agglomerative. Artinya, kemiripan dengan label polarity dapat terlihat walaupun struktur menurut Silhouette cosine hampir tidak terpisah.
5. Semua konfigurasi menghasilkan lima cluster karena `n_clusters=5` ditentukan di awal. Kolom jumlah cluster terbentuk memastikan kelima cluster tidak kosong, tetapi tidak menunjukkan bahwa ukuran cluster seimbang.

## 5. Interpretasi cluster dari contoh ulasan

Jumlah ulasan dan contoh berikut berasal dari tabel pemeriksaan cluster yang diberikan:

| Cluster | Jumlah ulasan | Proporsi dari 2.500 | Perkiraan tema berdasarkan contoh |
|---:|---:|---:|---|
| 0 | 398 | 15.9% | Keterlambatan pesanan dan masalah pelayanan/pengembalian dana |
| 1 | 182 | 7.3% | Apresiasi terhadap belanja, promosi, voucher, dan penghematan |
| 2 | 968 | 38.7% | Pengalaman campuran: transaksi/voucher, kurir, pesanan, dan ulasan positif; tema paling heterogen |
| 3 | 709 | 28.4% | Pengalaman pengiriman dan penggunaan aplikasi yang bercampur antara keluhan dan pujian |
| 4 | 243 | 9.7% | Fitur aplikasi, kemudahan navigasi, kepraktisan, dan pembayaran |

### Penjelasan kualitatif

- **Cluster 0 — pengiriman dan layanan bermasalah.** Contoh berulang menyebut pesanan lambat, waktu pengantaran, status pesanan, respons layanan, dan uang kembali. Nada contoh cenderung negatif.
- **Cluster 1 — manfaat dan promosi.** Contoh berisi pujian terhadap pengantaran, kemudahan belanja, voucher, promosi, gratis ongkir, atau penghematan. Nada contoh cenderung positif.
- **Cluster 2 — keluhan/pengalaman belanja campuran.** Sampel mencakup perubahan harga atau voucher saat checkout, kurir, kemasan, serta ulasan positif. Karena ukurannya paling besar dan contohnya beragam, nama ini hanya deskriptif dan perlu validasi lebih lanjut.
- **Cluster 3 — pengiriman dan performa aplikasi.** Contoh menyebut estimasi atau status pengiriman, tetapi juga memuat pengalaman aplikasi yang nyaman atau cepat. Cluster ini tidak mewakili satu polaritas tunggal.
- **Cluster 4 — fitur dan kemudahan aplikasi.** Contoh membahas navigasi, kelengkapan fitur, pengalaman belanja praktis, harga, dan metode pembayaran.

Nomor cluster hanyalah ID arbitrer dari algoritma. Cluster 0 tidak berarti kelas negatif dan cluster 4 tidak berarti kelas positif. Contoh ulasan yang ditampilkan juga hanya lima per cluster; label tema harus dianggap hipotesis interpretatif, bukan keluaran supervised.

## 6. Kesimpulan

Pada sampel dan konfigurasi ini, **Word2Vec + Agglomerative** merupakan kandidat terbaik secara keseluruhan: memiliki Silhouette tertinggi, Davies–Bouldin terendah, dan kesesuaian tertinggi dengan polarity lexicon. Cluster yang diperiksa tampak mencakup beberapa tema layanan Alfagift—keterlambatan/pesanan, promosi dan manfaat belanja, transaksi/kurir, performa aplikasi, serta fitur dan kemudahan—tetapi sejumlah kelompok mencampur sentimen positif dan negatif.

Hasil ini menunjukkan bahwa clustering tidak sama dengan klasifikasi sentimen. Ulasan dapat dikelompokkan berdasarkan tema meskipun polaritasnya berbeda, dan sebaliknya. Karena itu, hasil sebaiknya dipakai sebagai eksplorasi isu pengguna, bukan sebagai pengganti label sentimen atau bukti bahwa lima tema tersebut merupakan taksonomi final.

## 7. Batasan dan langkah lanjutan

- Hanya satu sampel maksimum 2.500 ulasan dan satu seed yang dievaluasi; hasil dapat berubah pada sampel lain.
- Jumlah cluster ditetapkan lima, bukan dipilih lewat evaluasi berbagai nilai `k`.
- Word2Vec dilatih dari korpus proyek yang terbatas dan diringkas dengan rata-rata token.
- IndoBERT dipakai sebagai model pretrained tanpa fine-tuning khusus untuk sentimen atau domain ulasan aplikasi.
- ARI/NMI mengandalkan label lexicon `polarity`, yang berpotensi memiliki kesalahan dan bias.
- Interpretasi tema saat ini dilakukan manual berdasarkan contoh, bukan ekstraksi kata kunci sistematis atau penilaian anotator.
- Ukuran cluster tidak seimbang; cluster 2 mencakup sekitar 38.7% sampel dan cluster 1 hanya 7.3%.
- Nilai Davies–Bouldin/Calinski–Harabasz berbasis Euclidean, sementara Silhouette berbasis cosine. Perbandingan lintas representasi perlu mempertimbangkan perbedaan geometri tersebut.

Langkah lanjutan yang disarankan untuk laporan final adalah memastikan ulang konfigurasi sel inspeksi cluster agar sesuai dengan model terbaik, mengevaluasi beberapa nilai `k`, menguji kestabilan lintas seed/sampel, mencetak kata kunci paling khas per cluster, dan meminta anotasi manual terhadap sampel ulasan dari tiap cluster.

## 8. Berkas terkait

- Notebook eksperimen: `eksperimen_clustering_alfagift.ipynb`
- Dataset bersih: `output/data_clean.csv`
- Dataset ulasan mentah: `df_alfagift.csv`
