# Analisis Sentimen Ulasan Aplikasi Alfagift

## Deskripsi Proyek

Proyek ini merupakan penelitian dan eksperimen dalam bidang Natural Language Processing (NLP) yang berfokus pada analisis sentimen terhadap ulasan pengguna aplikasi Alfagift di Google Play. Tujuannya adalah mengidentifikasi apakah suatu ulasan bersifat positif, negatif, atau netral berdasarkan isi teks, sehingga dapat digunakan untuk memahami persepsi pengguna terhadap kualitas layanan, performa aplikasi, dan pengalaman belanja yang disediakan oleh Alfagift.

Penelitian ini dilakukan dengan pendekatan pembelajaran mesin dan deep learning, serta memanfaatkan teknik pre-processing teks dalam bahasa Indonesia seperti case folding, slang normalization, stopword removal, tokenisasi, dan stemming menggunakan Sastrawi. Untuk instrumen model, proyek ini mengevaluasi beberapa pendekatan, termasuk TF-IDF dengan Random Forest dan SVM, Word2Vec dengan Random Forest, serta model LSTM berbasis embedding.

## Latar Belakang

Aplikasi Alfagift merupakan layanan digital yang digunakan untuk mendukung aktivitas belanja dan transaksi di Alfamart. Ulasan pengguna di Google Play menjadi sumber data yang sangat berharga karena merepresentasikan pengalaman nyata pelanggan terhadap aplikasi, mulai dari kenyamanan transaksi, kecepatan pengiriman, kualitas layanan, keamanan sistem, hingga bug dan error yang dihadapi saat menggunakan aplikasi.

Dari sekian banyak ulasan, tidak semua komentar memiliki makna yang sama. Beberapa ulasan mengandung keluhan, beberapa memuji fitur, sementara yang lain bersifat netral. Oleh karena itu, analisis sentimen diperlukan untuk mengklasifikasikan komentar tersebut secara otomatis dan konsisten.

## Tujuan Penelitian

1. Mengumpulkan data ulasan pengguna aplikasi Alfagift dari Google Play.
2. Melakukan pembersihan data teks dan normalisasi bahasa untuk bahasa Indonesia.
3. Melabeli sentimen berdasarkan lexicon sentiment yang sudah disiapkan.
4. Membangun model analisis sentimen berbasis teks.
5. Membandingkan beberapa pendekatan model untuk menemukan pendekatan yang paling sesuai.
6. Menyimpan model dan data hasil preprocessing agar dapat digunakan kembali untuk prediksi.

## Sumber Data

Data diperoleh dari Google Play Store menggunakan library `google_play_scraper` dengan rentang data review yang cukup besar. Dataset utama disimpan pada file:

- `df_alfagift.csv`

File ini berisi kolom-kolom seperti:

- `reviewId`
- `userName`
- `userImage`
- `content`
- `score`
- `thumbsUpCount`
- `reviewCreatedVersion`
- `at`
- `replyContent`
- `repliedAt`
- `appVersion`

Selanjutnya, data diproses dan dihasilkan dataset bersih yang tersimpan di:

- `output/data_clean.csv`

## Struktur Dataset Hasil Pembersihan

Dataset hasil preprocessing memiliki kolom berikut:

- `content`: teks asli ulasan
- `score`: skor rating dari Google Play
- `text_clean`: hasil pembersihan karakter dan tanda baca
- `text_casefoldingText`: hasil lowercase
- `text_slangwords`: normalisasi kata slang
- `text_tokenizingText`: hasil tokenisasi
- `text_stopword`: hasil penghapusan stopword
- `text_final`: teks akhir yang siap diproses model
- `polarity_score`: skor sentimen berdasarkan lexicon
- `polarity`: label sentimen (`positive`, `negative`, `neutral`)

Berdasarkan dataset hasil pembersihan, distribusi label sentimen terdiri dari tiga kelas utama:

- `positive`
- `negative`
- `neutral`

Sebanyak 12.000 ulasan diproses dalam data bersih ini, sehingga cocok untuk eksperimen klasifikasi multi-kelas.

## Metodologi Penelitian

### 1. Pengumpulan Data

Pada notebook `data_collect.ipynb`, proyek mengambil data ulasan aplikasi dengan menggunakan API scraper Google Play. Proses ini dilakukan dengan parameter bahasa Indonesia (`lang='id'`) dan negara Indonesia (`country='id'`).

Tujuannya adalah memperoleh ulasan pengguna yang relevan secara lokal dan representatif untuk konteks pasar Indonesia.

### 2. Preprocessing Teks

Pada notebook `data_extract.ipynb`, dilakukan serangkaian tahapan preprocessing teks untuk memastikan bahasa yang masuk ke model bersih dan konsisten.

Tahapan yang dilakukan meliputi:

- Penghapusan tag mention dan hashtag
- Penghapusan URL
- Penghapusan angka
- Penghapusan karakter khusus dan tanda baca
- Lowercasing / case folding
- Normalisasi kata slang
- Tokenisasi kalimat menjadi token per kata
- Penghapusan stopword
- Stemming dengan Sastrawi

Contoh fungsi preprocessing yang digunakan dalam notebook:

- `cleaningText()`
- `casefoldingText()`
- `tokenizingText()`
- `filteringText()`
- `stemmingText()`
- `fix_slangwords()`

Pustaka yang digunakan:

- `re` untuk regex
- `nltk` untuk tokenisasi dan stopword
- `Sastrawi.Stemmer.StemmerFactory` untuk stemming bahasa Indonesia
- `pandas` untuk manipulasi data

### 3. Labeling Sentimen

Label sentimen ditentukan berdasarkan lexicon sentiment Indonesia. Dua file lexicon yang digunakan adalah:

- `lexicon/lexicon_positive.csv`
- `lexicon/lexicon_negative.csv`

Setiap kata pada artikel atau komentar diberi skor berdasarkan apakah kata tersebut termasuk kata positif atau negatif. Proses ini dilakukan dengan fungsi `sentiment_analysis_lexicon_indonesia()`, yang menghitung total skor kata dalam teks. Setelah itu:

- jika skor > 0 → `positive`
- jika skor < 0 → `negative`
- jika skor == 0 → `neutral`

Langkah ini memungkinkan label sentimen dibangun secara otomatis dari isi teks sebelum model machine learning dilatih.

## Model yang Dikembangkan

Notebook `model.ipynb` berisi eksperimen terhadap beberapa pendekatan klasifikasi sentimen.

### A. TF-IDF + Random Forest

Pendekatan ini menggunakan:

- `TfidfVectorizer`
- `max_features=5000`
- `min_df=3`
- `max_df=0.85`
- `ngram_range=(1, 2)`

Classifier yang dipakai:

- `RandomForestClassifier`

Konfigurasi model:

- `n_estimators=200`
- `min_samples_split=10`
- `min_samples_leaf=4`
- `max_features='sqrt'`
- `class_weight='balanced'`

Model ini disimpan ke:

- `assets/tf_idf.joblib`
- `assets/rf_tfidf.joblib`

### B. TF-IDF + SVM

Model ini memanfaatkan `LinearSVC` untuk klasifikasi sentimen yang berbasis vektor TF-IDF.

Konfigurasi:

- `LinearSVC(random_state=42, C=1.0)`

Model disimpan ke:

- `assets/svm_tfidf.joblib`

### C. Word2Vec + Random Forest

Pada pendekatan ini, teks diproses menjadi token per kata lalu dibentuk vektor rata-rata (average vector) menggunakan `Word2Vec`.

Langkahnya:

- tokenisasi kalimat
- pembentukan model Word2Vec dengan `vector_size=100`
- pembuatan representasi vektor rata-rata per kalimat
- klasifikasi menggunakan `RandomForestClassifier`

Model disimpan ke:

- `assets/rf_w2v.joblib`
- `assets/word2vec.model`

### D. LSTM

Proyek ini juga mencakup eksperimen deep learning berbasis LSTM untuk membandingkan performa model sequence-based dengan pendekatan tradisional.

Tahapan:

- tokenisasi teks dengan `Tokenizer`
- padding sequence dengan panjang `maxlen=100`
- oversampling untuk menangani ketidakseimbangan data (`RandomOverSampler`)
- pembuatan model LSTM dengan embedding layer, `Bidirectional(LSTM)`, dan dense layer
- penggunaan `ModelCheckpoint` dan `EarlyStopping`

Model tersimpan di:

- `assets/best_model.keras`
- `assets/tokenizer.pickle`

## Evaluasi dan Pengujian

Seluruh model dievaluasi dengan membagi data menjadi data latih dan data uji menggunakan `train_test_split`, dengan strategi stratifikasi untuk menjaga distribusi kelas tetap seimbang.

Metode evaluasi yang dipakai mencakup:

- `accuracy_score`
- `classification_report`
- `confusion_matrix`

Pada notebook, model-model tersebut dibandingkan dalam hal performa klasifikasi terhadap sentimen positif, negatif, dan netral.

## Struktur Direktori Proyek

```text
sentimen-analyze-alfagift/
├── assets/
│   ├── best_model.keras
│   ├── rf_tfidf.joblib
│   ├── rf_w2v.joblib
│   ├── svm_tfidf.joblib
│   ├── tf_idf.joblib
│   ├── tokenizer.pickle
│   ├── word2vec.model
│   └── ...
├── lexicon/
│   ├── lexicon_negative.csv
│   └── lexicon_positive.csv
├── slang/
│   ├── slang.csv
│   └── slang-custom.csv
├── output/
│   └── data_clean.csv
├── data_collect.ipynb
├── data_extract.ipynb
├── model.ipynb
├── df_alfagift.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## Dependensi

Proyek ini menggunakan beberapa library utama yang terdapat di file `requirements.txt`:

```txt
gensim==4.4.0
joblib==1.4.2
numpy==2.4.2
pandas==3.0.0
tensorflow==2.20.0
```

Di dalam lingkungan kerja juga digunakan library tambahan seperti:

- `scikit-learn`
- `nltk`
- `Sastrawi`
- `google_play_scraper`

## Cara Menjalankan Proyek

### 1. Persiapan lingkungan

```bash
python -m venv venv
source venv/bin/activate   # Linux/macOS
# atau
venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

### 2. Menjalankan notebook pengumpulan data

Buka `data_collect.ipynb` dan jalankan semua sel. Notebook ini akan mengambil ulasan aplikasi Alfagift dari Google Play dan menyimpannya ke `df_alfagift.csv`.

### 3. Menjalankan preprocessing

Buka `data_extract.ipynb` dan jalankan semua sel. Proses ini akan:

- membersihkan teks,
- mengubah ke lowercase,
- normalisasi slang,
- tokenisasi,
- stopword removal,
- stemming,
- labeling sentimen,
- menyimpan hasil ke `output/data_clean.csv`.

### 4. Menjalankan training model

Buka `model.ipynb` dan jalankan semua sel. Notebook ini akan:

- memisahkan data latih dan uji,
- membangun vektor TF-IDF atau Word2Vec,
- melatih model Random Forest, SVM, atau LSTM,
- mengevaluasi akurasi,
- menyimpan model ke folder `assets`.

## Hasil yang Diharapkan

Proyek ini menghasilkan beberapa artefak model yang siap digunakan untuk klasifikasi sentimen, di antaranya:

- dataset hasil preprocessing,
- model klasik berbasis TF-IDF,
- model berbasis Word2Vec,
- model deep learning LSTM,
- tokenizer untuk prediksi teks baru.

Artefak ini memungkinkan pengujian terhadap kalimat baru untuk mengidentifikasi sentimen seperti:

- `POSITIVE`
- `NEGATIVE`
- `NEUTRAL`

## Kelebihan Penelitian

1. Menggunakan data asli dari ulasan pengguna aplikasi nyata.
2. Menerapkan rangkaian preprocessing yang disesuaikan untuk bahasa Indonesia.
3. Menggabungkan pendekatan machine learning dan deep learning.
4. Memanfaatkan lexicon sentiment untuk labeling awal.
5. Menyediakan model yang dapat dipelajari dan dikembangkan lebih lanjut.

## Keterbatasan

1. Data bersumber dari Google Play, sehingga mencerminkan pengalaman pengguna yang mungkin tidak mewakili seluruh pengguna di semua kondisi.
2. Label sentimen dibuat dengan pendekatan lexicon, sehingga masih bergantung pada kosa kata dan konteks teks.
3. Kinerja model dapat dipengaruhi oleh ketidakseimbangan kelas, khususnya untuk label netral.
4. Proyek ini masih berbentuk eksperimen notebook dan belum dikemas menjadi aplikasi produksi seperti API atau dashboard.

## Potensi Pengembangan di Masa Depan

Beberapa pengembangan yang bisa dilakukan ke depan antara lain:

- membangun API sentiment analysis berbasis Flask/FastAPI,
- mengintegrasikan model ke dashboard analitik,
- melakukan fine-tuning model bahasa Indonesia,
- menambahkan analisis aspek (aspect-based sentiment analysis),
- membandingkan model dengan transformer seperti IndoBERT,
- melakukan ekspor hasil sentimen ke format laporan atau visualisasi.

## Kesimpulan

Proyek analisis sentimen Alfagift ini merupakan studi end-to-end yang mencakup seluruh tahapan dari pengumpulan data, preprocessing, pelabelan, training model, hingga evaluasi. Dengan pendekatan NLP yang tepat, proyek ini berpotensi menjadi alat yang berguna untuk memahami opini pengguna terhadap aplikasi Alfagift secara otomatis, cepat, dan objektif.

Meskipun belum dikemas dalam bentuk produk akhir, penelitian ini memberikan fondasi yang kuat untuk pengembangan sistem analisis sentimen di masa depan serta menjadi referensi bagi penelitian serupa pada domain aplikasi retail dan layanan digital di Indonesia.

## Referensi

- Google Play Scraper
- NLTK
- Sastrawi Stemmer
- Gensim Word2Vec
- scikit-learn
- TensorFlow / Keras

## Penutup

Dokumen ini dibuat untuk menggambarkan konteks, proses, dan hasil dari penelitian analisis sentimen berbasis ulasan aplikasi Alfagift. Proyek ini dapat menjadi titik awal bagi pengembangan sistem sentimen yang lebih canggih dan aplikatif.
