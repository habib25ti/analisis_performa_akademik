# Aplikasi Analisis Performa Akademik Mahasiswa

Aplikasi web interaktif berbasis **Python + Streamlit** untuk **Proyek 3 Aljabar Linier**. Aplikasi ini mengolah nilai mahasiswa menjadi matriks, mencari bobot penilaian melalui Sistem Persamaan Linier (SPL) yang diselesaikan dengan **Operasi Baris Elementer (OBE) manual langkah demi langkah**, lalu mengeksplorasi ruang vektor \(\mathbb{R}^4\), nilai & vektor eigen, serta PCA (Principal Component Analysis).

Semua perhitungan aljabar linier ditampilkan secara transparan — bukan sekadar memanggil fungsi instan.

---

## ✨ Fitur Utama (7 Materi Wajib)

| # | Materi | Implementasi di Aplikasi |
|---|--------|--------------------------|
| 1 | **Dasar Matriks** | Matriks nilai \(X_{m \times 4}\), transpose \(X^T\), rata-rata per mahasiswa \(\bar{x}_{\text{mhs}} = \frac{1}{4}X\mathbf{1}_4\), rata-rata per komponen \(\bar{x}_{\text{komp}} = \frac{1}{m}X^T\mathbf{1}_m\), statistik deskriptif (mean, median, std sampel, min, max). |
| 2 | **Determinan** | \(\det(A)\) matriks koefisien SPL \(4 \times 4\) (ekspansi kofaktor + eliminasi Gauss manual) dan determinan sub-matriks kovarians \(2 \times 2\) (pilih pasangan komponen), status nonsingular/singular, penjelasan makna geometris/aljabar, serta catatan tegas bahwa determinan **bukan** indeks prestasi. |
| 3 | **OBE** | Eliminasi Gauss-Jordan manual dengan *partial pivoting* di `gauss_jordan()`; log setiap operasi baris (\(R_i \leftrightarrow R_j\), \(kR_i\), \(R_i + cR_j\)) beserta matriks augmented hingga RREF. Tidak memakai `np.linalg.solve`/`scipy`. |
| 4 | **SPL Pembobotan** | Sistem \(Aw=b\) dari 3 mahasiswa acuan + kendala \(\sum w_i = 1\). Skenario default MHS-01, MHS-06, MHS-09, target \(b=[86{,}90;\ 74{,}45;\ 84{,}80;\ 1{,}00]\) menghasilkan \(w=[0{,}20;\ 0{,}15;\ 0{,}30;\ 0{,}35]^T\). Uji otomatis \(w_i \ge 0\) dan \(\sum w_i = 1\) (toleransi \(10^{-6}\)), perbandingan dengan `np.linalg.solve(A, b)`, dan fallback bobot manual yang valid. |
| 5 | **Ruang Vektor \(\mathbb{R}^4\)** | Setiap mahasiswa = vektor profil. Kombinasi linier interaktif \(v_{\text{baru}} = \alpha v_a + \beta v_b\) (slider \(\alpha, \beta\)) dan proyeksi ortogonal \(\operatorname{proj}_u(v) = \frac{v \cdot u}{u \cdot u}u\) lengkap dengan \(\|v\|\), \(\|v-u\|\), cosine similarity, sudut, residu ortogonal. |
| 6 | **Nilai & Vektor Eigen (PCA)** | Mean-centering \(X_c = X - \mathbf{1}_m\bar{x}_{\text{komp}}^T\), kovarians sampel \(S = \frac{1}{m-1}X_c^TX_c\), `np.linalg.eigh` diurutkan menurun, rasio variansi terjelaskan & kumulatif, scree plot, skor PC1–PC4. |
| 7 | **Transformasi Linier** | \(\mathbb{R}^4 \to \mathbb{R}^1\): \(y = Xw\) (peringkat, tabel, histogram). \(\mathbb{R}^4 \to \mathbb{R}^2\): proyeksi PCA \(Z = X_cW_2\) berupa scatter plot (PC1, PC2) berlabel `ID_Mahasiswa`, berwarna kategori nilai akhir, dengan *loading vector* Tugas, Kuis, UTS, UAS. |

### Pengelolaan Data & Privasi

- **Dataset bawaan** `dataset_nilai_mahasiswa.csv` (12 mahasiswa anonim `MHS-01`–`MHS-12`).
- **Impor CSV** dengan kolom wajib `ID_Mahasiswa, Tugas, Kuis, UTS, UAS` (pencocokan nama kolom tidak peka huruf besar-kecil).
- **Input/edit manual** melalui tabel interaktif (tambah baris dengan tombol `+`, edit sel, lalu tekan *Terapkan perubahan tabel*).
- **Validasi**: minimal 10 mahasiswa × 4 komponen; semua nilai numerik 0–100; tidak ada sel kosong pada kolom nilai.
- **Privasi**: ID wajib anonim format `MHS-xx`. Kolom bernama `nama`/`nim` (termasuk variasi seperti `Nama`, `NIM`, `Nama Mahasiswa`) otomatis dihapus, tidak pernah ditampilkan, dan UI menampilkan peringatan privasi. ID yang kosong, tidak anonim, atau duplikat dinormalisasi menjadi `MHS-01`, `MHS-02`, ....

---

## 📁 Struktur Proyek

```
analisis_akademik/
├── app.py                      # Antarmuka utama Streamlit (navigasi sidebar 2 kelompok/6 halaman, state management)
├── linalg_core.py              # Operasi matriks murni, determinan, OBE Gauss-Jordan, SPL,
│                               # ruang vektor, PCA, validasi data & anonimisasi
├── visualization.py            # Grafik Matplotlib (profil batang/radar, peringkat, histogram,
│                               # scree plot, scatter PCA + loading vector, proyeksi 1D PC1)
├── dataset_nilai_mahasiswa.csv # Dataset bawaan 12 mahasiswa anonim
├── requirements.txt            # Dependensi Python
└── README.md                   # Dokumentasi ini
```

---

## ⚙️ Instalasi

Prasyarat: **Python ≥ 3.10** (diuji dengan Python 3.15.3, Streamlit 1.69.0, NumPy 2.6.0, pandas 3.1.2, Matplotlib 3.11.2; versi minimum dependensi di `requirements.txt` kompatibel dengan Python 3.10).

### Windows (PowerShell / CMD)

```bash
cd analisis_akademik
py -m venv .venv
.venv\Scripts\activate
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
```

### Linux / macOS

```bash
cd analisis_akademik
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> Jika perintah `python` tidak dikenali di Windows, gunakan `py` (Python Launcher) seperti contoh di atas.

---

## ▶️ Menjalankan Aplikasi

Dari folder proyek (`analisis_akademik`):

```bash
streamlit run app.py
```

Alternatif bila `streamlit` tidak ada di `PATH`:

```bash
py -m streamlit run app.py
```

Browser akan terbuka otomatis di `http://localhost:8501`. Hentikan server dengan `Ctrl+C`.

---

## 📖 Panduan Penggunaan

Aplikasi terdiri atas **sidebar** dan **area konten utama**. Sidebar memuat ringkasan data, tombol muat ulang dataset bawaan, **navigasi halaman yang dikelompokkan menjadi 2 kelompok**, dan ringkasan **Bobot Aktif**. Klik tombol halaman pada sidebar untuk berpindah tampilan; hanya halaman yang aktif dirender.

| Kelompok Sidebar | Halaman |
|---|---|
| **Fitur Utama (Core Engine)** | Data & Matriks X · Nilai Akhir & Grafik Profil · Proyeksi PCA |
| **Modul Eksplorasi & Validasi Matematis** | Kalibrasi Bobot SPL & Langkah OBE · Validasi Determinan & Nonsingularitas · Eksplorasi Ruang Vektor R^4 |

### Kelompok 1 — Fitur Utama (Core Engine)

#### 1. Data & Matriks X
1. **Kelola Data** (expander):
   - *Impor CSV*: unggah file CSV (tersedia tombol unduh template). Jika valid, data langsung dipakai; jika gagal, daftar kesalahan ditampilkan.
   - *Input/edit manual*: ubah sel atau tambah baris, lalu klik **Terapkan perubahan tabel**.
   - Tombol **Muat ulang dataset bawaan** ada di sidebar.
2. Lihat tabel data aktif dan unduh CSV anonim.
3. Lihat matriks \(X\) (\(m \times 4\)) dan \(X^T\) (\(4 \times m\)).
4. Lihat perhitungan rata-rata per mahasiswa berbasis \(X\mathbf{1}_4/4\) (dengan kolom jumlah antara) dan rata-rata per komponen berbasis \(X^T\mathbf{1}_m/m\), lengkap dengan verifikasi kesamaan terhadap `X.mean(axis=1)` / `X.mean(axis=0)`.
5. Lihat tabel statistik deskriptif per komponen.

#### 2. Nilai Akhir & Grafik Profil
1. **Transformasi \(\mathbb{R}^4 \to \mathbb{R}^1\)**: contoh perhitungan, tabel peringkat nilai akhir \(y = Xw\) (beserta kategori A/B/C/D), kartu ringkasan (rata-rata, tertinggi, terendah, median), grafik peringkat, dan histogram distribusi. Bobot aktif yang dipakai adalah bobot terakhir dari halaman **Kalibrasi Bobot SPL & Langkah OBE** (atau bobot default jika belum diubah).
2. **Perbandingan profil antar mahasiswa**: multiselect mahasiswa (disarankan 2–5) menampilkan grafik batang berkelompok dan radar.

#### 3. Proyeksi PCA
1. **Mean-centering**: rata-rata komponen, matriks \(X_c\) (di expander), verifikasi jumlah kolom \(X_c = 0\).
2. **Matriks kovarians \(S\)** \(4 \times 4\) beserta interpretasi elemen dan verifikasi simetri.
3. **Eigenvalue & eigenvector**: tabel \(\lambda_k\), rasio variansi, kumulatif, matriks eigenvector \(V\), verifikasi \(\sum \text{rasio} = 100\%\) dan \(Sv_k = \lambda_k v_k\).
4. **Scree plot** (bar + garis kumulatif).
5. **Proyeksi PCA**:
   - Tabel skor PC1–PC4 (di expander) beserta nilai akhir dan kategori.
   - Scatter plot 2D (PC1, PC2) berlabel ID, warna kategori nilai akhir, panah *loading vector* Tugas/Kuis/UTS/UAS.
   - Proyeksi 1D ke PC1 (lollipop).
   - Ringkasan transformasi linier yang digunakan.

> Determinan sub-matriks kovarians \(2 \times 2\) tidak lagi di halaman ini, melainkan di halaman **Validasi Determinan & Nonsingularitas** (kelompok Modul Eksplorasi & Validasi Matematis).

### Kelompok 2 — Modul Eksplorasi & Validasi Matematis

#### 4. Kalibrasi Bobot SPL & Langkah OBE
1. **Skenario SPL**: pilih 3 mahasiswa acuan dan target nilai akhirnya. Tombol **Skenario default** mengembalikan MHS-01, MHS-06, MHS-09 dengan target 86,90; 74,45; 84,80.
2. Lihat matriks \(A\), vektor \(b\), dan status cepat \(\det(A)\). Validasi determinan lengkap ada di halaman **Validasi Determinan & Nonsingularitas**.
3. **Log OBE manual**: setiap langkah berisi operasi baris dan matriks augmented setelah operasi, hingga RREF.
4. **Solusi OBE vs `np.linalg.solve`**: tabel perbandingan dan galat maksimum.
5. **Uji kelayakan bobot**: \(w_i \ge 0\), \(\sum w_i = 1\) (toleransi \(10^{-6}\)), dan \(\det(A) \neq 0\).
   - Jika bobot negatif, \(\det(A) \approx 0\), atau jumlah bobot ≠ 1, muncul peringatan informatif dan sistem otomatis beralih ke **bobot manual (fallback)**.
   - Bobot manual dapat diubah (nilai 0–1); jika jumlahnya tidak 1, sistem memakai bobot default `[0.20, 0.15, 0.30, 0.35]` yang valid. Centang *Gunakan bobot manual* untuk memaksa mode manual meskipun SPL valid.
6. **Bobot aktif** yang dipakai di halaman **Nilai Akhir & Grafik Profil** dan **Proyeksi PCA** ditampilkan di bagian bawah halaman dan di sidebar. Skenario SPL serta bobot manual tetap tersimpan saat berpindah halaman.

#### 5. Validasi Determinan & Nonsingularitas
1. **Bagian 1 — Determinan matriks koefisien SPL \(A\) (4 × 4)**:
   - Menampilkan matriks \(A\), vektor \(b\), dan skenario aktif (3 mahasiswa acuan + target).
   - Metrik \(\det(A)\), status nonsingular/singular, dan selisih dua metode manual.
   - Perbandingan **ekspansi kofaktor** vs **eliminasi Gauss**, serta rank(A), rank([A|b]), dan status solusi dari OBE.
   - Penjelasan makna nonsingularitas dan **catatan tegas bahwa determinan bukan indeks prestasi**.
2. **Bagian 2 — Determinan sub-matriks kovarians \(2 \times 2\)**:
   - Pilih dua komponen; ditampilkan sub-matriks, nilai determinan, rumus, status nonsingular/singular, dan penjelasan makna + catatan tegas. Memilih komponen yang sama akan menghasilkan determinan 0 (contoh singular).

#### 6. Eksplorasi Ruang Vektor R^4
1. **Kombinasi Linier** (sub-tab): pilih mahasiswa A dan B, geser slider \(\alpha, \beta\) (rentang \(-1\) hingga \(2\)); ditampilkan tabel rincian per komponen, status kombinasi konveks, dan grafik batang profil.
2. **Proyeksi Ortogonal** (sub-tab): pilih profil \(v\) dan vektor referensi \(u\) (profil target `[85, 85, 85, 85]` atau profil mahasiswa lain); ditampilkan koefisien \(c\), \(\|v\|\), jarak Euclidean \(\|v-u\|\), cosine similarity, sudut, langkah perhitungan, tabel vektor (proyeksi, residu, selisih), verifikasi ortogonalitas, dan grafik batang.

---

## 🔢 Skenario Default & Verifikasi Matematis

Menggunakan data bawaan:

\[
X_{\text{acuan}} =
\begin{bmatrix}
90 & 82 & 86 & 88 \\
75 & 73 & 80 & 70 \\
85 & 80 & 88 & 84
\end{bmatrix},
\quad
A = \begin{bmatrix}
90 & 82 & 86 & 88 \\
75 & 73 & 80 & 70 \\
85 & 80 & 88 & 84 \\
1 & 1 & 1 & 1
\end{bmatrix},
\quad
b = \begin{bmatrix} 86{,}90 \\ 74{,}45 \\ 84{,}80 \\ 1 \end{bmatrix}
\]

Hasil yang diharapkan:

- \(\det(A) = 210 \neq 0\) → nonsingular.
- OBE manual (Gauss-Jordan + partial pivoting) menghasilkan \(w \approx [0{,}20;\ 0{,}15;\ 0{,}30;\ 0{,}35]^T\) dengan galat terhadap `np.linalg.solve` \(< 10^{-6}\).
- \(\sum w_i = 1\) dan semua \(w_i \ge 0\) → valid.
- Nilai akhir \(y = Xw\) untuk data bawaan: MHS-01 = 86,90; MHS-06 = 74,45; MHS-09 = 84,80 (sesuai target).
- Jumlah seluruh *explained variance ratio* PCA = 100% (dalam batas galat floating-point).

### Skrip verifikasi cepat

Jalankan dari folder proyek (opsional, untuk memastikan instalasi benar):

```bash
py -c "import numpy as np, pandas as pd, linalg_core as lc; df,_=lc.validasi_data(pd.read_csv('dataset_nilai_mahasiswa.csv')); X=df[lc.KOMPONEN].to_numpy(float); assert np.allclose(lc.rata_rata_mahasiswa(X), X.mean(axis=1)); assert np.allclose(lc.rata_rata_komponen(X), X.mean(axis=0)); idx,tgt=lc.tentukan_skenario_default(df); A,b=lc.susun_sistem_bobot(X,idx,tgt); gj=lc.gauss_jordan(A,b); assert np.max(np.abs(np.array(gj['solusi'])-np.array([0.2,0.15,0.3,0.35])))<1e-6; pca=lc.analisis_pca(X); assert abs(pca['rasio'].sum()-100)<1e-9; print('SEMUA VERIFIKASI LULUS: w =', np.round(gj['solusi'],6), '| total rasio =', pca['rasio'].sum())"
```

(Pada Linux/macOS, ganti `py` dengan `python`.)

---

## ℹ️ Catatan Penting

- **Determinan bukan indeks prestasi.** Baik \(\det(A)\) maupun determinan sub-matriks kovarians \(2 \times 2\) hanya ukuran aljabar/sebaran, bukan IPK, bukan rata-rata nilai, dan bukan penilaian kemampuan mahasiswa.
- **Kategori nilai akhir** (hanya untuk pewarnaan grafik): A ≥ 85; B 75–<85; C 65–<75; D < 65.
- **Bobot aktif**: jika SPL valid, bobot hasil OBE dipakai untuk \(y = Xw\) di halaman **Nilai Akhir & Grafik Profil** dan **Proyeksi PCA**. Jika tidak valid (bobot negatif, A singular, jumlah ≠ 1), sistem memakai bobot manual yang valid; bila bobot manual juga tidak valid, dipakai bobot default `[0.20, 0.15, 0.30, 0.35]`. Saat dataset diubah/dimuat ulang, bobot dikembalikan ke skenario default.
- **PCA** memakai `np.linalg.eigh` pada matriks kovarians sampel (\(m-1\)) dan menstabilkan tanda eigenvector agar plot konsisten. Jika seluruh data identik (variansi total nol), rasio ditampilkan 0% dan aplikasi memberi peringatan.
- **Keamanan data**: proses berjalan lokal; tidak ada data yang dikirim ke server pihak ketiga. Tetap gunakan ID anonim saat mengunggah CSV.

---

## 🛠️ Pemecahan Masalah

| Masalah | Solusi |
|---------|--------|
| `streamlit: command not found` / `'streamlit' tidak dikenali` | Jalankan `py -m streamlit run app.py` (Windows) atau `python -m streamlit run app.py` setelah virtual environment aktif. |
| `ModuleNotFoundError: streamlit` | Pastikan virtual environment aktif dan `pip install -r requirements.txt` sudah dijalankan. |
| `python` membuka Microsoft Store | Gunakan `py` atau instal Python dari python.org lalu centang *Add Python to PATH*. |
| Port 8501 sudah dipakai | Jalankan `streamlit run app.py --server.port 8502`. |
| Impor CSV gagal | Pastikan kolom `ID_Mahasiswa, Tugas, Kuis, UTS, UAS` ada, minimal 10 baris, nilai 0–100, dan tidak ada sel kosong. |
| Grafik tidak muncul | Pastikan `matplotlib` terpasang (`pip install -r requirements.txt`); backend `Agg` sudah diatur otomatis di `visualization.py`. |
