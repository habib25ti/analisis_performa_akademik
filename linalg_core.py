"""
linalg_core.py
==============
Inti perhitungan aljabar linier untuk "Aplikasi Analisis Performa Akademik Mahasiswa".

Modul ini mengimplementasikan operasi kunci secara manual dan transparan:
- operasi matriks dasar (transpose, matriks-vektor, matriks-matriks),
- rata-rata berbasis vektor satuan,
- determinan (ekspansi kofaktor dan eliminasi Gauss manual),
- eliminasi Gauss-Jordan dengan partial pivoting beserta log langkah demi langkah,
- utilitas SPL pembobotan dan validasi bobot,
- operasi ruang vektor R^4 (kombinasi linier, proyeksi ortogonal, norma, cosine similarity),
- PCA dari matriks kovarians (mean-centering, S, eigen dengan np.linalg.eigh, skor, rasio variansi),
- utilitas validasi data dan anonimisasi ID.

Catatan: `np.linalg.solve` TIDAK dipakai di dalam rutin OBE. Fungsi tersebut hanya
dipakai pada `bandingkan_solusi` untuk memverifikasi akurasi solusi OBE.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

# ============================================================================
# Konstanta
# ============================================================================
KOMPONEN: list[str] = ["Tugas", "Kuis", "UTS", "UAS"]
N_KOMPONEN: int = len(KOMPONEN)
KOLOM_WAJIB: list[str] = ["ID_Mahasiswa", *KOMPONEN]

DEFAULT_WEIGHTS: np.ndarray = np.array([0.20, 0.15, 0.30, 0.35], dtype=float)
DEFAULT_REFERENSI: list[str] = ["MHS-01", "MHS-06", "MHS-09"]
DEFAULT_TARGET: list[float] = [86.90, 74.45, 84.80]

TOL_DET: float = 1e-9
TOL_BOBOT: float = 1e-6
TOL_NOL: float = 1e-12

POLA_ID_ANONIM = re.compile(r"^MHS-\d{2,}$")

URUTAN_KATEGORI: list[str] = ["A (≥ 85)", "B (75–<85)", "C (65–<75)", "D (< 65)"]

DATA_BAWAAN: list[tuple] = [
    ("MHS-01", 90, 82, 86, 88),
    ("MHS-02", 78, 85, 74, 80),
    ("MHS-03", 68, 72, 70, 65),
    ("MHS-04", 92, 88, 94, 90),
    ("MHS-05", 55, 60, 58, 52),
    ("MHS-06", 75, 73, 80, 70),
    ("MHS-07", 84, 90, 82, 86),
    ("MHS-08", 62, 58, 65, 60),
    ("MHS-09", 85, 80, 88, 84),
    ("MHS-10", 70, 76, 72, 78),
    ("MHS-11", 95, 92, 90, 96),
    ("MHS-12", 80, 68, 76, 82),
]


# ============================================================================
# Format & operasi matriks dasar (murni, tanpa NumPy)
# ============================================================================
def format_angka(x: float, desimal: int = 4) -> str:
    """Format angka desimal; nilai yang sangat dekat nol ditampilkan sebagai 0."""
    x = float(x)
    if abs(x) < 0.5 * 10 ** (-desimal):
        x = 0.0
    return f"{x:.{desimal}f}"


def transpose(M) -> list[list[float]]:
    """Transpose matriks yang direpresentasikan sebagai list of lists."""
    baris, kolom = len(M), len(M[0])
    return [[float(M[i][j]) for i in range(baris)] for j in range(kolom)]


def matvec(M, v) -> list[float]:
    """Perkalian matriks-vektor M @ v (implementasi manual)."""
    return [sum(float(M[i][j]) * float(v[j]) for j in range(len(v))) for i in range(len(M))]


def matmul(A, B) -> list[list[float]]:
    """Perkalian matriks A @ B (implementasi manual)."""
    n, k, m = len(A), len(B), len(B[0])
    if len(A[0]) != k:
        raise ValueError("Dimensi matriks tidak cocok untuk perkalian.")
    return [[sum(float(A[i][t]) * float(B[t][j]) for t in range(k)) for j in range(m)] for i in range(n)]


def vektor_satuan(n: int, skala: float = 1.0) -> list[float]:
    """Vektor 1_n = [1, 1, ..., 1]^T berukuran n (dikalikan skala bila perlu)."""
    return [float(skala)] * n


def dot(u, v) -> float:
    """Hasil kali titik (inner product) dua vektor."""
    if len(u) != len(v):
        raise ValueError("Panjang vektor u dan v harus sama.")
    return float(sum(float(a) * float(b) for a, b in zip(u, v)))


def norma(v) -> float:
    """Norma Euclidean (L2) sebuah vektor."""
    return math.sqrt(dot(v, v))


# ============================================================================
# 1. Rata-rata berbasis vektor satuan
# ============================================================================
def rata_rata_mahasiswa(X) -> np.ndarray:
    """Rata-rata per mahasiswa: (1/n) X 1_n, dengan n = banyak komponen (4)."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X harus matriks 2D.")
    n = X.shape[1]
    vektor_1n = np.ones((n, 1), dtype=float)
    return ((X @ vektor_1n) / n).ravel()


def rata_rata_komponen(X) -> np.ndarray:
    """Rata-rata per komponen: (1/m) X^T 1_m, dengan m = banyak mahasiswa."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X harus matriks 2D.")
    m = X.shape[0]
    vektor_1m = np.ones((m, 1), dtype=float)
    return ((X.T @ vektor_1m) / m).ravel()


# ============================================================================
# 2. Determinan (dua metode manual)
# ============================================================================
def _pastikan_persegi(M) -> int:
    n = len(M)
    if n == 0 or any(len(row) != n for row in M):
        raise ValueError("Matriks harus persegi dan tidak kosong.")
    return n


def determinan_cofactor(M) -> float:
    """Determinan via ekspansi kofaktor sepanjang baris pertama (rekursif)."""
    A = [[float(x) for x in row] for row in M]
    n = _pastikan_persegi(A)
    if n == 1:
        return A[0][0]
    if n == 2:
        return A[0][0] * A[1][1] - A[0][1] * A[1][0]
    total = 0.0
    for j in range(n):
        minor = [[A[i][k] for k in range(n) if k != j] for i in range(1, n)]
        total += ((-1) ** j) * A[0][j] * determinan_cofactor(minor)
    return float(total)


def determinan_eliminasi(M) -> float:
    """Determinan via eliminasi Gauss manual dengan partial pivoting."""
    A = [[float(x) for x in row] for row in M]
    n = _pastikan_persegi(A)
    tanda = 1.0
    det = 1.0
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(A[i][k]))
        if abs(A[pivot][k]) < 1e-15:
            return 0.0
        if pivot != k:
            A[k], A[pivot] = A[pivot], A[k]
            tanda = -tanda
        det *= A[k][k]
        for i in range(k + 1, n):
            faktor = A[i][k] / A[k][k]
            if faktor != 0.0:
                for j in range(k, n):
                    A[i][j] -= faktor * A[k][j]
                A[i][k] = 0.0
    return float(tanda * det)


def informasi_determinan(M, tol: float = TOL_DET) -> dict:
    """Hitung determinan (dua metode) beserta status nonsingular/singular."""
    n = _pastikan_persegi(M)
    nilai_cofactor = determinan_cofactor(M)
    nilai_eliminasi = determinan_eliminasi(M)
    nilai = nilai_eliminasi
    nonsingular = abs(nilai) > tol
    return {
        "ukuran": n,
        "nilai": float(nilai),
        "nilai_cofactor": float(nilai_cofactor),
        "nilai_eliminasi": float(nilai_eliminasi),
        "nonsingular": bool(nonsingular),
        "status": "Nonsingular (det ≠ 0)" if nonsingular else "Singular (det ≈ 0)",
        "toleransi": float(tol),
    }


# ============================================================================
# 3. OBE: Eliminasi Gauss-Jordan manual + partial pivoting + log langkah
# ============================================================================
def _notasi_resiprokal(pv: float) -> str:
    if abs(pv) >= 1 and abs(pv - round(pv)) < 1e-12:
        return f"1/{int(round(pv))}"
    return f"1/{pv:.4f}"


def matriks_ke_markdown(matriks, nama_kolom: list[str]) -> str:
    """Ubah matriks augmented menjadi tabel Markdown untuk ditampilkan di UI."""
    baris = [
        "| Baris | " + " | ".join(nama_kolom) + " |",
        "|---|" + "|".join(["---:"] * len(nama_kolom)) + "|",
    ]
    for i, row in enumerate(matriks):
        baris.append(f"| R{i + 1} | " + " | ".join(format_angka(x) for x in row) + " |")
    return "\n".join(baris)


def gauss_jordan(A, b, tol: float = TOL_NOL) -> dict:
    """
    Selesaikan A x = b dengan eliminasi Gauss-Jordan manual + partial pivoting.

    Tidak memanggil np.linalg.solve / scipy. Setiap operasi baris dicatat:
    - tukar baris   : R_i <-> R_j
    - skala baris   : R_i <- (1/pivot) R_i
    - eliminasi     : R_i <- R_i + c R_pivot

    Mengembalikan dict berisi `langkah` (list operasi + matriks augmented setelah
    operasi), `augmented_awal`, `rref`, `solusi` (list atau None), `status`
    ("unik" | "tidak_ada" | "tak_hingga"), `rank_A`, dan `rank_aug`.
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).ravel()
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Matriks A harus persegi.")
    n = A.shape[0]
    if b.size != n:
        raise ValueError("Panjang vektor b harus sama dengan banyak baris A.")

    aug = [[float(A[i, j]) for j in range(n)] + [float(b[i])] for i in range(n)]
    augmented_awal = [row[:] for row in aug]
    langkah: list[dict] = []

    def catat(jenis: str, operasi: str, keterangan: str) -> None:
        langkah.append(
            {
                "no": len(langkah) + 1,
                "jenis": jenis,
                "operasi": operasi,
                "keterangan": keterangan,
                "matriks": [row[:] for row in aug],
            }
        )

    pivot_cols: list[int] = []
    baris_pivot = 0
    for col in range(n):
        if baris_pivot >= n:
            break
        # Partial pivoting: pilih elemen dengan |a| terbesar di kolom ini
        kandidat = max(range(baris_pivot, n), key=lambda i: abs(aug[i][col]))
        if abs(aug[kandidat][col]) <= tol:
            continue  # kolom tanpa pivot -> rank < n (singular)
        if kandidat != baris_pivot:
            aug[baris_pivot], aug[kandidat] = aug[kandidat], aug[baris_pivot]
            catat(
                "tukar",
                f"R{baris_pivot + 1} ↔ R{kandidat + 1}",
                f"Tukar baris {baris_pivot + 1} dan {kandidat + 1}. Partial pivoting memilih "
                f"|a| terbesar di kolom {col + 1} mulai baris {baris_pivot + 1}, yaitu "
                f"{format_angka(abs(aug[baris_pivot][col]))}.",
            )
        pv = aug[baris_pivot][col]
        if abs(pv - 1.0) > tol:
            aug[baris_pivot] = [x / pv for x in aug[baris_pivot]]
            catat(
                "skala",
                f"R{baris_pivot + 1} ← ({_notasi_resiprokal(pv)}) R{baris_pivot + 1}",
                f"Skala baris {baris_pivot + 1}: bagi semua elemen dengan pivot "
                f"{format_angka(pv)} sehingga pivot menjadi 1.",
            )
        aug[baris_pivot][col] = 1.0

        # Eliminasi di SEMUA baris lain (Gauss-Jordan) -> langsung menuju RREF
        for i in range(n):
            if i == baris_pivot:
                continue
            faktor = aug[i][col]
            if abs(faktor) <= tol:
                aug[i][col] = 0.0
                continue
            c = -faktor
            aug[i] = [aug[i][j] + c * aug[baris_pivot][j] for j in range(n + 1)]
            aug[i][col] = 0.0
            catat(
                "eliminasi",
                f"R{i + 1} ← R{i + 1} + ({format_angka(c)}) R{baris_pivot + 1}",
                f"Eliminasi kolom {col + 1} pada baris {i + 1}: tambahkan ({format_angka(c)}) "
                f"kali baris pivot {baris_pivot + 1}.",
            )
        pivot_cols.append(col)
        baris_pivot += 1

    rank_A = len(pivot_cols)
    konsisten = True
    for i in range(rank_A, n):
        if all(abs(aug[i][j]) <= 1e-9 for j in range(n)) and abs(aug[i][n]) > 1e-9:
            konsisten = False
            break
    rank_aug = rank_A if konsisten else rank_A + 1

    if rank_A == n:
        solusi = [0.0 if abs(aug[i][n]) < 1e-12 else float(aug[i][n]) for i in range(n)]
        status = "unik"
    elif not konsisten:
        solusi = None
        status = "tidak_ada"
    else:
        solusi = None
        status = "tak_hingga"

    return {
        "n": n,
        "augmented_awal": augmented_awal,
        "rref": [row[:] for row in aug],
        "langkah": langkah,
        "pivot_kolom": pivot_cols,
        "rank_A": rank_A,
        "rank_aug": rank_aug,
        "konsisten": konsisten,
        "unik": status == "unik",
        "status": status,
        "solusi": solusi,
    }


# ============================================================================
# 4. SPL pembobotan & validasi bobot
# ============================================================================
def susun_sistem_bobot(X, indeks_acuan, target) -> tuple[np.ndarray, np.ndarray]:
    """Susun A w = b: 3 baris nilai mahasiswa acuan + 1 baris kendala jumlah bobot = 1."""
    X = np.asarray(X, dtype=float)
    if len(indeks_acuan) != 3:
        raise ValueError("Diperlukan tepat 3 mahasiswa acuan.")
    if len(target) != 3:
        raise ValueError("Diperlukan tepat 3 target nilai akhir.")
    A = np.vstack([X[list(indeks_acuan)], np.ones((1, X.shape[1]), dtype=float)])
    b = np.array([*target, 1.0], dtype=float)
    return A, b


def bersihkan_bobot(w, eps: float = 1e-10) -> np.ndarray:
    """Nol-kan komponen bobot yang hanyalah noise floating-point."""
    w = np.array(w, dtype=float, copy=True)
    w[np.abs(w) < eps] = 0.0
    return w


def validasi_bobot(w, tol: float = TOL_BOBOT, tol_nonneg: float = 1e-9) -> dict:
    """Uji kelayakan bobot: semua w_i >= 0 dan sum(w_i) = 1 (toleransi `tol`)."""
    w = bersihkan_bobot(np.asarray(w, dtype=float).ravel())
    jumlah = float(w.sum())
    selisih = abs(jumlah - 1.0)
    nonneg = bool(np.all(w >= -tol_nonneg))
    jumlah_satu = bool(selisih <= tol)
    return {
        "nonnegatif": nonneg,
        "nilai_minimum": float(w.min()) if w.size else float("nan"),
        "jumlah": jumlah,
        "selisih_jumlah": float(selisih),
        "jumlah_satu": jumlah_satu,
        "valid": bool(nonneg and jumlah_satu),
        "toleransi_jumlah": float(tol),
    }


def bandingkan_solusi(A, b, w_obe) -> dict:
    """Bandingkan solusi OBE manual dengan np.linalg.solve(A, b)."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    try:
        w_numpy = np.linalg.solve(A, b)
    except np.linalg.LinAlgError as exc:
        return {"tersedia": False, "solusi": None, "galat_maks": None, "pesan": str(exc)}
    if w_obe is None:
        return {"tersedia": True, "solusi": w_numpy, "galat_maks": None, "pesan": "Solusi OBE tidak tersedia."}
    galat = float(np.max(np.abs(np.asarray(w_obe, dtype=float) - w_numpy)))
    return {"tersedia": True, "solusi": w_numpy, "galat_maks": galat, "pesan": ""}


def tentukan_skenario_default(df: pd.DataFrame) -> tuple[list[int], list[float]]:
    """
    Skenario default: MHS-01, MHS-06, MHS-09 dengan target [86.90, 74.45, 84.80]
    (menghasilkan w = [0.20, 0.15, 0.30, 0.35]). Jika ID tersebut tidak ada pada
    dataset pengguna, pilih 3 mahasiswa pertama dan target = skor berbobot default.
    """
    ids = df["ID_Mahasiswa"].astype(str).tolist()
    X = df[KOMPONEN].to_numpy(dtype=float)
    if all(ref in ids for ref in DEFAULT_REFERENSI):
        return [ids.index(ref) for ref in DEFAULT_REFERENSI], list(DEFAULT_TARGET)
    indeks = list(range(min(3, len(ids))))
    target = [round(float(X[i] @ DEFAULT_WEIGHTS), 2) for i in indeks]
    return indeks, target


def kategori_nilai(y) -> np.ndarray:
    """Kategori nilai akhir: A >= 85, B 75–<85, C 65–<75, D < 65."""
    hasil = []
    for nilai in np.asarray(y, dtype=float).ravel():
        if nilai >= 85.0:
            hasil.append(URUTAN_KATEGORI[0])
        elif nilai >= 75.0:
            hasil.append(URUTAN_KATEGORI[1])
        elif nilai >= 65.0:
            hasil.append(URUTAN_KATEGORI[2])
        else:
            hasil.append(URUTAN_KATEGORI[3])
    return np.array(hasil, dtype=object)


# ============================================================================
# 5. Ruang vektor R^4
# ============================================================================
def kombinasi_linier(va, vb, alpha: float, beta: float) -> np.ndarray:
    """Kombinasi linier dua vektor: alpha * va + beta * vb."""
    va = np.asarray(va, dtype=float)
    vb = np.asarray(vb, dtype=float)
    if va.shape != vb.shape:
        raise ValueError("Dimensi va dan vb harus sama.")
    return float(alpha) * va + float(beta) * vb


def proyeksi_ortogonal(v, u) -> dict:
    """Proyeksi ortogonal v ke u beserta norma, jarak Euclidean, cosine, dan sudut."""
    v = np.asarray(v, dtype=float)
    u = np.asarray(u, dtype=float)
    if v.shape != u.shape:
        raise ValueError("Dimensi v dan u harus sama.")
    uu = dot(u, u)
    if uu == 0.0:
        raise ValueError("Vektor referensi u tidak boleh vektor nol.")
    vu = dot(v, u)
    koefisien = vu / uu
    proyeksi = koefisien * u
    residu = v - proyeksi
    nv, nu = norma(v), norma(u)
    cosine = vu / (nv * nu) if nv > 0 and nu > 0 else 0.0
    cosine = float(np.clip(cosine, -1.0, 1.0))
    sudut = math.degrees(math.acos(cosine))
    return {
        "dot_vu": float(vu),
        "dot_uu": float(uu),
        "koefisien": float(koefisien),
        "proyeksi": proyeksi,
        "residu": residu,
        "norma_v": float(nv),
        "norma_u": float(nu),
        "norma_proyeksi": float(norma(proyeksi)),
        "jarak": float(norma(v - u)),
        "cosine": cosine,
        "sudut_derajat": float(sudut),
        "dot_residu_u": float(dot(residu, u)),
        "ortogonal": bool(abs(dot(residu, u)) < 1e-8),
    }


# ============================================================================
# 6. PCA: mean-centering, kovarians, eigen, skor, explained variance
# ============================================================================
def mean_centering(X) -> tuple[np.ndarray, np.ndarray]:
    """Xc = X - 1_m * mean_komponen^T (setiap kolom dikurangi rata-ratanya)."""
    X = np.asarray(X, dtype=float)
    rata = rata_rata_komponen(X)
    Xc = X - np.outer(np.ones(X.shape[0], dtype=float), rata)
    return Xc, rata


def matriks_kovarians(X) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Matriks kovarians sampel S = (1/(m-1)) Xc^T Xc."""
    X = np.asarray(X, dtype=float)
    m = X.shape[0]
    if m < 2:
        raise ValueError("PCA membutuhkan minimal 2 mahasiswa.")
    Xc, rata = mean_centering(X)
    S = (Xc.T @ Xc) / (m - 1)
    return S, Xc, rata


def analisis_pca(X) -> dict:
    """
    PCA lengkap: Xc, S, eigenvalue/eigenvector (np.linalg.eigh, urut menurun),
    rasio variansi terjelaskan, kumulatif, dan skor PC = Xc @ V.
    """
    X = np.asarray(X, dtype=float)
    m, n = X.shape
    S, Xc, rata = matriks_kovarians(X)
    eigval, eigvec = np.linalg.eigh(S)
    urutan = np.argsort(eigval)[::-1]
    eigval = eigval[urutan]
    eigvec = eigvec[:, urutan]

    # Stabilkan tanda eigenvector: elemen dengan |loading| terbesar dibuat positif
    for k in range(n):
        idx = int(np.argmax(np.abs(eigvec[:, k])))
        if eigvec[idx, k] < 0:
            eigvec[:, k] = -eigvec[:, k]

    total = float(eigval.sum())
    if total > 1e-12:
        rasio = np.where(eigval > 0, eigval / total * 100.0, 0.0)
    else:
        rasio = np.zeros(n, dtype=float)
    kumulatif = np.cumsum(rasio)
    skor = Xc @ eigvec
    galat = max(float(norma(S @ eigvec[:, k] - eigval[k] * eigvec[:, k])) for k in range(n))
    return {
        "Xc": Xc,
        "rata_rata": rata,
        "kovarians": S,
        "eigenvalue": eigval,
        "eigenvector": eigvec,
        "rasio": rasio,
        "kumulatif": kumulatif,
        "skor": skor,
        "total_variansi": total,
        "galat_eigen": galat,
    }


def submatriks_kovarians(S, komponen_1: str, komponen_2: str) -> np.ndarray:
    """Ambil sub-matriks kovarians 2x2 untuk pasangan komponen tertentu."""
    i, j = KOMPONEN.index(komponen_1), KOMPONEN.index(komponen_2)
    S = np.asarray(S, dtype=float)
    return S[np.ix_([i, j], [i, j])]


# ============================================================================
# 7. Utilitas data: dataset bawaan, validasi, anonimisasi
# ============================================================================
_KOLOM_PRIVAT = {
    "nama", "nim", "name", "nama lengkap", "nama mahasiswa", "nama siswa",
    "student name", "nama_lengkap", "nama_mahasiswa",
}


def kolom_privat(kolom) -> list:
    """Deteksi kolom bernama nama/NIM (tidak peka huruf besar-kecil)."""
    hasil = []
    for c in kolom:
        norm = " ".join(str(c).strip().lower().replace("_", " ").replace("-", " ").split())
        if norm in _KOLOM_PRIVAT or norm.startswith("nama ") or norm.startswith("nim "):
            hasil.append(c)
    return hasil


def buat_dataframe_bawaan() -> pd.DataFrame:
    """DataFrame dataset bawaan (12 mahasiswa anonim)."""
    return pd.DataFrame(DATA_BAWAAN, columns=KOLOM_WAJIB)


def validasi_data(df: pd.DataFrame, min_baris: int = 10) -> tuple[pd.DataFrame | None, dict]:
    """
    Validasi dan pembersihan data mentah.

    Aturan:
    - kolom wajib: ID_Mahasiswa, Tugas, Kuis, UTS, UAS (pencocokan tidak peka huruf);
    - kolom nama/NIM dihapus dan dilaporkan sebagai peringatan privasi;
    - minimal `min_baris` mahasiswa, semua nilai numerik 0–100, tanpa sel kosong;
    - ID wajib anonim MHS-xx dan unik; jika tidak, seluruh ID dinormalisasi MHS-01, MHS-02, ...

    Mengembalikan (DataFrame bersih atau None, laporan).
    """
    laporan: dict = {
        "errors": [], "warnings": [], "privacy_columns": [], "id_diubah": False,
        "jumlah_id_diubah": 0, "jumlah_baris": 0, "anonymized_ids": [],
    }
    if not isinstance(df, pd.DataFrame):
        laporan["errors"].append("Data tidak berbentuk tabel (DataFrame).")
        return None, laporan

    data = df.copy().reset_index(drop=True)
    data.columns = [str(c).strip() for c in data.columns]

    # Buang kolom "Unnamed" yang seluruhnya kosong (mis. sisa indeks CSV)
    unnamed = [c for c in data.columns if c.lower().startswith("unnamed:") and data[c].isna().all()]
    if unnamed:
        data = data.drop(columns=unnamed)

    # Deteksi & hapus kolom privat
    privat = kolom_privat(data.columns)
    if privat:
        laporan["privacy_columns"] = [str(c) for c in privat]
        laporan["warnings"].append(
            "Privasi: kolom " + ", ".join(f"'{c}'" for c in privat) +
            " terdeteksi dan telah dihapus. Aplikasi hanya memakai ID anonim (MHS-xx); "
            "nama dan NIM asli tidak pernah ditampilkan."
        )
        data = data.drop(columns=privat)

    # Samakan nama kolom wajib (tidak peka huruf besar-kecil)
    peta = {}
    for target in KOLOM_WAJIB:
        for c in data.columns:
            if str(c).strip().lower() == target.lower() and c not in peta:
                peta[c] = target
                break
    data = data.rename(columns=peta)

    if data.columns.duplicated().any():
        laporan["errors"].append("Nama kolom ganda terdeteksi setelah penyeragaman nama kolom.")
        return None, laporan

    kurang = [c for c in KOLOM_WAJIB if c not in data.columns]
    if kurang:
        laporan["errors"].append(
            "Kolom wajib tidak ditemukan: " + ", ".join(kurang) +
            ". Kolom yang diperlukan: ID_Mahasiswa, Tugas, Kuis, UTS, UAS."
        )
        return None, laporan

    data = data[KOLOM_WAJIB].copy()

    # Buang baris yang benar-benar kosong (mis. baris baru yang belum diisi)
    def _kosong(v) -> bool:
        return bool(pd.isna(v) or str(v).strip() == "")

    baris_terisi = data.apply(lambda r: any(not _kosong(v) for v in r), axis=1)
    data = data[baris_terisi].reset_index(drop=True)

    # Validasi tiap komponen nilai
    for col in KOMPONEN:
        asli = data[col]
        teks_kosong = asli.map(_kosong)
        num = pd.to_numeric(asli.where(~teks_kosong), errors="coerce")
        bukan_angka = (~teks_kosong) & num.isna()
        if teks_kosong.any():
            baris = ", ".join(str(i + 1) for i in list(data.index[teks_kosong])[:5])
            laporan["errors"].append(
                f"Nilai kosong pada kolom {col} (baris {baris}"
                + (" ..." if int(teks_kosong.sum()) > 5 else "") + ")."
            )
        if bukan_angka.any():
            contoh = ", ".join(repr(x) for x in data.loc[bukan_angka, col].astype(str).unique()[:3])
            laporan["errors"].append(f"Nilai tidak numerik pada kolom {col}: {contoh}.")
        data[col] = num
        invalid = num.notna() & ((num < 0) | (num > 100))
        if invalid.any():
            daftar = []
            for i in list(data.index[invalid])[:5]:
                id_sel = data.loc[i, "ID_Mahasiswa"]
                label_id = str(id_sel) if not _kosong(id_sel) else "tanpa ID"
                daftar.append(f"baris {i + 1} ({label_id}): {num.loc[i]}")
            laporan["errors"].append(
                f"Nilai di luar rentang 0–100 pada kolom {col} — " + "; ".join(daftar) +
                (" ..." if int(invalid.sum()) > 5 else "") + "."
            )

    laporan["jumlah_baris"] = int(len(data))
    if len(data) < min_baris:
        laporan["errors"].append(
            f"Jumlah mahasiswa {len(data)}; minimal {min_baris} mahasiswa diperlukan."
        )

    if laporan["errors"]:
        return None, laporan

    for col in KOMPONEN:
        data[col] = pd.to_numeric(data[col], errors="raise").astype(float).round(2)

    # ID anonim wajib MHS-xx, unik, dan tidak kosong
    id_teks = ["" if _kosong(v) else str(v).strip() for v in data["ID_Mahasiswa"].tolist()]
    valid_semua = all(bool(POLA_ID_ANONIM.fullmatch(v)) for v in id_teks)
    ada_duplikat = len(id_teks) != len(set(id_teks))
    if not valid_semua or ada_duplikat:
        id_baru = [f"MHS-{i:02d}" for i in range(1, len(data) + 1)]
        jumlah_diubah = sum(1 for a, b in zip(id_teks, id_baru) if a != b)
        data["ID_Mahasiswa"] = id_baru
        laporan["id_diubah"] = True
        laporan["jumlah_id_diubah"] = int(jumlah_diubah)
        laporan["warnings"].append(
            f"ID mahasiswa dinormalisasi: {jumlah_diubah} ID kosong/tidak anonim/duplikat diganti "
            f"menjadi format anonim MHS-01, MHS-02, ... (total {len(data)} mahasiswa)."
        )
    else:
        data["ID_Mahasiswa"] = id_teks

    data = data[KOLOM_WAJIB].reset_index(drop=True)
    laporan["anonymized_ids"] = data["ID_Mahasiswa"].tolist()
    return data, laporan
