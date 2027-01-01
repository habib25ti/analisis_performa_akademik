"""
app.py
======
Antarmuka utama Streamlit untuk "Aplikasi Analisis Performa Akademik Mahasiswa".

Navigasi terdiri atas 4 tab:
1. Data & Matriks X            - input/upload data, validasi privasi, X, X^T, rata-rata vektor satuan.
2. SPL, OBE & Determinan       - sistem A w = b, OBE Gauss-Jordan manual, det(A), uji bobot, fallback.
3. Nilai Akhir & Ruang Vektor  - transformasi y = Xw, kombinasi linier & proyeksi ortogonal di R^4.
4. Eigen, PCA & Transformasi   - kovarians S, det sub-matriks 2x2, eigen, scree plot, proyeksi PCA.

Jalankan dengan:  streamlit run app.py
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from linalg_core import (
    DEFAULT_WEIGHTS,
    KOMPONEN,
    URUTAN_KATEGORI,
    analisis_pca,
    bandingkan_solusi,
    bersihkan_bobot,
    buat_dataframe_bawaan,
    gauss_jordan,
    informasi_determinan,
    kategori_nilai,
    kombinasi_linier,
    matriks_ke_markdown,
    matriks_kovarians,
    proyeksi_ortogonal,
    rata_rata_komponen,
    rata_rata_mahasiswa,
    submatriks_kovarians,
    susun_sistem_bobot,
    tentukan_skenario_default,
    transpose,
    validasi_bobot,
    validasi_data,
)
from visualization import (
    plot_distribusi_nilai,
    plot_pca_scatter,
    plot_peringkat,
    plot_profil_batang,
    plot_profil_radar,
    plot_proyeksi_1d,
    plot_scree,
)
import matplotlib.pyplot as plt  # diimpor setelah visualization (backend Agg aktif)

DATASET_PATH = Path(__file__).resolve().parent / "dataset_nilai_mahasiswa.csv"
JUDUL_APLIKASI = "Aplikasi Analisis Performa Akademik Mahasiswa"




# ============================================================================
# Utilitas state, dataset, dan tampilan
# ============================================================================
def muat_dataset_bawaan() -> pd.DataFrame:
    """Muat dataset bawaan dari CSV; buat otomatis dari konstanta jika belum ada/rusak."""
    if DATASET_PATH.exists():
        try:
            mentah = pd.read_csv(DATASET_PATH)
            bersih, _ = validasi_data(mentah)
            if bersih is not None:
                return bersih
        except Exception:
            pass
    df = buat_dataframe_bawaan()
    df.to_csv(DATASET_PATH, index=False)
    bersih, _ = validasi_data(df)
    return bersih if bersih is not None else df


def init_state() -> None:
    """Inisialisasi session state sekali per sesi."""
    if "df" in st.session_state:
        return
    st.session_state.df = muat_dataset_bawaan()
    st.session_state.data_version = 0
    st.session_state.data_source_label = "Dataset bawaan (dataset_nilai_mahasiswa.csv)"
    st.session_state.privacy_warning = None
    st.session_state.last_upload_id = None
    st.session_state.upload_error = None
    st.session_state.editor_error = None
    st.session_state.upload_success = None


def terapkan_dataset(bersih: pd.DataFrame, laporan: dict, sumber: str) -> None:
    """Jadikan DataFrame bersih sebagai data aktif dan naikkan versi (reset widget)."""
    st.session_state.df = bersih.reset_index(drop=True)
    st.session_state.data_version = int(st.session_state.get("data_version", 0)) + 1
    st.session_state.data_source_label = sumber
    st.session_state.last_upload_id = None
    peringatan = list(laporan.get("warnings", [])) if laporan else []
    st.session_state.privacy_warning = " ".join(peringatan) if peringatan else None


def tampilkan_grafik(fig) -> None:
    """Tampilkan figure Matplotlib di Streamlit lalu tutup untuk membebaskan memori."""
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def matriks_nilai(df: pd.DataFrame) -> np.ndarray:
    return df[KOMPONEN].to_numpy(dtype=float)


def _suntik_css() -> None:
    st.markdown(
        """
        <style>
            .block-container { padding-top: 2.0rem; padding-bottom: 3.5rem; max-width: 1320px; }
            div[data-testid="stMetric"] {
                background: rgba(76, 114, 176, 0.07);
                border: 1px solid rgba(76, 114, 176, 0.20);
                border-radius: 10px;
                padding: 10px 14px;
            }
            div[data-testid="stMetric"] label p { font-size: 0.80rem; }
            div[data-testid="stMetricValue"] { font-size: 1.35rem; }
            h1 { letter-spacing: -0.02em; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================================
# TAB 1 — Data & Matriks X
# ============================================================================
def render_tab_data() -> None:
    df: pd.DataFrame = st.session_state.df
    ver: int = int(st.session_state.data_version)
    ids = df["ID_Mahasiswa"].astype(str).tolist()
    X = matriks_nilai(df)
    m = len(ids)

    st.subheader("1 · Data & Matriks Nilai X")
    st.markdown(
        "Kelola data nilai mahasiswa (dataset bawaan, impor CSV, atau input manual), "
        "lalu bentuk **matriks nilai $X \\in \\mathbb{R}^{m \\times 4}$**. Semua ID wajib anonim (`MHS-01`, `MHS-02`, ...)."
    )

    # Pesan status dari aksi sebelumnya
    if st.session_state.get("privacy_warning"):
        st.warning(st.session_state.privacy_warning)
    if st.session_state.get("upload_error"):
        st.error(st.session_state.upload_error)
    if st.session_state.get("editor_error"):
        st.error(st.session_state.editor_error)
    if st.session_state.get("upload_success"):
        st.success(st.session_state.upload_success)

    # ---------------- Kelola data ----------------
    with st.expander("Kelola Data — Impor CSV, Input Manual, dan Dataset Bawaan", expanded=False):
        st.markdown("**A. Impor file CSV**")
        st.caption(
            "Kolom wajib: `ID_Mahasiswa`, `Tugas`, `Kuis`, `UTS`, `UAS`. Minimal 10 mahasiswa, semua nilai 0–100. "
            "Kolom `nama`/`nim` (jika ada) otomatis dihapus dan tidak pernah ditampilkan; ID non-anonim diganti `MHS-01`, `MHS-02`, ..."
        )
        col_up, col_tpl = st.columns([2.4, 1.0])
        with col_up:
            uploaded = st.file_uploader(
                "Unggah CSV", type=["csv"], key=f"uploader_{ver}", label_visibility="collapsed"
            )
        with col_tpl:
            st.download_button(
                "Unduh template CSV",
                data=buat_dataframe_bawaan().head(3).to_csv(index=False).encode("utf-8"),
                file_name="template_data_mahasiswa.csv",
                mime="text/csv",
                key="unduh_template",
                width="stretch",
            )
        if uploaded is not None:
            file_id = getattr(uploaded, "file_id", uploaded.name)
            if st.session_state.get("last_upload_id") != file_id:
                try:
                    mentah = pd.read_csv(io.BytesIO(uploaded.getvalue()))
                    bersih, laporan = validasi_data(mentah)
                except Exception as exc:  # file rusak / bukan CSV
                    bersih, laporan = None, {"errors": [f"File tidak dapat dibaca sebagai CSV: {exc}"], "warnings": []}
                st.session_state.last_upload_id = file_id
                if bersih is None:
                    st.session_state.upload_success = None
                    st.session_state.upload_error = "Impor CSV gagal: " + " ".join(laporan["errors"])
                else:
                    terapkan_dataset(bersih, laporan, f"CSV: {uploaded.name}")
                    st.session_state.upload_error = None
                    st.session_state.editor_error = None
                    st.session_state.upload_success = (
                        f"File '{uploaded.name}' berhasil diimpor: {len(bersih)} mahasiswa dengan ID anonim."
                    )
                st.rerun()

        st.divider()
        st.markdown("**B. Input / edit manual**")
        st.caption(
            "Klik sel untuk mengubah nilai. Gunakan tombol `+` di baris terbawah untuk menambah mahasiswa. "
            "ID boleh dikosongkan atau diisi bebas — sistem otomatis memberi ID anonim `MHS-xx`. Baris yang benar-benar kosong diabaikan. "
            "Tekan **Terapkan perubahan tabel** untuk memvalidasi dan memakai data baru."
        )
        edited = st.data_editor(
            df,
            num_rows="dynamic",
            hide_index=True,
            key=f"editor_{ver}",
            width="stretch",
            column_config={
                "ID_Mahasiswa": st.column_config.TextColumn(
                    "ID_Mahasiswa", help="Format anonim: MHS-01, MHS-02, ...", max_chars=12
                ),
                "Tugas": st.column_config.NumberColumn("Tugas", min_value=0, max_value=100, step=1.0, format="%.2f"),
                "Kuis": st.column_config.NumberColumn("Kuis", min_value=0, max_value=100, step=1.0, format="%.2f"),
                "UTS": st.column_config.NumberColumn("UTS", min_value=0, max_value=100, step=1.0, format="%.2f"),
                "UAS": st.column_config.NumberColumn("UAS", min_value=0, max_value=100, step=1.0, format="%.2f"),
            },
        )
        c_apply, c_info = st.columns([1.0, 2.6])
        with c_apply:
            if st.button("Terapkan perubahan tabel", key=f"apply_editor_{ver}", type="primary", width="stretch"):
                bersih, laporan = validasi_data(edited)
                if bersih is None:
                    st.session_state.editor_error = "Validasi tabel gagal: " + " ".join(laporan["errors"])
                    st.session_state.upload_success = None
                else:
                    terapkan_dataset(bersih, laporan, "Input manual")
                    st.session_state.editor_error = None
                    st.session_state.upload_error = None
                    st.session_state.upload_success = (
                        f"Perubahan tabel diterapkan: {len(bersih)} mahasiswa dengan ID anonim."
                    )
                st.rerun()
        with c_info:
            st.caption(
                "Validasi otomatis: minimal 10 mahasiswa; seluruh nilai numerik 0–100; tidak ada sel kosong pada kolom nilai; "
                "ID wajib format anonim `MHS-xx` dan unik."
            )

    # ---------------- Data aktif ----------------
    st.markdown("#### Data Aktif")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mahasiswa (m)", f"{m}")
    m2.metric("Komponen penilaian (n)", "4")
    m3.metric("Rentang nilai", f"{X.min():.1f}–{X.max():.1f}")
    m4.metric("Rata-rata seluruh nilai", f"{X.mean():.2f}")
    st.caption(f"Sumber data: {st.session_state.data_source_label}. Seluruh baris menggunakan ID anonim.")

    c_tbl, c_dl = st.columns([4.2, 1.0])
    with c_tbl:
        st.dataframe(
            df, hide_index=True, width="stretch",
            column_config={
                "Tugas": st.column_config.NumberColumn("Tugas", format="%.2f"),
                "Kuis": st.column_config.NumberColumn("Kuis", format="%.2f"),
                "UTS": st.column_config.NumberColumn("UTS", format="%.2f"),
                "UAS": st.column_config.NumberColumn("UAS", format="%.2f"),
            },
        )
    with c_dl:
        st.download_button(
            "Unduh data aktif (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="data_anonim_aktif.csv",
            mime="text/csv",
            key="unduh_aktif",
            width="stretch",
        )

    # ---------------- Matriks X & X^T ----------------
    st.divider()
    st.markdown("#### Matriks Nilai $X$ dan Transpose $X^T$")
    kiri, kanan = st.columns([1.12, 1.0])
    with kiri:
        st.markdown(f"**Matriks $X$ — ukuran ${m} \\times 4$** (baris = mahasiswa, kolom = komponen)")
        X_tampil = pd.DataFrame(X, index=ids, columns=KOMPONEN)
        st.dataframe(X_tampil.round(2), width="stretch")
    with kanan:
        st.markdown(f"**Matriks $X^T$ — ukuran $4 \\times {m}$** (baris = komponen, kolom = mahasiswa)")
        Xt = np.array(transpose(X.tolist()), dtype=float)
        Xt_tampil = pd.DataFrame(Xt, index=KOMPONEN, columns=ids)
        st.dataframe(Xt_tampil.round(2), width="stretch")

    # ---------------- Rata-rata per mahasiswa ----------------
    st.divider()
    st.markdown("#### Rata-rata per Mahasiswa dengan Vektor Satuan $\\mathbf{1}_4$")
    st.latex(
        r"\bar{x}_{\text{mhs}} = \frac{1}{4}\, X\, \mathbf{1}_4, "
        r"\qquad \mathbf{1}_4 = \begin{bmatrix}1\\1\\1\\1\end{bmatrix} \in \mathbb{R}^4"
    )
    st.markdown(
        "Perkalian $X \\mathbf{1}_4$ menjumlahkan keempat nilai pada setiap baris (satu mahasiswa), "
        "lalu dibagi $4$ (banyaknya komponen) sehingga diperoleh rata-rata per mahasiswa."
    )
    ones4 = np.ones(4)
    jumlah_mhs = X @ ones4
    rata_mhs = rata_rata_mahasiswa(X)
    selisih_mhs = float(np.max(np.abs(rata_mhs - X.mean(axis=1))))
    df_mhs = pd.DataFrame(
        {
            "ID_Mahasiswa": ids,
            "X · 1₄ = jumlah nilai": jumlah_mhs,
            "Rata-rata = (X · 1₄) / 4": rata_mhs,
        }
    )
    st.dataframe(df_mhs.round(4), hide_index=True, width="stretch")
    st.caption(
        f"Verifikasi: identik dengan `X.mean(axis=1)` — selisih maksimum = {selisih_mhs:.2e}."
    )

    # ---------------- Rata-rata per komponen ----------------
    st.markdown("#### Rata-rata per Komponen dengan $X^T$ dan Vektor Satuan $\\mathbf{1}_m$")
    st.latex(
        r"\bar{x}_{\text{komp}} = \frac{1}{m}\, X^T \mathbf{1}_m, "
        r"\qquad \mathbf{1}_m = \begin{bmatrix}1\\ \vdots\\1\end{bmatrix} \in \mathbb{R}^m"
    )
    st.markdown(
        "Perkalian $X^T \\mathbf{1}_m$ menjumlahkan nilai setiap komponen di seluruh mahasiswa "
        "(karena $X^T$ berukuran $4 \\times m$), lalu dibagi $m$ (banyaknya mahasiswa)."
    )
    jumlah_komp = X.T @ np.ones(m)
    rata_komp = rata_rata_komponen(X)
    selisih_komp = float(np.max(np.abs(rata_komp - X.mean(axis=0))))
    k_a, k_b = st.columns([1.05, 1.45])
    with k_a:
        df_komp = pd.DataFrame(
            {
                "Komponen": KOMPONEN,
                "Xᵀ · 1ₘ = jumlah kolom": jumlah_komp,
                "Rata-rata = (Xᵀ · 1ₘ) / m": rata_komp,
            }
        )
        st.dataframe(df_komp.round(4), hide_index=True, width="stretch")
    with k_b:
        st.markdown("**Vektor rata-rata komponen** $\\bar{x}_{\\text{komp}}^T$:")
        st.latex(
            r"\bar{x}_{\text{komp}}^T = \begin{bmatrix}"
            + " & ".join(f"{v:.2f}" for v in rata_komp)
            + r"\end{bmatrix}"
        )
        st.caption(
            f"Verifikasi: identik dengan `X.mean(axis=0)` — selisih maksimum = {selisih_komp:.2e}."
        )

    # ---------------- Statistik deskriptif ----------------
    st.markdown("#### Statistik Deskriptif per Komponen")
    stat = pd.DataFrame(
        {
            "Mean": X.mean(axis=0),
            "Median": np.median(X, axis=0),
            "Std (sampel, ddof=1)": X.std(axis=0, ddof=1),
            "Min": X.min(axis=0),
            "Max": X.max(axis=0),
        },
        index=KOMPONEN,
    )
    st.dataframe(stat.round(3), width="stretch")
    st.caption("Dihitung dari seluruh mahasiswa pada data aktif. Standar deviasi memakai definisi sampel (ddof=1).")


# ============================================================================
# TAB 2 — SPL, OBE & Determinan
# ============================================================================
def render_tab_spl() -> dict:
    df: pd.DataFrame = st.session_state.df
    ver: int = int(st.session_state.data_version)
    ids = df["ID_Mahasiswa"].astype(str).tolist()
    X = matriks_nilai(df)
    default_idx, default_target = tentukan_skenario_default(df)

    st.subheader("2 · SPL Pembobotan, OBE Manual & Determinan")
    st.markdown(
        "Mencari vektor bobot $w = [w_1, w_2, w_3, w_4]^T$ sehingga nilai akhir tiga mahasiswa acuan sama dengan targetnya, "
        "ditambah kendala jumlah bobot $w_1 + w_2 + w_3 + w_4 = 1$. Sistem disusun sebagai $A w = b$."
    )

    with st.container(border=True):
        kepala_kiri, kepala_kanan = st.columns([3.2, 1.0])
        with kepala_kiri:
            st.markdown("**Skenario SPL** — pilih 3 mahasiswa acuan dan target nilai akhirnya")
        with kepala_kanan:
            if st.button("Skenario default", key=f"reset_skenario_{ver}", width="stretch"):
                st.session_state[f"ref1_{ver}"] = int(default_idx[0])
                st.session_state[f"ref2_{ver}"] = int(default_idx[1])
                st.session_state[f"ref3_{ver}"] = int(default_idx[2])
                for k in range(3):
                    st.session_state[f"tgt{k + 1}_{ver}"] = float(default_target[k])
                st.rerun()

        kolom = st.columns(3)
        pilihan: list[int] = []
        target: list[float] = []
        for k in range(3):
            with kolom[k]:
                pilih = st.selectbox(
                    f"Mahasiswa acuan {k + 1}",
                    options=list(range(len(ids))),
                    index=int(default_idx[k]),
                    format_func=lambda i: ids[i],
                    key=f"ref{k + 1}_{ver}",
                )
                tgt = st.number_input(
                    f"Target nilai akhir {k + 1}",
                    min_value=0.0,
                    max_value=100.0,
                    value=float(default_target[k]),
                    step=0.05,
                    format="%.2f",
                    key=f"tgt{k + 1}_{ver}",
                )
                pilihan.append(int(pilih))
                target.append(float(tgt))
        st.caption(
            "Baris ke-4 sistem adalah kendala jumlah bobot: $w_1 + w_2 + w_3 + w_4 = 1$ (target 1,00). "
            "Skenario default: MHS-01, MHS-06, MHS-09 dengan target 86,90; 74,45; 84,80 → $w = [0{,}20; 0{,}15; 0{,}30; 0{,}35]^T$."
        )
        if len(set(pilihan)) < 3:
            st.warning(
                "Ada mahasiswa acuan yang sama dipilih lebih dari sekali. Baris yang identik membuat A bergantung linier "
                "(det(A) = 0), sehingga sistem tidak memiliki solusi unik."
            )

    # ---------------- Susun & selesaikan SPL ----------------
    A, b = susun_sistem_bobot(X, pilihan, target)
    det_A = informasi_determinan(A)
    gj = gauss_jordan(A, b)
    w_obe = bersihkan_bobot(np.array(gj["solusi"], dtype=float)) if gj["solusi"] is not None else None
    pembanding = bandingkan_solusi(A, b, w_obe)
    w_numpy = pembanding["solusi"] if pembanding["tersedia"] else None
    galat_numpy = pembanding["galat_maks"]

    st.markdown("#### Sistem $A w = b$")
    ca, cb = st.columns([1.5, 1.0])
    with ca:
        st.markdown("**Matriks koefisien $A$ (4 × 4)**")
        label_baris = [f"Acuan {k + 1} · {ids[pilihan[k]]}" for k in range(3)] + ["Kendala Σwᵢ = 1"]
        A_tampil = pd.DataFrame(A, index=label_baris, columns=[f"w{i + 1} ({KOMPONEN[i]})" for i in range(4)])
        st.dataframe(A_tampil.round(4), width="stretch")
    with cb:
        st.markdown("**Vektor target $b$**")
        b_tampil = pd.DataFrame({"b": b}, index=[f"Target {k + 1}" for k in range(3)] + ["Jumlah bobot"])
        st.dataframe(b_tampil.round(4), width="stretch")
        st.latex(
            r"A w = b \quad \Longleftrightarrow \quad "
            r"\begin{bmatrix} \text{3 baris nilai acuan} \\ 1\ \ 1\ \ 1\ \ 1 \end{bmatrix}"
            r"\begin{bmatrix} w_1 \\ w_2 \\ w_3 \\ w_4 \end{bmatrix}"
            r"= \begin{bmatrix} b_1 \\ b_2 \\ b_3 \\ 1 \end{bmatrix}"
        )

    # ---------------- Determinan A ----------------
    st.markdown("#### Determinan Matriks Koefisien $A$")
    d1, d2, d3 = st.columns(3)
    d1.metric("det(A)", f"{det_A['nilai']:.4f}")
    d2.metric("Status", "Nonsingular" if det_A["nonsingular"] else "Singular")
    d3.metric("|kofaktor − eliminasi|", f"{abs(det_A['nilai_cofactor'] - det_A['nilai_eliminasi']):.2e}")
    if det_A["nonsingular"]:
        st.success(
            f"det(A) = {det_A['nilai']:.6f} ≠ 0 → A nonsingular: SPL A w = b memiliki solusi unik."
        )
    else:
        st.error(
            f"det(A) = {det_A['nilai']:.6e} ≈ 0 (ambang {det_A['toleransi']:.0e}) → A singular: "
            "sistem tidak memiliki solusi unik (bisa tak hingga solusinya atau tidak konsisten)."
        )
    st.caption(
        f"Verifikasi dua metode manual: ekspansi kofaktor = {det_A['nilai_cofactor']:.6f}; "
        f"eliminasi Gauss = {det_A['nilai_eliminasi']:.6f}."
    )
    with st.expander("Makna nonsingularitas & catatan penting tentang determinan", expanded=True):
        st.markdown(
            r"""
- **Nonsingular ($\det(A) \neq 0$):** matriks $A$ memiliki invers, baris-baris dan kolom-kolomnya **bebas linier**, dan SPL $Aw = b$ memiliki **solusi unik** untuk setiap vektor $b$. Secara geometris, vektor-vektor baris $A$ membentuk parallelepiped bervolume tidak nol (tidak "gepeng" ke dimensi lebih rendah).
- **Singular ($\det(A) \approx 0$):** ada baris/kolom yang merupakan kombinasi linier baris/kolom lain (misalnya dua mahasiswa acuan identik atau satu baris kelipatan baris lain). Solusi unik tidak ada: sistem bisa memiliki **tak hingga solusi** (konsisten, ada variabel bebas) atau **tidak memiliki solusi** (tidak konsisten).
- **Catatan tegas:** determinan $A$ hanyalah ukuran aljabar dari matriks koefisien pembobotan. **Determinan bukan indeks prestasi (IPK), bukan ukuran rata-rata nilai mahasiswa, dan bukan ukuran pintar/tidaknya mahasiswa.** Nilainya bergantung pada skala baris dan satuan, sehingga tidak dapat dimaknai sebagai "skor" prestasi.
"""
        )

    # ---------------- OBE manual step-by-step ----------------
    st.markdown("#### Solusi dengan OBE Manual (Gauss-Jordan + Partial Pivoting)")
    st.markdown(
        "Matriks augmented $[A \\mid b]$ direduksi dengan operasi baris elementer: "
        "**tukar baris** $R_i \\leftrightarrow R_j$, **skala baris** $R_i \\leftarrow k R_i$, dan "
        "**eliminasi** $R_i \\leftarrow R_i + c R_j$. Partial pivoting memilih elemen dengan nilai absolut terbesar "
        "di kolom pivot sebelum eliminasi agar galat pembulatan tetap kecil. Seluruh operasi dihitung manual oleh "
        "`gauss_jordan()` di `linalg_core.py` (tanpa `np.linalg.solve`)."
    )
    st.markdown(
        f"Total operasi baris: **{len(gj['langkah'])} langkah** · Pivot kolom: {', '.join(f'kolom {k + 1}' for k in gj['pivot_kolom']) or '—'} · "
        f"rank(A) = {gj['rank_A']}, rank([A|b]) = {gj['rank_aug']}."
    )
    if gj["langkah"]:
        with st.container(height=540, border=True):
            for langkah in gj["langkah"]:
                st.markdown(
                    f"**Langkah {langkah['no']} · `{langkah['operasi']}`**\n\n"
                    f"{langkah['keterangan']}\n\n"
                    + matriks_ke_markdown(langkah["matriks"], ["w₁", "w₂", "w₃", "w₄", "b"])
                )
    else:
        st.info("Tidak ada operasi baris yang diperlukan; matriks sudah dalam bentuk eselon baris tereduksi.")

    with st.expander("Lihat matriks augmented awal dan hasil akhir RREF"):
        c_awal, c_akhir = st.columns(2)
        with c_awal:
            st.markdown("**Augmented awal $[A \\mid b]$**")
            st.dataframe(
                pd.DataFrame(gj["augmented_awal"], index=[f"R{i + 1}" for i in range(gj["n"])],
                             columns=["w₁", "w₂", "w₃", "w₄", "b"]).round(4),
                width="stretch",
            )
        with c_akhir:
            st.markdown("**Hasil akhir RREF**")
            st.dataframe(
                pd.DataFrame(gj["rref"], index=[f"R{i + 1}" for i in range(gj["n"])],
                             columns=["w₁", "w₂", "w₃", "w₄", "b"]).round(4),
                width="stretch",
            )

    # ---------------- Solusi & verifikasi NumPy ----------------
    st.markdown("#### Solusi OBE, Uji Kelayakan Bobot & Verifikasi NumPy")
    uji = None
    if w_obe is None:
        if gj["status"] == "tidak_ada":
            st.error(
                "SPL tidak konsisten: pada RREF muncul baris berbentuk [0 0 0 0 | c] dengan c ≠ 0, sehingga tidak ada solusi. "
                "Biasanya ini terjadi karena dua mahasiswa acuan identik tetapi targetnya berbeda."
            )
        else:
            st.error(
                "A singular: OBE tidak menghasilkan solusi tunggal (ada variabel bebas / tak hingga solusi). "
                "Pilih tiga mahasiswa acuan yang berbeda atau ubah target."
            )
    else:
        uji = validasi_bobot(w_obe, tol=1e-6)
        s1, s2 = st.columns([1.35, 1.0])
        with s1:
            st.markdown("**Perbandingan solusi OBE manual vs `np.linalg.solve(A, b)`**")
            df_w = pd.DataFrame(
                {
                    "Komponen": KOMPONEN,
                    "Bobot w (OBE manual)": w_obe,
                    "Bobot w (np.linalg.solve)": w_numpy if w_numpy is not None else np.nan,
                    "|selisih|": np.abs(w_obe - w_numpy) if w_numpy is not None else np.nan,
                }
            )
            st.dataframe(df_w.round(8), hide_index=True, width="stretch")
        with s2:
            st.markdown("**Vektor bobot hasil OBE manual**")
            st.latex(
                r"w = \begin{bmatrix}" + r"\\".join(f"{v:.6f}" for v in w_obe) + r"\end{bmatrix}"
            )
            if galat_numpy is not None:
                st.metric("Galat maksimum OBE vs NumPy", f"{galat_numpy:.2e}")
                if galat_numpy < 1e-6:
                    st.success("Akurasi terverifikasi: galat < 1e-6.")
                else:
                    st.warning("Galat cukup besar; periksa skala data atau kondisi matriks.")
            else:
                st.warning(f"Perbandingan NumPy tidak tersedia: {pembanding['pesan']}")

        st.markdown("**Uji otomatis kelayakan bobot**")
        tabel_uji = pd.DataFrame(
            [
                {
                    "Uji": "Semua wᵢ ≥ 0",
                    "Hasil": "LULUS" if uji["nonnegatif"] else "GAGAL",
                    "Detail": f"min(wᵢ) = {uji['nilai_minimum']:.6e}",
                },
                {
                    "Uji": "Σwᵢ = 1 (toleransi 1e-6)",
                    "Hasil": "LULUS" if uji["jumlah_satu"] else "GAGAL",
                    "Detail": f"Σwᵢ = {uji['jumlah']:.10f}; |Σwᵢ − 1| = {uji['selisih_jumlah']:.2e}",
                },
                {
                    "Uji": "det(A) ≠ 0 (nonsingular)",
                    "Hasil": "LULUS" if det_A["nonsingular"] else "GAGAL",
                    "Detail": f"det(A) = {det_A['nilai']:.6g}",
                },
            ]
        )
        st.dataframe(tabel_uji, hide_index=True, width="stretch")

        if not uji["nonnegatif"]:
            negatif = [f"w{i + 1} = {w_obe[i]:.4f}" for i in range(4) if w_obe[i] < -1e-9]
            st.warning(
                "Bobot negatif terdeteksi: " + ", ".join(negatif) + ". Bobot negatif berarti komponen tersebut diberi "
                "'penalti' (nilai tinggi justru menurunkan nilai akhir) dan tidak lazim untuk pembobotan nilai. "
                "Gunakan opsi **bobot manual (fallback)** di bawah, atau ubah mahasiswa acuan/target."
            )
        if not uji["jumlah_satu"]:
            st.warning(
                f"Jumlah bobot = {uji['jumlah']:.8f}, tidak sama dengan 1 dalam toleransi 1e-6. "
                "Gunakan opsi bobot manual (fallback) di bawah."
            )
        if not det_A["nonsingular"]:
            st.warning(
                "Matriks A singular (det ≈ 0): hasil OBE bukan solusi unik. Pilih kombinasi 3 mahasiswa acuan yang lain "
                "atau gunakan bobot manual (fallback) di bawah."
            )
        if bool(uji["valid"] and det_A["nonsingular"]):
            st.success(
                "Semua uji terpenuhi: bobot OBE manual non-negatif, berjumlah 1, dan sistem nonsingular. "
                "Bobot ini layak dipakai untuk menghitung nilai akhir."
            )

    spl_valid = bool(w_obe is not None and det_A["nonsingular"] and uji is not None and uji["valid"])

    # ---------------- Fallback bobot manual ----------------
    st.markdown("#### Bobot Aktif untuk Analisis (Hasil SPL atau Fallback Manual)")
    paksa_manual = st.checkbox(
        "Gunakan bobot manual (fallback) sebagai pengganti hasil SPL",
        value=False,
        key=f"paksa_manual_{ver}",
        help="Aktifkan jika hasil SPL tidak layak (misalnya bobot negatif) atau Anda ingin membandingkan dengan bobot manual.",
    )
    with st.container(border=True):
        if not spl_valid:
            st.warning(
                "Hasil SPL tidak layak dipakai. Sistem otomatis beralih ke **bobot manual yang valid (fallback)** di bawah."
            )
        elif paksa_manual:
            st.info("Mode manual aktif: bobot manual di bawah menggantikan solusi SPL.")
        else:
            st.caption(
                "Hasil SPL valid dan sedang dipakai. Centang opsi di atas bila ingin memakai bobot manual sebagai fallback."
            )
        kolom_w = st.columns(4)
        w_manual_list: list[float] = []
        for i in range(4):
            with kolom_w[i]:
                w_manual_list.append(
                    st.number_input(
                        f"w{i + 1} — {KOMPONEN[i]}",
                        min_value=0.0,
                        max_value=1.0,
                        value=float(DEFAULT_WEIGHTS[i]),
                        step=0.01,
                        format="%.4f",
                        key=f"wmanual{i}_{ver}",
                    )
                )
        w_manual = np.array(w_manual_list, dtype=float)
        uji_manual = validasi_bobot(w_manual, tol=1e-6)
        st.caption(
            f"Uji bobot manual: Σwᵢ = {uji_manual['jumlah']:.6f}; |Σwᵢ − 1| = {uji_manual['selisih_jumlah']:.2e} → "
            + ("valid (non-negatif dan berjumlah 1)." if uji_manual["valid"] else "TIDAK valid (jumlah harus 1 dalam toleransi 1e-6).")
        )

    if (not spl_valid) or paksa_manual:
        if uji_manual["valid"]:
            w_aktif = bersihkan_bobot(w_manual)
            sumber = "Bobot manual (fallback)"
        else:
            w_aktif = DEFAULT_WEIGHTS.copy()
            sumber = "Bobot default bawaan (fallback karena bobot manual tidak valid)"
            st.warning(
                "Bobot manual tidak valid karena jumlahnya tidak sama dengan 1. Sistem memakai bobot default bawaan "
                "w = [0.20, 0.15, 0.30, 0.35] yang valid."
            )
    else:
        w_aktif = w_obe
        sumber = "Solusi SPL (OBE manual)"

    st.markdown(f"**Bobot aktif:** {sumber}")
    kolom_aktif = st.columns(4)
    for i in range(4):
        kolom_aktif[i].metric(f"w{i + 1} · {KOMPONEN[i]}", f"{w_aktif[i]:.4f}")
    st.caption(
        f"Σwᵢ aktif = {float(np.sum(w_aktif)):.10f} · vektor bobot aktif $w^T = ["
        + ",\\ ".join(f"{v:.4f}" for v in w_aktif) + "]$"
    )

    return {
        "w": w_aktif,
        "sumber": sumber,
        "w_obe": w_obe,
        "w_manual": w_manual,
        "spl_valid": spl_valid,
        "A": A,
        "b": b,
        "determinan": det_A,
        "gj": gj,
    }


# ============================================================================
# TAB 3 — Nilai Akhir & Ruang Vektor
# ============================================================================
def render_tab_nilai_ruang(df: pd.DataFrame, X: np.ndarray, bobot_info: dict) -> None:
    ids = df["ID_Mahasiswa"].astype(str).tolist()
    ver: int = int(st.session_state.data_version)
    w = np.asarray(bobot_info["w"], dtype=float)
    y = X @ w
    kategori = kategori_nilai(y)

    st.subheader("3 · Nilai Akhir & Ruang Vektor R⁴")
    st.markdown(
        f"Bobot aktif yang dipakai: **{bobot_info['sumber']}** dengan "
        "$w^T = [" + ",\\ ".join(f"{v:.4f}" for v in w) + "]$."
    )

    # ---------------- Transformasi R^4 -> R^1 ----------------
    st.markdown("#### Transformasi Linier Pembobotan $\\mathbb{R}^4 \\to \\mathbb{R}^1$: $y = Xw$")
    st.markdown(
        "Setiap profil mahasiswa (baris $v_i^T \\in \\mathbb{R}^4$ dari $X$) dipetakan menjadi satu skalar nilai akhir "
        "$y_i = v_i \\cdot w = \\sum_{j=1}^4 v_{ij} w_j$. Hasilnya vektor $y \\in \\mathbb{R}^m$."
    )
    st.markdown(
        f"Contoh perhitungan untuk **{ids[0]}**: "
        f"$y = {X[0, 0]:g}({w[0]:.4f}) + {X[0, 1]:g}({w[1]:.4f}) + {X[0, 2]:g}({w[2]:.4f}) + {X[0, 3]:g}({w[3]:.4f}) = {y[0]:.4f}$."
    )

    tabel = pd.DataFrame(
        {
            "ID_Mahasiswa": ids,
            "Tugas": X[:, 0],
            "Kuis": X[:, 1],
            "UTS": X[:, 2],
            "UAS": X[:, 3],
            "Nilai_Akhir": y,
            "Kategori": kategori,
        }
    )
    tabel = tabel.sort_values("Nilai_Akhir", ascending=False, kind="mergesort").reset_index(drop=True)
    tabel.insert(0, "Peringkat", np.arange(1, len(tabel) + 1))

    n1, n2, n3, n4 = st.columns(4)
    n1.metric("Rata-rata nilai akhir", f"{y.mean():.2f}")
    n2.metric("Tertinggi", f"{y.max():.2f}")
    n3.metric("Terendah", f"{y.min():.2f}")
    n4.metric("Median", f"{np.median(y):.2f}")

    st.markdown("**Peringkat dan nilai akhir mahasiswa** (diurutkan dari tertinggi)")
    st.dataframe(
        tabel.round({"Tugas": 2, "Kuis": 2, "UTS": 2, "UAS": 2, "Nilai_Akhir": 2}),
        hide_index=True,
        width="stretch",
        column_config={"Nilai_Akhir": st.column_config.NumberColumn("Nilai_Akhir = y", format="%.2f")},
    )
    st.caption(
        "Kategori nilai akhir: " + " · ".join(URUTAN_KATEGORI) + ". Peringkat 1 = nilai akhir tertinggi."
    )

    g_kiri, g_kanan = st.columns([1.05, 1.0])
    with g_kiri:
        tampilkan_grafik(plot_peringkat(y, ids, kategori))
    with g_kanan:
        tampilkan_grafik(plot_distribusi_nilai(y))
    st.caption(
        "Kiri: peringkat nilai akhir (batang horizontal, warna = kategori). "
        "Kanan: distribusi nilai akhir (histogram) beserta mean dan median."
    )

    # ---------------- Ruang vektor R^4 ----------------
    st.divider()
    st.markdown("#### Ruang Vektor $\\mathbb{R}^4$: Setiap Mahasiswa adalah Vektor Profil")
    st.markdown(
        "Vektor profil mahasiswa $v_i = [\\text{Tugas}, \\text{Kuis}, \\text{UTS}, \\text{UAS}]^T \\in \\mathbb{R}^4$. "
        "Dua fitur berikut mengeksplorasi struktur ruang vektor: **kombinasi linier** dan **proyeksi ortogonal**."
    )
    sub_lin, sub_proj = st.tabs(["Kombinasi Linier  α·v_a + β·v_b", "Proyeksi Ortogonal  v ke u"])

    # ----- Kombinasi linier -----
    with sub_lin:
        ca, cb = st.columns(2)
        with ca:
            ia = st.selectbox(
                "Vektor v_a — mahasiswa A", options=list(range(len(ids))), index=0,
                format_func=lambda i: ids[i], key=f"lin_a_{ver}",
            )
        with cb:
            ib = st.selectbox(
                "Vektor v_b — mahasiswa B", options=list(range(len(ids))), index=min(3, len(ids) - 1),
                format_func=lambda i: ids[i], key=f"lin_b_{ver}",
            )
        sa, sb = st.columns(2)
        with sa:
            alpha = st.slider("Koefisien α (alpha)", min_value=-1.0, max_value=2.0, value=0.6, step=0.05, key="lin_alpha")
        with sb:
            beta = st.slider("Koefisien β (beta)", min_value=-1.0, max_value=2.0, value=0.4, step=0.05, key="lin_beta")

        va, vb = X[ia], X[ib]
        v_baru = kombinasi_linier(va, vb, alpha, beta)
        st.markdown(
            f"**v_baru = {alpha:.2f} · v({ids[ia]}) + {beta:.2f} · v({ids[ib]})** — "
            "kombinasi linier dua vektor profil di $\\mathbb{R}^4$."
        )
        df_lin = pd.DataFrame(
            {
                "Vektor": [f"v_a = {ids[ia]}", f"v_b = {ids[ib]}", f"α·v_a ({alpha:.2f})", f"β·v_b ({beta:.2f})", "v_baru = αv_a + βv_b"],
                **{KOMPONEN[j]: [va[j], vb[j], alpha * va[j], beta * vb[j], v_baru[j]] for j in range(4)},
            }
        )
        ct, ck = st.columns([1.5, 1.0])
        with ct:
            st.dataframe(df_lin.round(3), hide_index=True, width="stretch")
        with ck:
            st.markdown("**Rincian perhitungan per komponen**")
            for j in range(4):
                st.markdown(
                    f"- {KOMPONEN[j]}: ${alpha:.2f}({va[j]:g}) + {beta:.2f}({vb[j]:g}) = {v_baru[j]:.3f}$"
                )
            if alpha >= 0 and beta >= 0 and abs(alpha + beta - 1.0) <= 1e-9:
                st.success("α, β ≥ 0 dan α + β = 1 → kombinasi **konveks**: v_baru berada di antara v_a dan v_b.")
            else:
                pesan = (
                    f"α + β = {alpha + beta:.2f}. Karena bukan kombinasi konveks (syaratnya α, β ≥ 0 dan α + β = 1), "
                    "v_baru dapat berada di luar segmen v_a–v_b."
                )
                if v_baru.min() < 0 or v_baru.max() > 100:
                    pesan += " Nilainya juga keluar dari rentang 0–100 sehingga bukan profil nilai yang sah."
                st.info(pesan)
        tampilkan_grafik(
            plot_profil_batang(
                KOMPONEN,
                [va, vb, v_baru],
                [f"v_a = {ids[ia]}", f"v_b = {ids[ib]}", "v_baru = αv_a + βv_b"],
                judul="Kombinasi Linier Dua Vektor Profil di R⁴",
            )
        )

    # ----- Proyeksi ortogonal -----
    with sub_proj:
        pv, pu = st.columns(2)
        with pv:
            iv = st.selectbox(
                "Vektor v — profil mahasiswa", options=list(range(len(ids))), index=0,
                format_func=lambda i: ids[i], key=f"proj_v_{ver}",
            )
        with pu:
            opsi_u = ["Profil target [85, 85, 85, 85]"] + [f"Profil {idn}" for idn in ids]
            pilihan_u = st.selectbox("Vektor referensi u", options=opsi_u, index=0, key=f"proj_u_{ver}")

        v = X[iv]
        if pilihan_u == opsi_u[0]:
            u = np.array([85.0, 85.0, 85.0, 85.0])
            nama_u = "profil target [85, 85, 85, 85]"
        else:
            id_u = pilihan_u.replace("Profil ", "", 1)
            iu = ids.index(id_u)
            u = X[iu]
            nama_u = f"profil {id_u}"

        pr = proyeksi_ortogonal(v, u)
        st.latex(
            r"\operatorname{proj}_u(v) = \frac{v \cdot u}{u \cdot u}\,u, "
            r"\qquad \cos\theta = \frac{v \cdot u}{\|v\|\,\|u\|}"
        )
        st.markdown(f"**v** = {ids[iv]} · **u** = {nama_u}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Koefisien c = (v·u)/(u·u)", f"{pr['koefisien']:.4f}")
        m2.metric("Norma ‖v‖", f"{pr['norma_v']:.3f}")
        m3.metric("Jarak Euclidean ‖v − u‖", f"{pr['jarak']:.3f}")
        m4.metric("Cosine similarity", f"{pr['cosine']:.4f}")
        st.caption(
            f"‖u‖ = {pr['norma_u']:.3f} · ‖proj_u(v)‖ = {pr['norma_proyeksi']:.3f} · "
            f"sudut θ = {pr['sudut_derajat']:.2f}° (0° searah, 90° ortogonal, 180° berlawanan)."
        )

        with st.container(border=True):
            st.markdown("**Langkah perhitungan**")
            st.markdown(
                f"1. $v \\cdot u = ({v[0]:g})({u[0]:g}) + ({v[1]:g})({u[1]:g}) + ({v[2]:g})({u[2]:g}) + ({v[3]:g})({u[3]:g}) = {pr['dot_vu']:.3f}$"
            )
            st.markdown(
                f"2. $u \\cdot u = ({u[0]:g})^2 + ({u[1]:g})^2 + ({u[2]:g})^2 + ({u[3]:g})^2 = {pr['dot_uu']:.3f}$"
            )
            st.markdown(
                f"3. $c = \\dfrac{{v \\cdot u}}{{u \\cdot u}} = {pr['koefisien']:.5f}$ → "
                "$\\operatorname{proj}_u(v) = c\\,u = [" + ",\\ ".join(f"{x:.3f}" for x in pr["proyeksi"]) + "]^T$"
            )
            st.markdown(
                "4. Residu $v - \\operatorname{proj}_u(v) = [" + ",\\ ".join(f"{x:.3f}" for x in pr["residu"]) +
                f"]^T$; cek ortogonalitas: residu $\\cdot\\, u = {pr['dot_residu_u']:.2e} \\approx 0$."
            )
            st.markdown(
                f"5. $\\cos\\theta = \\dfrac{{v \\cdot u}}{{\\|v\\|\\,\\|u\\|}} = {pr['cosine']:.5f}$ → "
                f"$\\theta = {pr['sudut_derajat']:.2f}^\\circ$."
            )

        df_proj = pd.DataFrame(
            {
                "Vektor": ["v (mahasiswa)", "u (referensi)", "proj_u(v) = c·u", "residu = v − proj_u(v)", "selisih v − u"],
                **{
                    KOMPONEN[j]: [v[j], u[j], pr["proyeksi"][j], pr["residu"][j], v[j] - u[j]]
                    for j in range(4)
                },
            }
        )
        st.dataframe(df_proj.round(3), hide_index=True, width="stretch")
        if pr["ortogonal"]:
            st.success("Verifikasi: residu ortogonal terhadap u (residu · u ≈ 0), sehingga v = proj_u(v) + residu.")
        tampilkan_grafik(
            plot_profil_batang(
                KOMPONEN,
                [v, u, pr["proyeksi"], pr["residu"]],
                ["v (mahasiswa)", "u (referensi)", "proj_u(v)", "residu = v − proj_u(v)"],
                judul="Proyeksi Ortogonal v ke u di R⁴",
            )
        )

    # ---------------- Profil nilai antar mahasiswa ----------------
    st.divider()
    st.markdown("#### Perbandingan Profil Nilai Antar Mahasiswa (Grafik Batang & Radar)")
    bawaan_pilih = [x for x in ("MHS-01", "MHS-06", "MHS-09") if x in ids]
    if not bawaan_pilih:
        bawaan_pilih = ids[: min(3, len(ids))]
    dipilih = st.multiselect(
        "Pilih mahasiswa yang dibandingkan (disarankan 2–5 agar grafik terbaca)",
        options=ids,
        default=bawaan_pilih,
        key=f"profil_multiselect_{ver}",
    )
    if len(dipilih) == 0:
        st.info("Pilih minimal satu mahasiswa untuk menampilkan grafik profil.")
    else:
        if len(dipilih) > 5:
            st.caption("Hanya 5 mahasiswa pertama yang divisualisasikan agar grafik tetap terbaca.")
        idx_pilih = [ids.index(x) for x in dipilih[:5]]
        vektor = [X[i] for i in idx_pilih]
        label_seri = [ids[i] for i in idx_pilih]
        gb, gr = st.columns([1.15, 1.0])
        with gb:
            tampilkan_grafik(
                plot_profil_batang(KOMPONEN, vektor, label_seri, judul="Profil Nilai per Komponen (Batang)")
            )
        with gr:
            tampilkan_grafik(
                plot_profil_radar(KOMPONEN, vektor, label_seri, judul="Profil Nilai per Komponen (Radar)")
            )


# ============================================================================
# TAB 4 — Eigen, PCA & Transformasi Linier
# ============================================================================
def render_tab_pca(df: pd.DataFrame, X: np.ndarray, y: np.ndarray, kategori, bobot_info: dict) -> None:
    ids = df["ID_Mahasiswa"].astype(str).tolist()
    m = len(ids)
    pca = analisis_pca(X)
    S = pca["kovarians"]
    Xc = pca["Xc"]
    eigval = pca["eigenvalue"]
    eigvec = pca["eigenvector"]
    rasio = pca["rasio"]
    kum = pca["kumulatif"]
    skor = pca["skor"]
    total = float(pca["total_variansi"])

    st.subheader("4 · Nilai & Vektor Eigen, PCA, dan Transformasi Linier")
    st.markdown(
        "PCA (Principal Component Analysis) mencari arah-arah ortogonal dengan variansi maksimum dari data yang telah "
        "dipusatkan. Langkahnya: mean-centering → matriks kovarians → eigen decomposition → proyeksi."
    )
    if total <= 1e-12:
        st.warning(
            "Total variansi data nol (semua nilai identik). Arah komponen utama tidak terdefinisi dan rasio variansi ditampilkan 0%."
        )

    # ---------------- Langkah 1: mean-centering ----------------
    st.markdown("#### Langkah 1 — Mean-Centering: $X_c = X - \\mathbf{1}_m \\bar{x}_{\\text{komp}}^T$")
    st.latex(
        r"X_c = X - \mathbf{1}_m \bar{x}_{\text{komp}}^T \in \mathbb{R}^{m \times 4}, \qquad "
        r"\bar{x}_{\text{komp}} = \frac{1}{m} X^T \mathbf{1}_m"
    )
    k1, k2 = st.columns([1.0, 1.65])
    with k1:
        st.markdown("**Rata-rata komponen (vektor pengurang)**")
        st.dataframe(
            pd.DataFrame({"Komponen": KOMPONEN, "Rata-rata": pca["rata_rata"]}).round(4),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Setiap kolom $X$ dikurangi rata-ratanya sendiri (outer product $\\mathbf{1}_m \\bar{x}_{\\text{komp}}^T$). "
            f"Jumlah tiap kolom $X_c$ = 0 (galat maks {float(np.max(np.abs(Xc.sum(axis=0)))):.2e})."
        )
    with k2:
        with st.expander("Lihat matriks terpusat $X_c$ (m × 4)", expanded=False):
            st.dataframe(pd.DataFrame(Xc, index=ids, columns=KOMPONEN).round(4), width="stretch")

    # ---------------- Langkah 2: kovarians ----------------
    st.markdown("#### Langkah 2 — Matriks Kovarians Sampel: $S = \\dfrac{1}{m - 1} X_c^T X_c$")
    st.latex(
        r"S = \frac{1}{" + str(m) + r" - 1}\, X_c^T X_c = \frac{1}{" + str(m - 1) + r"}\, X_c^T X_c \in \mathbb{R}^{4 \times 4}"
    )
    ks, ki = st.columns([1.08, 1.0])
    with ks:
        st.markdown("**Matriks kovarians $S$** (baris & kolom = komponen)")
        st.dataframe(pd.DataFrame(S, index=KOMPONEN, columns=KOMPONEN).round(4), width="stretch")
    with ki:
        st.markdown("**Interpretasi elemen $S$**")
        st.markdown(
            "- Diagonal $S_{jj}$ = **variansi** komponen ke-$j$.\n"
            "- Off-diagonal $S_{jk}$ = **kovarians** antara komponen $j$ dan $k$ (positif = cenderung bergerak searah).\n"
            "- $S$ simetris ($S = S^T$) dan berukuran 4 × 4 karena ada 4 komponen penilaian.\n"
            f"- Total variansi = trace$(S)$ = {float(np.trace(S)):.4f}."
        )
        st.caption(f"Simetri terverifikasi: selisih maks |S − Sᵀ| = {float(np.max(np.abs(S - S.T))):.2e}.")

    # ---------------- Determinan sub-matriks 2x2 ----------------
    st.markdown("##### Determinan Sub-Matriks Kovarians 2 × 2")
    st.markdown(
        "Pilih dua komponen. Sub-matriks $S_{2\\times2}$ memuat variansi kedua komponen di diagonal dan kovariansnya di off-diagonal."
    )
    dk1, dk2 = st.columns(2)
    with dk1:
        k_1 = st.selectbox("Komponen pertama", options=KOMPONEN, index=0, key="det_komp1")
    with dk2:
        k_2 = st.selectbox("Komponen kedua", options=KOMPONEN, index=1, key="det_komp2")
    S_sub = submatriks_kovarians(S, k_1, k_2)
    det_sub = informasi_determinan(S_sub)

    dd1, dd2, dd3 = st.columns([1.0, 1.0, 1.55])
    with dd1:
        st.markdown(f"**Sub-matriks $S[{k_1}, {k_2}]$**")
        # Nama kolom dibuat unik agar tetap aman ketika k_1 == k_2 (pasangan komponen sama)
        st.dataframe(
            pd.DataFrame(
                S_sub, index=[f"baris 1 · {k_1}", f"baris 2 · {k_2}"], columns=[f"kolom 1 · {k_1}", f"kolom 2 · {k_2}"]
            ).round(4),
            width="stretch",
        )
    with dd2:
        st.metric("det(sub-matriks 2×2)", f"{det_sub['nilai']:.4f}")
        st.caption(
            f"Rumus: $s_{{11}}s_{{22}} - s_{{12}}s_{{21}}$ = {S_sub[0, 0]:.4f} × {S_sub[1, 1]:.4f} − "
            f"({S_sub[0, 1]:.4f}) × ({S_sub[1, 0]:.4f})"
        )
    with dd3:
        if det_sub["nonsingular"]:
            st.success(
                f"det = {det_sub['nilai']:.4f} ≠ 0 → sub-matriks **nonsingular**: kedua kolomnya bebas linier; "
                f"{k_1} dan {k_2} tidak kolinear sempurna dan membawa informasi variansi yang berbeda."
            )
        else:
            st.error(
                f"det = {det_sub['nilai']:.3e} ≈ 0 → sub-matriks **singular**: kedua kolomnya bergantung linier "
                "(komponen yang sama dipilih, atau salah satu komponen tidak bervariasi)."
            )

    with st.expander("Makna nonsingularitas sub-matriks kovarians & catatan penting", expanded=True):
        st.markdown(
            r"""
- **Nonsingular ($\det \neq 0$):** dua kolom sub-matriks kovarians **bebas linier** — tidak ada kolom yang merupakan kelipatan kolom lain. Artinya kedua komponen tidak berhubungan linier sempurna dan masing-masing membawa variansi yang berbeda; sub-matriks dapat diinvers.
- **Singular ($\det \approx 0$):** kolom-kolomnya bergantung linier (salah satu kelipatan/konstan terhadap yang lain, atau variansinya nol). Kovarians kedua komponen tidak dapat diinvers; secara geometris "luas" sebaran 2D-nya nol (titik-titik mengumpul pada satu garis).
- **Catatan tegas:** determinan sub-matriks kovarians **bukan indeks prestasi, bukan IPK, dan bukan ukuran rata-rata nilai mahasiswa**. Nilai ini hanya mengukur sebaran/variabilitas bersama dua komponen dan sangat bergantung pada skala (satuan nilai).
"""
        )

    # ---------------- Langkah 3: eigen ----------------
    st.markdown("#### Langkah 3 — Eigenvalue & Eigenvector dari $S$")
    st.markdown(
        "Karena $S$ simetris, `np.linalg.eigh` menghasilkan eigenvalue real dan eigenvector ortogonal. "
        "Persamaan eigen: $S v_k = \\lambda_k v_k$. Pasangan eigen diurutkan dari eigenvalue terbesar ke terkecil."
    )
    df_eig = pd.DataFrame(
        {
            "Komponen utama": [f"PC{k + 1}" for k in range(4)],
            "Eigenvalue λ": eigval,
            "Rasio variansi (%)": rasio,
            "Kumulatif (%)": kum,
        }
    )
    ke1, ke2 = st.columns([1.05, 1.0])
    with ke1:
        st.markdown("**Eigenvalue, rasio variansi, dan kumulatif**")
        st.dataframe(df_eig.round(4), hide_index=True, width="stretch")
        st.caption(
            f"Jumlah seluruh rasio variansi = {float(rasio.sum()):.10f}% (harus 100%). "
            f"Total variansi = trace(S) = {float(np.trace(S)):.4f} = Σλ = {float(eigval.sum()):.4f}. "
            f"Galat maksimum ‖S vₖ − λₖ vₖ‖ = {pca['galat_eigen']:.2e}."
        )
    with ke2:
        st.markdown("**Matriks eigenvector $V$** (kolom = PC1…PC4, baris = komponen)")
        st.dataframe(
            pd.DataFrame(eigvec, index=KOMPONEN, columns=[f"PC{k + 1}" for k in range(4)]).round(4),
            width="stretch",
        )
        with st.expander("Makna eigenvalue & eigenvector"):
            st.markdown(
                "- **Eigenvalue $\\lambda_k$** = besarnya variansi data pada arah eigenvector ke-$k$.\n"
                "- **Eigenvector $v_k$** = arah (loading) di ruang 4 komponen. Tiap kolom adalah vektor satuan ($\\|v_k\\| = 1$) dan saling ortogonal.\n"
                "- PC1 menangkap variansi terbesar. Rasio variansi terjelaskan = $\\lambda_k / \\sum_j \\lambda_j \\times 100\\%$.\n"
                "- Tanda eigenvector distabilkan (loading terbesar dibuat positif) agar plot konsisten."
            )

    st.markdown("**Scree plot — rasio variansi terjelaskan dan kumulatifnya**")
    tampilkan_grafik(plot_scree(rasio, kum))
    st.caption(
        f"PC1 menjelaskan {rasio[0]:.2f}% variansi; PC1 + PC2 menjelaskan {kum[1]:.2f}% variansi. "
        f"Sisa {max(0.0, 100.0 - float(kum[1])):.2f}% variansi berada pada PC3 dan PC4."
    )

    # ---------------- Langkah 4: transformasi & proyeksi ----------------
    st.markdown("#### Langkah 4 — Transformasi Linier & Proyeksi PCA")
    st.markdown(
        "**Transformasi R⁴ → R² (proyeksi PCA):** $Z = X_c W_2$ dengan $W_2 = [v_1\\;\\; v_2] \\in \\mathbb{R}^{4 \\times 2}$ "
        "berisi dua eigenvector teratas. Baris ke-$i$ dari $Z$ adalah koordinat (PC1, PC2) milik mahasiswa ke-$i$."
    )
    st.latex(
        r"Z = X_c W_2 \in \mathbb{R}^{" + str(m) + r" \times 2}, \qquad "
        r"W_2 = [\,v_1 \;\; v_2\,] \in \mathbb{R}^{4 \times 2}, \qquad "
        r"z_i = (x_i - \bar{x})^T W_2"
    )
    st.markdown(
        f"**Transformasi R⁴ → R¹** telah dihitung di Tab 3: $y = Xw$ dengan bobot aktif ({bobot_info['sumber']}). "
        "Proyeksi 1D ke PC1, $z_1 = X_c v_1$, ditampilkan di bawah sebagai transformasi R⁴ → R¹ alternatif berbasis variansi."
    )

    with st.expander("Lihat tabel skor komponen utama (PC1–PC4)", expanded=False):
        df_skor = pd.DataFrame(skor, index=ids, columns=[f"PC{k + 1}" for k in range(4)])
        df_skor.insert(0, "Nilai_Akhir_y", y)
        df_skor["Kategori"] = list(kategori)
        st.dataframe(df_skor.round(4), width="stretch")
        st.caption("Koordinat PC = proyeksi baris $X_c$ pada eigenvector. Tanda skor bergantung pada orientasi eigenvector.")

    st.markdown("**Proyeksi 2D — bidang (PC1, PC2)**")
    tampilkan_grafik(plot_pca_scatter(skor, ids, kategori, eigvec, eigval, rasio))
    st.caption(
        f"Warna titik = kategori nilai akhir $y = Xw$ (bobot aktif: {bobot_info['sumber']}). "
        "Panah = loading vector tiap komponen (arah kontribusi Tugas, Kuis, UTS, UAS pada bidang PC1–PC2; panjang diskalakan agar terbaca). "
        "Titik yang berdekatan menunjukkan profil nilai yang mirip."
    )

    st.markdown("**Proyeksi 1D ke PC1 ($z_1 = X_c v_1$)**")
    tampilkan_grafik(plot_proyeksi_1d(skor[:, 0], ids, kategori, float(rasio[0])))
    st.caption(
        f"PC1 merangkum {rasio[0]:.2f}% variansi. Skor PC1 adalah skor komposit berbobot loading PC1 — "
        "berbeda dari nilai akhir $y = Xw$ di Tab 3 yang memakai bobot kebijakan."
    )

    st.markdown("#### Ringkasan Transformasi Linier yang Digunakan")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Transformasi": "Pembobotan R⁴ → R¹",
                    "Rumus": "y = X w",
                    "Dimensi": f"({m} × 4)(4 × 1) = ({m} × 1)",
                    "Interpretasi": "Nilai akhir tiap mahasiswa (Tab 3)",
                },
                {
                    "Transformasi": "Proyeksi PCA R⁴ → R²",
                    "Rumus": "Z = X_c W₂",
                    "Dimensi": f"({m} × 4)(4 × 2) = ({m} × 2)",
                    "Interpretasi": f"Koordinat (PC1, PC2); {kum[1]:.2f}% variansi",
                },
                {
                    "Transformasi": "Proyeksi PCA R⁴ → R¹",
                    "Rumus": "z₁ = X_c v₁",
                    "Dimensi": f"({m} × 4)(4 × 1) = ({m} × 1)",
                    "Interpretasi": f"Skor PC1; {rasio[0]:.2f}% variansi",
                },
            ]
        ),
        hide_index=True,
        width="stretch",
    )


# ============================================================================
# Sidebar & main
# ============================================================================
def render_sidebar() -> None:
    df: pd.DataFrame = st.session_state.df
    with st.sidebar:
        st.markdown("## 🎓 Analisis Performa Akademik")
        st.caption("Proyek 3 Aljabar Linier · Python + Streamlit")
        st.divider()
        st.markdown("#### Ringkasan Data")
        st.markdown(
            f"- **{len(df)} mahasiswa** anonim terdaftar\n"
            "- **4 komponen**: Tugas, Kuis, UTS, UAS\n"
            f"- **Sumber:** {st.session_state.data_source_label}"
        )
        if st.session_state.get("privacy_warning"):
            st.warning(st.session_state.privacy_warning)
        if st.button("Muat ulang dataset bawaan", key="sidebar_reset", width="stretch"):
            df_bawaan = muat_dataset_bawaan()
            terapkan_dataset(df_bawaan, {"warnings": []}, "Dataset bawaan (dataset_nilai_mahasiswa.csv)")
            st.session_state.upload_error = None
            st.session_state.editor_error = None
            st.session_state.upload_success = "Dataset bawaan berhasil dimuat ulang (12 mahasiswa anonim)."
            st.rerun()
        st.divider()
        st.markdown("#### Alur Materi")
        st.markdown(
            "1. **Data & Matriks X** — bentuk $X$, $X^T$, rata-rata vektor satuan, statistik deskriptif\n"
            "2. **SPL, OBE & Determinan** — sistem $Aw=b$, Gauss-Jordan manual, uji bobot\n"
            "3. **Nilai Akhir & Ruang Vektor** — $y=Xw$, kombinasi linier, proyeksi ortogonal\n"
            "4. **Eigen, PCA & Transformasi Linier** — kovarians, $\\det$ 2×2, eigen, scree plot, proyeksi R⁴→R²"
        )
        st.divider()
        st.caption(
            "🔒 **Privasi:** hanya ID anonim (MHS-xx) yang diproses dan ditampilkan. "
            "Jangan pernah mengunggah nama asli atau NIM."
        )


def main() -> None:
    st.set_page_config(
        page_title=JUDUL_APLIKASI,
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_state()
    _suntik_css()
    render_sidebar()

    st.title(JUDUL_APLIKASI)
    st.markdown(
        "**Proyek 3 Aljabar Linier** · Eksplorasi matriks nilai, sistem persamaan linier pembobotan dengan "
        "**OBE manual langkah demi langkah**, ruang vektor $\\mathbb{R}^4$, nilai & vektor eigen, serta PCA — "
        "seluruh perhitungan ditampilkan transparan."
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1 · Data & Matriks X",
            "2 · SPL, OBE & Determinan",
            "3 · Nilai Akhir & Ruang Vektor",
            "4 · Eigen, PCA & Transformasi Linier",
        ]
    )

    with tab1:
        render_tab_data()

    with tab2:
        bobot_info = render_tab_spl()

    df: pd.DataFrame = st.session_state.df
    X = matriks_nilai(df)
    y = X @ np.asarray(bobot_info["w"], dtype=float)
    kategori = kategori_nilai(y)

    with tab3:
        render_tab_nilai_ruang(df, X, bobot_info)

    with tab4:
        render_tab_pca(df, X, y, kategori, bobot_info)

    # Ringkasan bobot aktif di bagian bawah sidebar (memakai hasil perhitungan run ini)
    with st.sidebar:
        st.divider()
        st.markdown("#### Bobot Aktif")
        for nama, nilai in zip(KOMPONEN, bobot_info["w"]):
            st.markdown(f"- **{nama}** ($w_{{{KOMPONEN.index(nama) + 1}}}$): `{float(nilai):.4f}`")
        st.caption(f"Sumber: {bobot_info['sumber']}")


if __name__ == "__main__":
    main()

