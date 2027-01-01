"""
visualization.py
================
Grafik Matplotlib untuk "Aplikasi Analisis Performa Akademik Mahasiswa".

Semua fungsi di sini murni membuat dan mengembalikan objek matplotlib.figure.Figure
(tidak memanggil API Streamlit), sehingga mudah diuji dan dipakai ulang:
- profil nilai mahasiswa (batang & radar),
- peringkat dan distribusi nilai akhir (transformasi R^4 -> R^1),
- scree plot (rasio variansi terjelaskan & kumulatif),
- scatter plot PCA 2D dengan label ID, kategori nilai akhir, dan loading vector,
- proyeksi 1D ke PC1.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.patches import Patch

from linalg_core import KOMPONEN, URUTAN_KATEGORI

# ---------------------------------------------------------------------------
# Palet warna & gaya
# ---------------------------------------------------------------------------
WARNA_KOMPONEN = {
    "Tugas": "#4C72B0",
    "Kuis": "#DD8452",
    "UTS": "#55A868",
    "UAS": "#C44E52",
}
WARNA_KATEGORI = {
    URUTAN_KATEGORI[0]: "#2E7D32",  # A - hijau
    URUTAN_KATEGORI[1]: "#1565C0",  # B - biru
    URUTAN_KATEGORI[2]: "#EF6C00",  # C - oranye
    URUTAN_KATEGORI[3]: "#C62828",  # D - merah
}
WARNA_SERI = ["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD", "#8C564B"]

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "axes.titlesize": 11,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.edgecolor": "#BBBBBB",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "DejaVu Sans",
    }
)


def _warna_seri(warna, n: int) -> list[str]:
    if warna is None:
        return [WARNA_SERI[i % len(WARNA_SERI)] for i in range(n)]
    return list(warna)[:n]


# ---------------------------------------------------------------------------
# Profil nilai: batang & radar
# ---------------------------------------------------------------------------
def plot_profil_batang(
    labels,
    vektor_list,
    nama_seri,
    warna=None,
    judul: str = "Profil Nilai per Komponen",
    ylabel: str = "Nilai",
):
    """Grafik batang berkelompok: beberapa vektor (profil) pada tiap komponen."""
    nilai = np.asarray(vektor_list, dtype=float)
    if nilai.ndim == 1:
        nilai = nilai[None, :]
    n_seri, n_komp = nilai.shape
    fig, ax = plt.subplots(figsize=(7.4, 4.4), constrained_layout=True)
    x = np.arange(n_komp)
    lebar = 0.8 / max(n_seri, 1)
    warna_seri = _warna_seri(warna, n_seri)

    for s in range(n_seri):
        offset = (s - (n_seri - 1) / 2.0) * lebar
        ax.bar(
            x + offset,
            nilai[s],
            width=lebar * 0.92,
            color=warna_seri[s],
            edgecolor="white",
            linewidth=0.7,
            label=str(nama_seri[s]),
            zorder=2,
        )

    ax.axhline(0.0, color="#666666", linewidth=0.8, zorder=1)
    ax.set_xticks(x, list(labels))
    ax.set_xlabel("Komponen penilaian")
    ax.set_ylabel(ylabel)
    ax.set_title(judul, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    ymin = min(0.0, float(nilai.min()))
    ymax = max(100.0, float(nilai.max()))
    rentang = max(ymax - ymin, 1.0)
    ax.set_ylim(ymin - (0.12 * rentang if ymin < 0 else 0.0), ymax + 0.14 * rentang)

    if n_seri > 1:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            ncol=min(n_seri, 4),
            frameon=False,
        )
    return fig


def plot_profil_radar(
    labels,
    vektor_list,
    nama_seri,
    warna=None,
    judul: str = "Profil Nilai per Komponen (Radar)",
):
    """Grafik radar (polar) untuk profil nilai 4 komponen (skala 0–100)."""
    nilai = np.asarray(vektor_list, dtype=float)
    if nilai.ndim == 1:
        nilai = nilai[None, :]
    n_seri, n_komp = nilai.shape
    fig = plt.figure(figsize=(6.0, 5.4), constrained_layout=True)
    ax = fig.add_subplot(111, polar=True)
    sudut = np.linspace(0.0, 2.0 * np.pi, n_komp, endpoint=False)
    sudut_tutup = np.concatenate([sudut, sudut[:1]])
    warna_seri = _warna_seri(warna, n_seri)

    for s in range(n_seri):
        values = np.concatenate([nilai[s], nilai[s][:1]])
        ax.plot(sudut_tutup, values, color=warna_seri[s], linewidth=1.9, label=str(nama_seri[s]), zorder=3)
        ax.fill(sudut_tutup, values, color=warna_seri[s], alpha=0.08, zorder=2)

    ax.set_theta_offset(np.pi / 2.0)
    ax.set_theta_direction(-1)
    ax.set_xticks(sudut, list(labels))
    ax.tick_params(axis="x", pad=9, labelsize=9.5)
    maks = max(100.0, float(nilai.max()))
    ax.set_ylim(0.0, maks * 1.05)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20", "40", "60", "80", "100"], fontsize=7, color="#777777")
    ax.grid(alpha=0.35)
    ax.set_title(judul, fontweight="bold", pad=24)

    if n_seri > 1:
        ax.legend(loc="upper right", bbox_to_anchor=(1.32, 1.13), frameon=False)
    return fig


# ---------------------------------------------------------------------------
# Transformasi R^4 -> R^1: peringkat & distribusi nilai akhir
# ---------------------------------------------------------------------------
def plot_peringkat(y, ids, kategori, judul: str = "Peringkat Nilai Akhir y = Xw"):
    """Bar chart horizontal peringkat nilai akhir, diwarnai kategori nilai."""
    y = np.asarray(y, dtype=float)
    urutan = np.argsort(y, kind="mergesort")  # ascending -> tertinggi di atas
    y_urut = y[urutan]
    ids_urut = [str(ids[i]) for i in urutan]
    kat_urut = [str(kategori[i]) for i in urutan]
    warna = [WARNA_KATEGORI.get(k, "#888888") for k in kat_urut]

    tinggi = max(4.0, 0.36 * len(y) + 1.5)
    fig, ax = plt.subplots(figsize=(7.0, tinggi), constrained_layout=True)
    posisi = np.arange(len(y_urut))
    ax.barh(posisi, y_urut, color=warna, edgecolor="white", height=0.72, zorder=2)
    ax.set_yticks(posisi, ids_urut)
    for p, v in zip(posisi, y_urut):
        ax.text(v + 0.6, p, f"{v:.2f}", va="center", ha="left", fontsize=8, color="#333333", zorder=3)
    ax.set_xlim(0.0, max(105.0, float(y_urut.max()) * 1.12 + 2.0))
    ax.set_xlabel("Nilai akhir y")
    ax.set_title(judul, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)

    hadir = [k for k in URUTAN_KATEGORI if k in set(kat_urut)]
    handles = [Patch(facecolor=WARNA_KATEGORI[k], label=k) for k in hadir]
    if handles:
        ax.legend(
            handles=handles, loc="lower right", frameon=True, framealpha=0.92,
            fontsize=7.8, title="Kategori", title_fontsize=7.8,
        )
    return fig


def plot_distribusi_nilai(
    y,
    judul: str = "Distribusi Nilai Akhir Mahasiswa",
    warna: str = "#4C72B0",
):
    """Histogram nilai akhir dengan garis mean dan median."""
    y = np.asarray(y, dtype=float)
    lo = max(0.0, np.floor((float(y.min()) - 2.5) / 5.0) * 5.0)
    hi = min(100.0, np.ceil((float(y.max()) + 2.5) / 5.0) * 5.0)
    if hi - lo < 10.0:
        hi = min(100.0, lo + 10.0)
        lo = max(0.0, hi - 10.0)
    batas = np.arange(lo, hi + 2.5, 5.0)

    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    ax.hist(y, bins=batas, color=warna, edgecolor="white", linewidth=1.0, alpha=0.92, zorder=2)
    rata, median = float(y.mean()), float(np.median(y))
    ax.axvline(rata, color="#C62828", linewidth=1.8, linestyle="--", label=f"Mean = {rata:.2f}", zorder=3)
    ax.axvline(median, color="#2E7D32", linewidth=1.8, linestyle=":", label=f"Median = {median:.2f}", zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_xlabel("Nilai akhir y")
    ax.set_ylabel("Jumlah mahasiswa")
    ax.set_title(judul, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.legend(frameon=False, loc="upper left")
    return fig


# ---------------------------------------------------------------------------
# Scree plot & PCA
# ---------------------------------------------------------------------------
def plot_scree(rasio, kumulatif, judul: str = "Scree Plot — Rasio Variansi Terjelaskan"):
    """Bar rasio variansi tiap PC + garis kumulatif pada sumbu kanan."""
    rasio = np.asarray(rasio, dtype=float)
    kum = np.asarray(kumulatif, dtype=float)
    x = np.arange(1, len(rasio) + 1)
    fig, ax = plt.subplots(figsize=(7.6, 4.3), constrained_layout=True)

    ax.bar(x, rasio, width=0.56, color="#4C72B0", label="Rasio variansi per PC (%)", zorder=2)
    puncak = max(float(rasio.max()) if rasio.size else 0.0, 1.0)
    for xi, r in zip(x, rasio):
        if r > 0.25 * puncak:
            # Label di dalam batang (putih) agar tidak bertabrakan dengan label kumulatif
            ax.text(xi, r - 0.05 * puncak, f"{r:.2f}%", ha="center", va="top",
                    fontsize=8.5, fontweight="bold", color="white", zorder=3)
        else:
            ax.text(xi, r + 0.02 * puncak, f"{r:.2f}%", ha="center", va="bottom",
                    fontsize=8.5, fontweight="bold", color="#1F3B5C")
    ax.set_xticks(x, [f"PC{i}" for i in x])
    ax.set_xlabel("Komponen utama")
    ax.set_ylabel("Rasio variansi terjelaskan (%)")
    ax.set_ylim(0.0, puncak * 1.22 if puncak > 10 else 10.0)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    ax2 = ax.twinx()
    ax2.plot(x, kum, color="#C62828", marker="o", linewidth=1.8, markersize=5.5, label="Kumulatif (%)", zorder=4)
    for xi, k in zip(x, kum):
        ax2.annotate(f"{k:.2f}%", (xi, k), textcoords="offset points", xytext=(0, 9),
                     ha="center", fontsize=8, color="#C62828", fontweight="bold")
    ax2.set_ylim(0.0, 110.0)
    ax2.set_ylabel("Kumulatif (%)")
    ax2.axhline(100.0, color="#999999", linewidth=0.8, linestyle="--")
    ax2.spines["top"].set_visible(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", frameon=True, framealpha=0.92, fontsize=8.2)
    ax.set_title(judul, fontweight="bold")
    return fig


def plot_pca_scatter(
    skor,
    ids,
    kategori,
    eigvec,
    eigval,
    rasio,
    judul: str = "Proyeksi PCA 2D: R⁴ → R² (PC1 vs PC2)",
):
    """
    Scatter plot skor (PC1, PC2) berlabel ID, berwarna kategori nilai akhir,
    dengan panah loading vector tiap komponen asli.
    """
    skor = np.asarray(skor, dtype=float)
    eigvec = np.asarray(eigvec, dtype=float)
    eigval = np.asarray(eigval, dtype=float)
    rasio = np.asarray(rasio, dtype=float)
    pc1, pc2 = skor[:, 0], skor[:, 1]
    kategori = [str(k) for k in kategori]

    fig, ax = plt.subplots(figsize=(8.4, 6.4), constrained_layout=True)

    for kat in URUTAN_KATEGORI:
        mask = np.array([k == kat for k in kategori], dtype=bool)
        if mask.any():
            ax.scatter(
                pc1[mask], pc2[mask], s=74, color=WARNA_KATEGORI[kat],
                edgecolor="white", linewidth=1.2, label=kat, zorder=3, alpha=0.96,
            )
    for xi, yi, idn in zip(pc1, pc2, ids):
        ax.annotate(
            str(idn), (xi, yi), xytext=(5, 4), textcoords="offset points",
            fontsize=8, color="#222222", zorder=5,
        )

    # Loading vector = eigenvector * sqrt(eigenvalue) (satuan skor), diskalakan agar terbaca
    loadings = eigvec[:, :2] * np.sqrt(np.maximum(eigval[:2], 0.0))
    extent = max(float(np.abs(pc1).max()), float(np.abs(pc2).max()), 1e-9)
    panjang = np.linalg.norm(loadings, axis=1)
    maks = float(panjang.max()) if panjang.size else 0.0
    faktor = 0.85 * extent / maks if maks > 1e-12 else 0.0
    panah = loadings * faktor

    xs = [pc1, np.zeros(1)]
    ys = [pc2, np.zeros(1)]
    for k, nama in enumerate(KOMPONEN[: loadings.shape[0]]):
        dx, dy = float(panah[k, 0]), float(panah[k, 1])
        if abs(dx) + abs(dy) < 1e-12:
            continue
        ax.annotate(
            "", xy=(dx, dy), xytext=(0.0, 0.0),
            arrowprops=dict(
                arrowstyle="-|>", color=WARNA_KOMPONEN[nama], linewidth=2.0,
                mutation_scale=13, shrinkA=0, shrinkB=0,
            ),
            zorder=4,
        )
        ax.text(
            dx * 1.17, dy * 1.17, nama, color=WARNA_KOMPONEN[nama],
            fontsize=9.5, fontweight="bold", ha="center", va="center", zorder=6,
        )
        xs.append(np.array([dx, 0.0]))
        ys.append(np.array([dy, 0.0]))

    semua_x = np.concatenate(xs)
    semua_y = np.concatenate(ys)
    pad_x = 0.18 * max(float(semua_x.max() - semua_x.min()), 1.0)
    pad_y = 0.18 * max(float(semua_y.max() - semua_y.min()), 1.0)
    ax.set_xlim(float(semua_x.min()) - pad_x, float(semua_x.max()) + pad_x)
    ax.set_ylim(float(semua_y.min()) - pad_y, float(semua_y.max()) + pad_y)

    ax.axhline(0.0, color="#888888", linewidth=0.8, alpha=0.65, zorder=1)
    ax.axvline(0.0, color="#888888", linewidth=0.8, alpha=0.65, zorder=1)
    ax.set_xlabel(f"PC1 ({rasio[0]:.2f}% variansi)")
    ax.set_ylabel(f"PC2 ({rasio[1]:.2f}% variansi)")
    ax.set_title(judul, fontweight="bold")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(
        loc="best", frameon=True, framealpha=0.92, fontsize=8,
        title="Kategori nilai akhir", title_fontsize=8,
    )
    return fig


def plot_proyeksi_1d(
    skor_pc1,
    ids,
    kategori,
    persen: float,
    judul: str = "Proyeksi 1D ke PC1",
):
    """Lollipop horizontal skor PC1 tiap mahasiswa, diwarnai kategori nilai akhir."""
    nilai = np.asarray(skor_pc1, dtype=float)
    urutan = np.argsort(nilai, kind="mergesort")
    tinggi = max(4.0, 0.34 * len(nilai) + 1.5)
    fig, ax = plt.subplots(figsize=(7.2, tinggi), constrained_layout=True)
    for baris, idx in enumerate(urutan):
        warna = WARNA_KATEGORI.get(str(kategori[idx]), "#888888")
        ax.hlines(baris, 0.0, nilai[idx], color=warna, linewidth=2.0, alpha=0.75, zorder=2)
        ax.scatter(nilai[idx], baris, color=warna, s=48, edgecolor="white", linewidth=0.8, zorder=3)
    ax.axvline(0.0, color="#555555", linewidth=0.9, zorder=1)
    ax.set_yticks(np.arange(len(nilai)), [str(ids[i]) for i in urutan])
    ax.set_ylim(-0.8, len(nilai) - 0.2)
    ax.set_xlabel(f"Skor PC1 ({persen:.2f}% variansi terjelaskan)")
    ax.set_title(judul, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    return fig
