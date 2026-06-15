# =============================================================================
# PREDIKSI TINGKAT KELULUSAN SISWA SMA
# Berdasarkan Nilai UTS, Absensi, dan Jam Les Tambahan
# =============================================================================
# Metode : Regresi Linear Berganda  → Prediksi Nilai Kelulusan
#          Regresi Logistik Berganda → Prediksi Status Lulus/Tidak Lulus
# Sumber  : Dataset sintetik berbasis distribusi realistis SMA Indonesia
# =============================================================================

import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Fix encoding Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                              accuracy_score, confusion_matrix, classification_report,
                              roc_auc_score, roc_curve)
from sklearn.preprocessing import StandardScaler
from tabulate import tabulate

# ─── Tema Warna ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0a0e1a',
    'axes.facecolor':   '#111827',
    'axes.edgecolor':   '#1f2937',
    'axes.labelcolor':  '#e2e8f0',
    'xtick.color':      '#94a3b8',
    'ytick.color':      '#94a3b8',
    'text.color':       '#e2e8f0',
    'grid.color':       '#1f2937',
    'grid.linestyle':   '--',
    'grid.alpha':       0.5,
    'font.family':      'DejaVu Sans',
    'font.size':        10,
    'axes.titlesize':   12,
    'axes.labelsize':   10,
    'legend.facecolor': '#1f2937',
    'legend.edgecolor': '#374151',
})

BLUE   = '#3b82f6'
GREEN  = '#10b981'
ORANGE = '#f59e0b'
RED    = '#ef4444'
PURPLE = '#8b5cf6'
CYAN   = '#06b6d4'
PINK   = '#ec4899'
YELLOW = '#eab308'

OUTPUT_DIR = 'output'
os.makedirs(OUTPUT_DIR, exist_ok=True)

LULUS_THRESHOLD = 70   # Nilai >= 70 dianggap LULUS (KKM SMA Indonesia)

# =============================================================================
# 1. GENERATE DATASET
# =============================================================================

def generate_dataset(n: int = 500) -> str:
    """
    Dataset sintetik realistis siswa SMA Indonesia (N=500).
    Variabel:
      X1 - Nilai UTS       : distribusi normal, mean 72, std 12
      X2 - Absensi         : persentase kehadiran, mean 80%, std 10%
      X3 - Jam Les Tambahan: jam/minggu, mean 4.5, std 2.5
      Y  - Nilai Kelulusan : nilai akhir (kombinasi X1,X2,X3 + noise)
    """
    fname = 'data_siswa_sma.csv'
    # Hapus file lama jika ada agar re-generate
    if os.path.exists(fname):
        os.remove(fname)
    if os.path.exists(fname):
        print(f"  [OK] Dataset sudah ada: {fname}")
        return fname

    print(f"  [*] Membuat dataset sintetik ({n} siswa SMA)...")
    rng = np.random.default_rng(2024)

    # Variabel bebas
    nilai_uts  = np.clip(rng.normal(74, 11, n), 40, 100).round(1)
    absensi    = np.clip(rng.normal(82, 9, n),  50, 100).round(1)
    jam_les    = np.clip(rng.normal(5.0, 2.5, n), 0, 14).round(1)

    # Noise
    noise = rng.normal(0, 4, n)

    # Nilai kelulusan (model linear) — intercept dinaikkan agar mean ~72
    nilai_kelulusan = (
        0.45 * nilai_uts
        + 0.20 * absensi
        + 0.80 * jam_les
        + noise
        + 16.0
    )
    nilai_kelulusan = np.clip(nilai_kelulusan, 40, 100).round(1)

    # Status kelulusan (biner)
    status_lulus = (nilai_kelulusan >= LULUS_THRESHOLD).astype(int)

    df = pd.DataFrame({
        'Nilai_UTS':         nilai_uts,
        'Absensi':           absensi,
        'Jam_Les_Tambahan':  jam_les,
        'Nilai_Kelulusan':   nilai_kelulusan,
        'Status_Lulus':      status_lulus,
    })

    df.to_csv(fname, index=False)
    lulus_pct = status_lulus.mean() * 100
    print(f"  [OK] Dataset dibuat: {fname}")
    print(f"  [OK] Distribusi: {lulus_pct:.1f}% Lulus | {100-lulus_pct:.1f}% Tidak Lulus")
    return fname


# =============================================================================
# 2. LOAD DATA
# =============================================================================

def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)

    # Mapping nama kolom fleksibel (jika pakai data Kaggle lain)
    rename_candidates = {
        'Nilai_UTS':        ['nilai_uts', 'uts', 'midterm', 'mid_term_score',
                             'midterm_score', 'nilai_ujian_tengah'],
        'Absensi':          ['absensi', 'attendance', 'kehadiran',
                             'attendance_rate', 'persentase_kehadiran'],
        'Jam_Les_Tambahan': ['jam_les', 'jam_les_tambahan', 'tutoring_hours',
                             'extra_hours', 'les_tambahan'],
        'Nilai_Kelulusan':  ['nilai_kelulusan', 'final_score', 'nilai_akhir',
                             'graduation_score', 'nilai_kelulusan'],
        'Status_Lulus':     ['status_lulus', 'lulus', 'status', 'passed',
                             'graduation_status'],
    }

    cols_lower = {c.lower().replace(' ', '_'): c for c in df.columns}
    rename_map = {}
    for std, candidates in rename_candidates.items():
        for c in candidates:
            if c in cols_lower and cols_lower[c] != std:
                rename_map[cols_lower[c]] = std
                break

    if rename_map:
        df.rename(columns=rename_map, inplace=True)

    # Generate Status_Lulus jika belum ada
    if 'Status_Lulus' not in df.columns and 'Nilai_Kelulusan' in df.columns:
        df['Status_Lulus'] = (df['Nilai_Kelulusan'] >= LULUS_THRESHOLD).astype(int)

    df.dropna(inplace=True)
    print(f"  [OK] Data loaded: {len(df)} siswa")
    return df


# =============================================================================
# 3. STATISTIK DESKRIPTIF
# =============================================================================

def descriptive_stats(df: pd.DataFrame):
    print("\n" + "="*70)
    print("  STATISTIK DESKRIPTIF")
    print("="*70)

    cols   = ['Nilai_UTS', 'Absensi', 'Jam_Les_Tambahan', 'Nilai_Kelulusan']
    labels = ['Nilai UTS (X1)', 'Absensi % (X2)', 'Jam Les/mgg (X3)', 'Nilai Kelulusan (Y)']

    desc = df[cols].describe().T
    desc['var']  = df[cols].var()
    desc['skew'] = df[cols].skew()
    desc['kurt'] = df[cols].kurtosis()

    tbl = []
    for col, label in zip(cols, labels):
        r = desc.loc[col]
        tbl.append([label,
                    f"{r['count']:.0f}",
                    f"{r['mean']:.2f}",
                    f"{r['std']:.2f}",
                    f"{r['min']:.2f}",
                    f"{r['50%']:.2f}",
                    f"{r['max']:.2f}",
                    f"{r['var']:.2f}",
                    f"{r['skew']:.3f}",
                    f"{r['kurt']:.3f}"])

    print(tabulate(tbl,
                   headers=['Variabel','N','Mean','Std','Min','Median','Max','Var','Skew','Kurt'],
                   tablefmt='rounded_outline'))

    # Distribusi kelulusan
    lulus_n     = df['Status_Lulus'].sum()
    tdk_lulus_n = len(df) - lulus_n
    print(f"\n  Distribusi Status Kelulusan (threshold >= {LULUS_THRESHOLD}):")
    dist_tbl = [
        ['Lulus',       lulus_n,     f"{lulus_n/len(df)*100:.1f}%"],
        ['Tidak Lulus', tdk_lulus_n, f"{tdk_lulus_n/len(df)*100:.1f}%"],
        ['Total',       len(df),     "100.0%"],
    ]
    print(tabulate(dist_tbl, headers=['Status', 'N', 'Persen'], tablefmt='rounded_outline'))


# =============================================================================
# 4. KORELASI
# =============================================================================

def correlation_analysis(df: pd.DataFrame):
    print("\n" + "="*70)
    print("  ANALISIS KORELASI PEARSON")
    print("="*70)

    cols   = ['Nilai_UTS', 'Absensi', 'Jam_Les_Tambahan', 'Nilai_Kelulusan']
    labels = ['Nilai UTS', 'Absensi', 'Jam Les', 'Nilai Kelulusan']
    corr   = df[cols].corr()

    corr_disp = corr.copy()
    corr_disp.index = corr_disp.columns = labels
    print("\n  Matriks Korelasi:")
    print(tabulate(corr_disp.round(4), headers='keys', tablefmt='rounded_outline'))

    print("\n  Korelasi terhadap Nilai Kelulusan (Y):")
    tbl = []
    for col, label in zip(cols[:-1], labels[:-1]):
        r, p = stats.pearsonr(df[col], df['Nilai_Kelulusan'])
        sig  = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'ns'))
        kuat = ('Sangat Kuat' if abs(r) > 0.8 else
                'Kuat'        if abs(r) > 0.6 else
                'Sedang'      if abs(r) > 0.4 else
                'Lemah'       if abs(r) > 0.2 else 'Sangat Lemah')
        tbl.append([label, f"{r:.4f}", f"{p:.4e}", sig, kuat])

    print(tabulate(tbl, headers=['Variabel','r','p-value','Sig.','Kekuatan'],
                   tablefmt='rounded_outline'))
    print("  Ket: *** p<0.001 | ** p<0.01 | * p<0.05 | ns = tidak signifikan")
    return corr


# =============================================================================
# 5. REGRESI LINEAR BERGANDA
# =============================================================================

def linear_regression_analysis(df: pd.DataFrame):
    print("\n" + "="*70)
    print("  REGRESI LINEAR BERGANDA")
    print("  (Prediksi Nilai Kelulusan)")
    print("="*70)

    X = df[['Nilai_UTS', 'Absensi', 'Jam_Les_Tambahan']].values
    y = df['Nilai_Kelulusan'].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test  = model.predict(X_test)

    # Hitung SE dan t-stat
    n, k   = len(X_train), X_train.shape[1]
    dof    = n - k - 1
    Xb     = np.column_stack([np.ones(n), X_train])
    mse    = np.sum((y_train - y_pred_train)**2) / dof
    cov    = mse * np.linalg.inv(Xb.T @ Xb)
    se     = np.sqrt(np.diag(cov))
    coefs  = np.concatenate([[model.intercept_], model.coef_])
    t_vals = coefs / se
    p_vals = [2 * (1 - stats.t.cdf(abs(t), df=dof)) for t in t_vals]

    print("\n  Tabel Koefisien:")
    var_names = ['(Konstanta)', 'Nilai UTS (X1)', 'Absensi (X2)', 'Jam Les (X3)']
    tbl = []
    for name, b, s, t, p in zip(var_names, coefs, se, t_vals, p_vals):
        sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'ns'))
        tbl.append([name, f"{b:.4f}", f"{s:.4f}", f"{t:.4f}", f"{p:.4e}", sig])
    print(tabulate(tbl, headers=['Variabel','B (Koef)','Std Error','t','p-value','Sig.'],
                   tablefmt='rounded_outline'))

    b0, b1, b2, b3 = coefs
    print(f"\n  Persamaan Regresi:")
    print(f"  Y = {b0:.4f} + {b1:.4f}*X1 + {b2:.4f}*X2 + {b3:.4f}*X3")

    print(f"\n  Interpretasi:")
    print(f"  - Setiap kenaikan 1 poin Nilai UTS  -> Nilai Kelulusan naik {b1:.4f} poin")
    print(f"  - Setiap kenaikan 1% Absensi         -> Nilai Kelulusan naik {b2:.4f} poin")
    print(f"  - Setiap tambah 1 jam les/minggu      -> Nilai Kelulusan naik {b3:.4f} poin")

    # Goodness of fit
    r2_tr  = r2_score(y_train, y_pred_train)
    r2_te  = r2_score(y_test,  y_pred_test)
    adj_r2 = 1 - (1 - r2_tr) * (n - 1) / dof
    rmse   = np.sqrt(mean_squared_error(y_test, y_pred_test))
    mae    = mean_absolute_error(y_test, y_pred_test)
    cv_r2  = cross_val_score(model, X, y, cv=5, scoring='r2')

    print("\n  Goodness of Fit:")
    gof = [
        ['R² (Train)',          f"{r2_tr:.4f}",  f"{r2_tr*100:.2f}%"],
        ['R² (Test)',           f"{r2_te:.4f}",  f"{r2_te*100:.2f}%"],
        ['Adjusted R² (Train)', f"{adj_r2:.4f}", f"{adj_r2*100:.2f}%"],
        ['RMSE (Test)',         f"{rmse:.4f}",   "–"],
        ['MAE (Test)',          f"{mae:.4f}",    "–"],
        ['CV R² (5-fold)',      f"{cv_r2.mean():.4f}±{cv_r2.std():.4f}", "–"],
    ]
    print(tabulate(gof, headers=['Metrik','Nilai','Persen'], tablefmt='rounded_outline'))

    # Uji F
    SS_tot = np.sum((y_train - y_train.mean())**2)
    SS_res = np.sum((y_train - y_pred_train)**2)
    SS_reg = SS_tot - SS_res
    F_stat = (SS_reg / k) / (SS_res / dof)
    F_p    = 1 - stats.f.cdf(F_stat, k, dof)
    print(f"\n  Uji F (ANOVA): F = {F_stat:.4f}, p = {F_p:.4e}")
    print(f"  -> Model {'SIGNIFIKAN' if F_p < 0.05 else 'TIDAK SIGNIFIKAN'} (p {'<' if F_p < 0.05 else '>='} 0.05)")

    return model, X_test, y_test, y_pred_test, coefs, r2_tr, r2_te, adj_r2


# =============================================================================
# 6. REGRESI LOGISTIK
# =============================================================================

def logistic_regression_analysis(df: pd.DataFrame):
    print("\n" + "="*70)
    print("  REGRESI LOGISTIK BERGANDA")
    print("  (Prediksi Status Lulus / Tidak Lulus)")
    print("="*70)

    X = df[['Nilai_UTS', 'Absensi', 'Jam_Les_Tambahan']].values
    y = df['Status_Lulus'].values

    # Standarisasi
    scaler  = StandardScaler()
    X_sc    = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_sc, y, test_size=0.2, random_state=42, stratify=y)

    log_model = LogisticRegression(max_iter=1000, random_state=42)
    log_model.fit(X_train, y_train)

    y_pred      = log_model.predict(X_test)
    y_prob      = log_model.predict_proba(X_test)[:, 1]

    # Koefisien
    var_names = ['Nilai UTS (X1)', 'Absensi (X2)', 'Jam Les (X3)']
    coefs_log = log_model.coef_[0]
    odds_ratio = np.exp(coefs_log)

    print("\n  Koefisien Logistik:")
    tbl = []
    for name, b, oddr in zip(var_names, coefs_log, odds_ratio):
        arah = 'Meningkatkan' if b > 0 else 'Menurunkan'
        tbl.append([name, f"{b:.4f}", f"{oddr:.4f}", arah])
    print(tabulate(tbl, headers=['Variabel','Koef (B)','Odds Ratio','Pengaruh'],
                   tablefmt='rounded_outline'))

    print(f"\n  Intercept: {log_model.intercept_[0]:.4f}")

    # Performa model
    acc     = accuracy_score(y_test, y_pred)
    auc     = roc_auc_score(y_test, y_prob)
    cv_acc  = cross_val_score(log_model, X_sc, y,
                               cv=StratifiedKFold(5), scoring='accuracy')
    cv_auc  = cross_val_score(log_model, X_sc, y,
                               cv=StratifiedKFold(5), scoring='roc_auc')

    print("\n  Performa Model Klasifikasi:")
    perf = [
        ['Akurasi (Test)',      f"{acc:.4f}",  f"{acc*100:.2f}%"],
        ['AUC-ROC (Test)',      f"{auc:.4f}",  f"{auc*100:.2f}%"],
        ['CV Akurasi (5-fold)', f"{cv_acc.mean():.4f}±{cv_acc.std():.4f}", "–"],
        ['CV AUC (5-fold)',     f"{cv_auc.mean():.4f}±{cv_auc.std():.4f}", "–"],
    ]
    print(tabulate(perf, headers=['Metrik','Nilai','Persen'], tablefmt='rounded_outline'))

    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred,
                                 target_names=['Tidak Lulus (0)', 'Lulus (1)'],
                                 digits=4))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print("  Confusion Matrix:")
    cm_tbl = [
        ['Aktual Tidak Lulus', f"TN = {tn}", f"FP = {fp}"],
        ['Aktual Lulus',       f"FN = {fn}", f"TP = {tp}"],
    ]
    print(tabulate(cm_tbl, headers=['','Pred: Tidak Lulus','Pred: Lulus'],
                   tablefmt='rounded_outline'))

    # ROC Curve data
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    return log_model, scaler, X_test, y_test, y_pred, y_prob, fpr, tpr, auc, cm


# =============================================================================
# 7. UJI ASUMSI REGRESI LINEAR
# =============================================================================

def assumption_tests(df: pd.DataFrame, X_test, y_test, y_pred_test):
    print("\n" + "="*70)
    print("  UJI ASUMSI KLASIK (Regresi Linear)")
    print("="*70)

    residuals = y_test - y_pred_test

    # Normalitas
    sample = residuals[:5000] if len(residuals) > 5000 else residuals
    sw_stat, sw_p = stats.shapiro(sample)
    ks_stat, ks_p = stats.kstest(residuals, 'norm',
                                  args=(residuals.mean(), residuals.std()))
    print(f"\n  1. Uji Normalitas Residual")
    print(f"     Shapiro-Wilk : W={sw_stat:.4f}, p={sw_p:.4e} "
          f"-> {'Normal (p>0.05)' if sw_p > 0.05 else 'Tidak Normal (p<0.05)'}")
    print(f"     Kolmogorov-S : D={ks_stat:.4f}, p={ks_p:.4e} "
          f"-> {'Normal' if ks_p > 0.05 else 'Tidak Normal'}")

    # Homoskedastisitas
    aux    = LinearRegression().fit(X_test, residuals**2)
    u2_hat = aux.predict(X_test)
    u2     = residuals**2
    bp_r2  = np.sum((u2_hat - u2.mean())**2) / (np.sum((u2 - u2.mean())**2) + 1e-10)
    bp_stat = len(residuals) * bp_r2
    bp_p   = 1 - stats.chi2.cdf(bp_stat, df=X_test.shape[1])
    print(f"\n  2. Uji Homoskedastisitas (Breusch-Pagan)")
    print(f"     LM={bp_stat:.4f}, p={bp_p:.4e} "
          f"-> {'Homoskedastis' if bp_p > 0.05 else 'Heteroskedastis'}")

    # VIF
    X_df = df[['Nilai_UTS', 'Absensi', 'Jam_Les_Tambahan']]
    print(f"\n  3. Uji Multikolinearitas (VIF)")
    vif_tbl = []
    names   = ['Nilai UTS', 'Absensi', 'Jam Les']
    for i, (col, name) in enumerate(zip(X_df.columns, names)):
        others = [c for c in X_df.columns if c != col]
        r2_v   = LinearRegression().fit(X_df[others], X_df[col]).score(X_df[others], X_df[col])
        vif    = 1 / (1 - r2_v) if r2_v < 1 else float('inf')
        ket    = 'OK (VIF<5)' if vif < 5 else 'Sedang (VIF<10)' if vif < 10 else 'Tinggi!'
        vif_tbl.append([name, f"{vif:.4f}", ket])
    print(tabulate(vif_tbl, headers=['Variabel','VIF','Keterangan'], tablefmt='rounded_outline'))

    # Durbin-Watson
    dw = np.sum(np.diff(residuals)**2) / (np.sum(residuals**2) + 1e-10)
    print(f"\n  4. Uji Autokorelasi (Durbin-Watson)")
    print(f"     DW={dw:.4f} -> {'Tidak Ada Autokorelasi (DW~2)' if 1.5 < dw < 2.5 else 'Ada Autokorelasi'}")

    return residuals


# =============================================================================
# 8. VISUALISASI
# =============================================================================

def create_visualizations(df, lin_model, X_test_lin, y_test_lin, y_pred_lin,
                           residuals, corr, coefs, r2_tr, r2_te, adj_r2,
                           log_model, X_test_log, y_test_log, y_pred_log,
                           y_prob, fpr, tpr, auc_val, cm):

    print("\n  [*] Membuat visualisasi...")

    cols   = ['Nilai_UTS', 'Absensi', 'Jam_Les_Tambahan', 'Nilai_Kelulusan']
    colors = [BLUE, GREEN, ORANGE, PURPLE]
    xlabels = ['Nilai UTS', 'Absensi (%)', 'Jam Les/minggu', 'Nilai Kelulusan']

    # ── FIGURE 1: Dashboard Utama ─────────────────────────────────────────
    fig = plt.figure(figsize=(22, 16), facecolor='#0a0e1a')
    gs  = gridspec.GridSpec(4, 4, figure=fig, hspace=0.50, wspace=0.40)

    fig.text(0.5, 0.98,
             'Prediksi Tingkat Kelulusan Siswa SMA',
             ha='center', va='top', fontsize=20, fontweight='bold', color='#f1f5f9')
    fig.text(0.5, 0.955,
             'Berdasarkan Nilai UTS, Absensi, dan Jam Les Tambahan',
             ha='center', va='top', fontsize=13, color='#94a3b8')
    fig.text(0.5, 0.935,
             f'N = {len(df)} Siswa SMA | Threshold Lulus >= {LULUS_THRESHOLD}',
             ha='center', va='top', fontsize=11, color='#64748b')

    # Row 0: Distribusi 4 variabel
    for i, (col, xlabel, color) in enumerate(zip(cols, xlabels, colors)):
        ax = fig.add_subplot(gs[0, i])
        ax.hist(df[col], bins=30, color=color, alpha=0.85, edgecolor='none')
        ax.axvline(df[col].mean(), color='white', ls='--', lw=1.5,
                   label=f'Mean={df[col].mean():.1f}')
        ax.set_title(xlabel, fontsize=10, color=color, pad=5)
        ax.set_ylabel('Frekuensi', fontsize=8)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    # Row 1: Scatter X1,X2,X3 vs Y
    x_vars  = ['Nilai_UTS', 'Absensi', 'Jam_Les_Tambahan']
    x_labs  = ['Nilai UTS', 'Absensi (%)', 'Jam Les/minggu']
    cols3   = [BLUE, GREEN, ORANGE]
    for i, (xv, xl, color) in enumerate(zip(x_vars, x_labs, cols3)):
        ax = fig.add_subplot(gs[1, i])
        lulus_mask = df['Status_Lulus'] == 1
        ax.scatter(df.loc[lulus_mask, xv], df.loc[lulus_mask, 'Nilai_Kelulusan'],
                   color=GREEN, alpha=0.4, s=10, label='Lulus', edgecolors='none')
        ax.scatter(df.loc[~lulus_mask, xv], df.loc[~lulus_mask, 'Nilai_Kelulusan'],
                   color=RED, alpha=0.4, s=10, label='Tdk Lulus', edgecolors='none')
        z  = np.polyfit(df[xv], df['Nilai_Kelulusan'], 1)
        xr = np.linspace(df[xv].min(), df[xv].max(), 200)
        ax.plot(xr, np.polyval(z, xr), color='white', lw=2)
        r, _ = stats.pearsonr(df[xv], df['Nilai_Kelulusan'])
        ax.axhline(LULUS_THRESHOLD, color=YELLOW, ls=':', lw=1.2, alpha=0.7)
        ax.set_title(f'{xl}\n(r = {r:.3f})', fontsize=9, color=color)
        ax.set_xlabel(xl, fontsize=8)
        ax.set_ylabel('Nilai Kelulusan', fontsize=8)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    # Row 1, col 3: Bar koefisien linear
    ax_bar = fig.add_subplot(gs[1, 3])
    var_names_short = ['Nilai UTS', 'Absensi', 'Jam Les']
    bar_cols = [BLUE, GREEN, ORANGE]
    bars = ax_bar.bar(var_names_short, coefs[1:], color=bar_cols, alpha=0.85,
                      edgecolor='none', width=0.5)
    for bar, val in zip(bars, coefs[1:]):
        ax_bar.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.003 * (1 if val >= 0 else -20),
                    f'{val:.4f}', ha='center', va='bottom', fontsize=9, color='white')
    ax_bar.set_title('Koefisien Regresi (B)\nRegresi Linear', fontsize=10, color='#e2e8f0')
    ax_bar.set_ylabel('Nilai B', fontsize=8)
    ax_bar.axhline(0, color='white', lw=0.8, alpha=0.4)
    ax_bar.grid(True, alpha=0.3)

    # Row 2: Actual vs Predicted, Residual, Q-Q, Confusion Matrix
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.scatter(y_test_lin, y_pred_lin, alpha=0.45, s=15, color=PURPLE, edgecolors='none')
    mn = min(y_test_lin.min(), y_pred_lin.min())
    mx = max(y_test_lin.max(), y_pred_lin.max())
    ax5.plot([mn, mx], [mn, mx], 'w--', lw=1.5)
    ax5.set_title(f'Actual vs Predicted\n(R² = {r2_te:.4f})', fontsize=10, color=PURPLE)
    ax5.set_xlabel('Nilai Aktual', fontsize=8)
    ax5.set_ylabel('Nilai Prediksi', fontsize=8)
    ax5.grid(True, alpha=0.3)

    ax6 = fig.add_subplot(gs[2, 1])
    ax6.hist(residuals, bins=30, color=CYAN, alpha=0.8, edgecolor='none', density=True)
    xr2 = np.linspace(residuals.min(), residuals.max(), 200)
    ax6.plot(xr2, stats.norm.pdf(xr2, residuals.mean(), residuals.std()),
             color='white', lw=2)
    ax6.set_title('Distribusi Residual', fontsize=10, color=CYAN)
    ax6.set_xlabel('Residual', fontsize=8)
    ax6.set_ylabel('Densitas', fontsize=8)
    ax6.grid(True, alpha=0.3)

    ax7 = fig.add_subplot(gs[2, 2])
    (osm, osr), (slope, intercept, _) = stats.probplot(residuals)
    ax7.scatter(osm, osr, color=PINK, alpha=0.5, s=10, edgecolors='none')
    xl = np.array([osm[0], osm[-1]])
    ax7.plot(xl, slope*xl + intercept, 'w-', lw=1.5)
    ax7.set_title('Q-Q Plot Residual', fontsize=10, color=PINK)
    ax7.set_xlabel('Kuantil Teoritis', fontsize=8)
    ax7.set_ylabel('Kuantil Sampel', fontsize=8)
    ax7.grid(True, alpha=0.3)

    # Confusion Matrix Heatmap
    ax8 = fig.add_subplot(gs[2, 3])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Tdk Lulus', 'Lulus'],
                yticklabels=['Tdk Lulus', 'Lulus'],
                ax=ax8, linewidths=2, linecolor='#0a0e1a',
                annot_kws={'size': 14, 'weight': 'bold'})
    ax8.set_title('Confusion Matrix\n(Regresi Logistik)', fontsize=10, color=BLUE)
    ax8.set_xlabel('Prediksi', fontsize=8)
    ax8.set_ylabel('Aktual', fontsize=8)

    # Row 3: ROC Curve, Pie, Kontribusi Beta, Summary
    ax9 = fig.add_subplot(gs[3, 0])
    ax9.plot(fpr, tpr, color=BLUE, lw=2.5, label=f'AUC = {auc_val:.4f}')
    ax9.plot([0, 1], [0, 1], 'w--', lw=1, alpha=0.5)
    ax9.fill_between(fpr, tpr, alpha=0.15, color=BLUE)
    ax9.set_title('ROC Curve\n(Regresi Logistik)', fontsize=10, color=BLUE)
    ax9.set_xlabel('False Positive Rate', fontsize=8)
    ax9.set_ylabel('True Positive Rate', fontsize=8)
    ax9.legend(fontsize=9)
    ax9.grid(True, alpha=0.3)

    # Pie chart distribusi kelulusan
    ax10 = fig.add_subplot(gs[3, 1])
    lulus_n = df['Status_Lulus'].sum()
    tdk_n   = len(df) - lulus_n
    wedges, texts, autotexts = ax10.pie(
        [lulus_n, tdk_n],
        labels=[f'Lulus\n({lulus_n})', f'Tidak Lulus\n({tdk_n})'],
        colors=[GREEN, RED], autopct='%1.1f%%', startangle=90,
        wedgeprops={'edgecolor': '#0a0e1a', 'linewidth': 3},
        textprops={'color': '#e2e8f0', 'fontsize': 10})
    for at in autotexts:
        at.set_fontsize(10)
        at.set_fontweight('bold')
    ax10.set_title(f'Distribusi Kelulusan\n(Threshold >= {LULUS_THRESHOLD})',
                   fontsize=10, color='#e2e8f0')

    # Beta terstandarisasi
    ax11 = fig.add_subplot(gs[3, 2])
    scaler2 = StandardScaler()
    X_std2  = scaler2.fit_transform(df[['Nilai_UTS', 'Absensi', 'Jam_Les_Tambahan']])
    y_std2  = (df['Nilai_Kelulusan'] - df['Nilai_Kelulusan'].mean()) / df['Nilai_Kelulusan'].std()
    bm      = LinearRegression(fit_intercept=False)
    bm.fit(X_std2, y_std2)
    betas   = bm.coef_
    var_names3 = ['Nilai UTS', 'Absensi', 'Jam Les']
    bars2 = ax11.bar(var_names3, betas, color=[BLUE, GREEN, ORANGE], alpha=0.85,
                     edgecolor='none', width=0.5)
    for bar, val in zip(bars2, betas):
        ax11.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                  f'β={val:.3f}', ha='center', va='bottom', fontsize=9, color='white', fontweight='bold')
    ax11.set_title('Beta Terstandarisasi\n(Kontribusi Relatif)', fontsize=10, color='#e2e8f0')
    ax11.set_ylabel('Beta (β)', fontsize=8)
    ax11.axhline(0, color='white', lw=0.8, alpha=0.4)
    ax11.grid(True, alpha=0.3)

    # Summary text
    ax12 = fig.add_subplot(gs[3, 3])
    ax12.set_xlim(0, 1); ax12.set_ylim(0, 1)
    ax12.axis('off')
    ax12.text(0.5, 0.95, 'RINGKASAN HASIL', ha='center', va='top',
              fontsize=12, fontweight='bold', color='#f1f5f9')
    metrics_txt = [
        (f"R² Linear = {r2_te:.4f}", PURPLE, 0.78),
        (f"Adj R²    = {adj_r2:.4f}", BLUE,   0.63),
        (f"AUC-ROC   = {auc_val:.4f}", GREEN,  0.48),
        (f"Akurasi   = {accuracy_score(y_test_log, y_pred_log)*100:.2f}%", ORANGE, 0.33),
    ]
    for txt, color, y_pos in metrics_txt:
        ax12.text(0.5, y_pos, txt, ha='center', va='center', fontsize=11,
                  color=color, fontweight='bold', fontfamily='monospace')
    ax12.text(0.5, 0.10, f'Y = {coefs[0]:.3f} + {coefs[1]:.4f}X1\n'
              f'  + {coefs[2]:.4f}X2 + {coefs[3]:.4f}X3',
              ha='center', va='center', fontsize=9, color=CYAN, fontfamily='monospace')

    plt.savefig(f'{OUTPUT_DIR}/01_dashboard_utama.png', dpi=150,
                bbox_inches='tight', facecolor='#0a0e1a')
    plt.close()
    print(f"  [OK] {OUTPUT_DIR}/01_dashboard_utama.png")

    # ── FIGURE 2: Heatmap Korelasi ────────────────────────────────────────
    fig2, ax = plt.subplots(figsize=(9, 7))
    cols4  = ['Nilai_UTS', 'Absensi', 'Jam_Les_Tambahan', 'Nilai_Kelulusan']
    labs4  = ['Nilai UTS', 'Absensi', 'Jam Les', 'Nilai Kelulusan']
    cd     = corr.copy(); cd.index = cd.columns = labs4
    sns.heatmap(cd, annot=True, fmt='.3f',
                cmap=sns.diverging_palette(220, 10, as_cmap=True),
                vmin=-1, vmax=1, center=0, square=True,
                linewidths=2, linecolor='#0a0e1a',
                annot_kws={'size': 13, 'weight': 'bold'},
                ax=ax, cbar_kws={'shrink': 0.8})
    ax.set_title('Matriks Korelasi Pearson\nAntar Variabel Penelitian',
                 fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/02_heatmap_korelasi.png', dpi=150,
                bbox_inches='tight', facecolor='#0a0e1a')
    plt.close()
    print(f"  [OK] {OUTPUT_DIR}/02_heatmap_korelasi.png")

    # ── FIGURE 3: Boxplot by Status Kelulusan ─────────────────────────────
    fig3, axes3 = plt.subplots(1, 3, figsize=(15, 6))
    x_vars3 = ['Nilai_UTS', 'Absensi', 'Jam_Les_Tambahan']
    xlabs3  = ['Nilai UTS', 'Absensi (%)', 'Jam Les/Minggu']
    cols_box = [BLUE, GREEN, ORANGE]
    for i, (xv, xl, color) in enumerate(zip(x_vars3, xlabs3, cols_box)):
        lulus_data  = df.loc[df['Status_Lulus']==1, xv]
        tdk_data    = df.loc[df['Status_Lulus']==0, xv]
        bp = axes3[i].boxplot([tdk_data, lulus_data],
                               labels=['Tidak Lulus', 'Lulus'],
                               patch_artist=True, notch=False,
                               medianprops={'color': 'white', 'linewidth': 2})
        bp['boxes'][0].set_facecolor(RED);   bp['boxes'][0].set_alpha(0.7)
        bp['boxes'][1].set_facecolor(GREEN); bp['boxes'][1].set_alpha(0.7)
        for w in bp['whiskers'] + bp['caps']:
            w.set_color('#94a3b8')
        for flier in bp['fliers']:
            flier.set(marker='o', color=color, alpha=0.5, markersize=4)
        t_stat, t_p = stats.ttest_ind(lulus_data, tdk_data)
        axes3[i].set_title(f'{xl}\n(t={t_stat:.2f}, p={t_p:.4e})', fontsize=11, color=color)
        axes3[i].set_ylabel(xl, fontsize=9)
        axes3[i].grid(True, alpha=0.3)

    fig3.suptitle('Perbandingan Variabel: Lulus vs Tidak Lulus\n(Uji Independent t-test)',
                  fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/03_boxplot_kelulusan.png', dpi=150,
                bbox_inches='tight', facecolor='#0a0e1a')
    plt.close()
    print(f"  [OK] {OUTPUT_DIR}/03_boxplot_kelulusan.png")

    # ── FIGURE 4: Pairplot ────────────────────────────────────────────────
    sample_df = df[['Nilai_UTS','Absensi','Jam_Les_Tambahan',
                    'Nilai_Kelulusan','Status_Lulus']].copy()
    sample_df['Status'] = sample_df['Status_Lulus'].map({1:'Lulus', 0:'Tidak Lulus'})
    g = sns.pairplot(sample_df[['Nilai_UTS','Absensi','Jam_Les_Tambahan',
                                 'Nilai_Kelulusan','Status']],
                     hue='Status', palette={'Lulus': GREEN, 'Tidak Lulus': RED},
                     diag_kind='kde', plot_kws={'alpha': 0.4, 's': 12, 'edgecolors': 'none'},
                     diag_kws={'fill': True, 'alpha': 0.6})
    g.fig.suptitle('Pairplot Antar Variabel\n(Hijau=Lulus, Merah=Tidak Lulus)',
                   y=1.02, fontsize=13, fontweight='bold', color='#e2e8f0')
    g.fig.set_facecolor('#0a0e1a')
    for ax_ in g.axes.flatten():
        ax_.set_facecolor('#111827')
        ax_.grid(True, alpha=0.3, color='#1f2937')
    plt.savefig(f'{OUTPUT_DIR}/04_pairplot.png', dpi=100,
                bbox_inches='tight', facecolor='#0a0e1a')
    plt.close()
    print(f"  [OK] {OUTPUT_DIR}/04_pairplot.png")

    print(f"\n  Semua visualisasi tersimpan di: ./{OUTPUT_DIR}/")


# =============================================================================
# 9. EKSPOR EXCEL
# =============================================================================

def export_excel(df, coefs, r2_tr, r2_te, adj_r2, auc_val,
                 y_test_lin, y_pred_lin, y_test_log, y_pred_log):
    path = f'{OUTPUT_DIR}/hasil_analisis_kelulusan.xlsx'
    try:
        with pd.ExcelWriter(path, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name='Data Siswa', index=False)
            df.describe().round(4).to_excel(writer, sheet_name='Statistik Deskriptif')
            df[['Nilai_UTS','Absensi','Jam_Les_Tambahan','Nilai_Kelulusan']].corr()\
              .round(4).to_excel(writer, sheet_name='Korelasi')
            pd.DataFrame({
                'Y_Aktual': y_test_lin, 'Y_Prediksi': y_pred_lin,
                'Residual': y_test_lin - y_pred_lin
            }).to_excel(writer, sheet_name='Prediksi Linear', index=False)
            pd.DataFrame({
                'Status_Aktual': y_test_log, 'Status_Prediksi': y_pred_log
            }).to_excel(writer, sheet_name='Prediksi Logistik', index=False)
            pd.DataFrame({
                'Metrik': ['Intercept','B_NilaiUTS','B_Absensi','B_JamLes',
                           'R2_Train','R2_Test','Adj_R2','AUC_ROC'],
                'Nilai':  [*coefs, r2_tr, r2_te, adj_r2, auc_val]
            }).to_excel(writer, sheet_name='Ringkasan Model', index=False)
        print(f"  [OK] Excel tersimpan: {path}")
    except Exception as e:
        print(f"  [!] Gagal simpan Excel: {e}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("  PREDIKSI TINGKAT KELULUSAN SISWA SMA")
    print("  Berdasarkan Nilai UTS, Absensi, dan Jam Les Tambahan")
    print("=" * 70)
    print()

    print("[ 1 ] PERSIAPAN DATASET")
    filepath = generate_dataset(n=500)

    print("\n[ 2 ] LOAD DATA")
    df = load_data(filepath)

    print("\n[ 3 ] STATISTIK DESKRIPTIF")
    descriptive_stats(df)

    print("\n[ 4 ] ANALISIS KORELASI")
    corr = correlation_analysis(df)

    print("\n[ 5 ] REGRESI LINEAR BERGANDA")
    (lin_model, X_test_lin, y_test_lin, y_pred_lin,
     coefs, r2_tr, r2_te, adj_r2) = linear_regression_analysis(df)

    print("\n[ 6 ] REGRESI LOGISTIK BERGANDA")
    (log_model, scaler, X_test_log, y_test_log, y_pred_log,
     y_prob, fpr, tpr, auc_val, cm) = logistic_regression_analysis(df)

    print("\n[ 7 ] UJI ASUMSI KLASIK")
    residuals = assumption_tests(df, X_test_lin, y_test_lin, y_pred_lin)

    print("\n[ 8 ] VISUALISASI")
    create_visualizations(
        df, lin_model, X_test_lin, y_test_lin, y_pred_lin,
        residuals, corr, coefs, r2_tr, r2_te, adj_r2,
        log_model, X_test_log, y_test_log, y_pred_log,
        y_prob, fpr, tpr, auc_val, cm
    )

    print("\n[ 9 ] EKSPOR EXCEL")
    export_excel(df, coefs, r2_tr, r2_te, adj_r2, auc_val,
                 y_test_lin, y_pred_lin, y_test_log, y_pred_log)

    b0, b1, b2, b3 = coefs
    acc = accuracy_score(y_test_log, y_pred_log)

    print("\n" + "="*70)
    print("  KESIMPULAN ANALISIS")
    print("="*70)
    print(f"""
  REGRESI LINEAR BERGANDA:
  Persamaan: Y = {b0:.4f} + {b1:.4f}*X1 + {b2:.4f}*X2 + {b3:.4f}*X3

  Interpretasi:
  - Nilai UTS  (X1): setiap naik 1 poin  -> nilai kelulusan naik {b1:.4f} poin
  - Absensi    (X2): setiap naik 1%      -> nilai kelulusan naik {b2:.4f} poin
  - Jam Les    (X3): setiap naik 1 jam   -> nilai kelulusan naik {b3:.4f} poin

  R² = {r2_te:.4f} ({r2_te*100:.2f}% variasi nilai kelulusan dijelaskan model)

  REGRESI LOGISTIK BERGANDA:
  Akurasi Klasifikasi = {acc*100:.2f}%
  AUC-ROC             = {auc_val:.4f}
  -> Kemampuan model membedakan Lulus/Tidak Lulus: {'BAIK' if auc_val > 0.8 else 'CUKUP' if auc_val > 0.7 else 'PERLU PERBAIKAN'}

  Output tersimpan di folder: ./{OUTPUT_DIR}/
""")
    print("=" * 70)


if __name__ == '__main__':
    main()
