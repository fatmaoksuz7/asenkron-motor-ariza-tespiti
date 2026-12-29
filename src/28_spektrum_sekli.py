import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from config import PROJE_DIZINI, SONUC_DIZINI, KANAL_ADLARI, ORNEKLEME_HIZI, DONUS_HZ, MOTOR_HZ, CEKIM

# ---------- 1) Ayarlar ----------
FS = ORNEKLEME_HIZI // CEKIM                 # 5000 Hz, seyreltmeden sonraki hız
KANAL = KANAL_ADLARI.index("dikey_disk")     # kanal sırasını elle yazmak yerine config'ten buluyoruz
FMAX = 100                                   # grafikte 0-100 Hz
ZOR = [1, 7, 8, 9, 10]                       # Tablo 6'daki zor deneyler
TEST_SUTUNU = "test_no"                      # envanter.csv'de deney numarasının sütun adı

islenmis = PROJE_DIZINI / "data" / "processed"
X = np.load(islenmis / "X_5khz.npy", mmap_mode="r")    # (8400, 4, 5000); mmap: diskten parça parça okur
envanter = pd.read_csv(islenmis / "envanter.csv")

print("envanter sütunları:", list(envanter.columns))
assert TEST_SUTUNU in envanter.columns, f"'{TEST_SUTUNU}' yok; yukarıdaki sütunlardan doğru adı TEST_SUTUNU'na yaz"
assert len(envanter) == X.shape[0], "envanter satır sayısı X ile uyuşmuyor"

n, _, uzunluk = X.shape
f = np.fft.rfftfreq(uzunluk, d=1 / FS)       # 0, 1, 2, ... 2500 Hz (çözünürlük 1 Hz)
maske = f <= FMAX


# ---------- 2) Deney başına ortalama spektrum ----------
def deney_spektrumu(idx):
    """idx: o deneye ait satır indeksleri. Tek kanalın ortalama genlik spektrumunu döner."""
    x = np.asarray(X[idx, KANAL, :], dtype=np.float64)   # (420, 5000)
    x = x - x.mean(axis=-1, keepdims=True)               # DC çıkar (08_ozellikler ile aynı)
    S = np.abs(np.fft.rfft(x, axis=-1)) / uzunluk        # |FFT|/N, pencere fonksiyonu yok
    return S.mean(axis=0)[maske]                         # 420 pencerenin ortalaması


S_deney, deney_sinif = {}, {}
for t, grup in envanter.groupby(TEST_SUTUNU):
    S_deney[t] = deney_spektrumu(grup.index.values)
    deney_sinif[t] = grup["sinif"].iloc[0]

siniflar = list(pd.unique(envanter["sinif"]))            # sınıf adları envanterden gelir, elle yazmıyoruz
S_sinif = {c: np.mean([S_deney[t] for t in S_deney if deney_sinif[t] == c], axis=0) for c in siniflar}


def isaretler(ax):
    """fr, 2fr, 3fr ve fm için dikey kesikli çizgiler."""
    ust = ax.get_ylim()[1]
    for frek, etiket in [(DONUS_HZ, "fr"), (2 * DONUS_HZ, "2fr"), (3 * DONUS_HZ, "3fr"), (MOTOR_HZ, "fm")]:
        ax.axvline(frek, color="gray", ls="--", lw=0.8)
        ax.text(frek, ust * 0.97, etiket, ha="center", va="top", fontsize=8, color="gray")


# ---------- 3) Şekil A: sınıf ortalamaları üst üste ----------
fig, ax = plt.subplots(figsize=(8, 4))
for c in siniflar:
    ax.plot(f[maske], S_sinif[c], label=c, lw=1.5)
ax.set_xlabel("Frekans (Hz)")
ax.set_ylabel("Genlik (|FFT|/N)")
ax.set_xlim(0, FMAX)
ax.legend()
isaretler(ax)
fig.tight_layout()
fig.savefig(SONUC_DIZINI / "sekil_spektrum_sinif.png", dpi=300)

# ---------- 4) Şekil B: sınıf başına panel, deney deney ----------
fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
for ax, c in zip(axs.ravel(), siniflar):
    for t in sorted(S_deney):
        if deney_sinif[t] != c:
            continue
        zor = t in ZOR
        ax.plot(f[maske], S_deney[t], lw=2 if zor else 0.8,
                color=None if zor else "lightgray",
                label=f"Test {t}" if zor else None)
    ax.set_title(c)
    ax.set_xlim(0, FMAX)
    ax.legend(fontsize=8)
    isaretler(ax)
for ax in axs[1]:
    ax.set_xlabel("Frekans (Hz)")
for ax in axs[:, 0]:
    ax.set_ylabel("Genlik (|FFT|/N)")
fig.tight_layout()
fig.savefig(SONUC_DIZINI / "sekil_spektrum_deney.png", dpi=300)

# ---------- 5) Deney başına 1X tepe tablosu (rapordaki madde 13) ----------
bant_ara = (f[maske] >= 15) & (f[maske] <= 26)                    # 1X'i aradığımız geniş bant
bant_oz = (f[maske] >= DONUS_HZ - 2) & (f[maske] <= DONUS_HZ + 2)  # özellik çıkarımındaki ±2 Hz penceresi
satirlar = []
for t in sorted(S_deney):
    S = S_deney[t]
    i = np.argmax(S[bant_ara])
    tepe_hz = f[maske][bant_ara][i]
    satirlar.append({
        "Deney": t,
        "Sınıf": deney_sinif[t],
        "1X tepe (Hz)": tepe_hz,
        "1X tepe genliği": S[bant_ara][i],
        "f1x özelliği (±2 Hz)": S[bant_oz].max(),
        "Pencerede mi (19,5-23,5)": bool(DONUS_HZ - 2 <= tepe_hz <= DONUS_HZ + 2),
    })
tablo = pd.DataFrame(satirlar)
print(tablo.round(5).to_string(index=False))
tablo.to_csv(SONUC_DIZINI / "deney_1x_tepe.csv", index=False)

plt.show()