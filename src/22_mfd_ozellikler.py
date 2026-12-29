"""22 - MAFAULDA ozellikleri: Brito'daki 08_ozellikler.py ile AYNI ozellikler, iki farkla:
  1) f1x..f4x tepe aramasi sabit 21.5 Hz yerine HER PENCERENIN kendi donus hizina gore yapilir
     (MAFAULDA'da hiz dosyadan dosyaya 12-62 Hz arasinda degisiyor).
  2) m1x ve m2x (motor mili) YOK: bu duzenekte kayis-kasnak orani tanimli degil; dogrudan bagli
     olsalar da f1x/f2x ile ayni bilgiyi tasirlardi.
Kanal basina 11 ozellik x 6 ivmeolcer = 66 ozellik.
"""
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from config_mfd import CEKIM_MFD, HIZ_KAYNAGI, KANAL_ADLARI_MFD, MFD_ISLENMIS, ORNEKLEME_HIZI

FS = ORNEKLEME_HIZI // CEKIM_MFD

X = np.load(MFD_ISLENMIS / "X_5khz_mfd.npy", mmap_mode="r")
meta = pd.read_csv(MFD_ISLENMIS / "pencere_mfd.csv")
n, kanal_sayisi, uzunluk = X.shape
assert len(meta) == n and kanal_sayisi == len(KANAL_ADLARI_MFD)
frekans = np.fft.rfftfreq(uzunluk, d=1 / FS)                 # 1 Hz cozunurluk (5000 ornek, 5 kHz)
HIZ_SUTUNU = {"takometre": "hiz_takometre", "dosya": "hiz_dosya_adi"}[HIZ_KAYNAGI]
donus_hz = meta[HIZ_SUTUNU].to_numpy()
assert np.isfinite(donus_hz).all(), "donus hizi eksik: HIZ_KAYNAGI = \"dosya\" dene"
print(f"Donus hizi kaynagi: {HIZ_KAYNAGI}", flush=True)


def tepe_genligi(spektrum, donus, katsayi):
    """Her pencere icin katsayi x kendi donus frekansi etrafinda +-2 Hz'de spektrumun en buyuk genligi."""
    cikti = np.empty(spektrum.shape[:2])
    for i, f in enumerate(donus):
        merkez = katsayi * f
        maske = (frekans >= merkez - 2) & (frekans <= merkez + 2)
        assert maske.any(), f"{katsayi}x = {merkez:.1f} Hz spektrum disinda"
        cikti[i] = spektrum[i][:, maske].max(axis=-1)
    return cikti


def bant_genligi(spektrum, alt, ust):
    maske = (frekans >= alt) & (frekans < ust)
    return np.sqrt((spektrum[..., maske] ** 2).mean(axis=-1))


OZELLIK_ADLARI = ["rms", "kurtosis", "carpiklik", "crest",
                  "f1x", "f2x", "f3x", "f4x",
                  "bant_100_500", "bant_500_1000", "bant_1000_2500"]

parcalar = []
for bas in range(0, n, 500):
    x = np.asarray(X[bas:bas + 500], dtype=np.float64)
    x = x - x.mean(axis=-1, keepdims=True)                   # pencere basina DC cikar (08 ile ayni)

    rms = np.sqrt((x ** 2).mean(axis=-1))
    kurt = kurtosis(x, axis=-1)
    carp = skew(x, axis=-1)
    crest = np.abs(x).max(axis=-1) / rms

    spektrum = np.abs(np.fft.rfft(x, axis=-1)) / uzunluk     # pencereleme fonksiyonu yok (08 ile ayni)
    d = donus_hz[bas:bas + 500]
    tepeler = [tepe_genligi(spektrum, d, k) for k in (1, 2, 3, 4)]
    bantlar = [bant_genligi(spektrum, 100, 500), bant_genligi(spektrum, 500, 1000),
               bant_genligi(spektrum, 1000, 2500)]
    parcalar.append(np.stack([rms, kurt, carp, crest] + tepeler + bantlar, axis=-1))

F = np.concatenate(parcalar, axis=0)                         # (n, 6, 11)
sutunlar = [f"{k}__{o}" for k in KANAL_ADLARI_MFD for o in OZELLIK_ADLARI]
ozellikler = pd.DataFrame(F.reshape(n, -1), columns=sutunlar)
assert np.isfinite(ozellikler.to_numpy()).all(), "NaN/inf var"
ozellikler.to_csv(MFD_ISLENMIS / "ozellikler_mfd.csv", index=False)
print("Bitti:", ozellikler.shape, "(66 beklenir)")

# Kontrol: sinif ortalamalari. Hiz dosyalar arasinda degistigi icin mutlak genlikler hiza da baglidir.
kontrol = ozellikler[[f"{k}__{o}" for k in ("und_radyal", "ovr_radyal") for o in ("rms", "f1x", "f2x", "f3x")]].copy()
kontrol["sinif"] = meta["sinif"].to_numpy()
print("\nSinif ortalamalari (3 sinif; iki radyal kanal, rms ve f1x-f3x):")
print(kontrol.groupby("sinif").mean().round(5).T.to_string())