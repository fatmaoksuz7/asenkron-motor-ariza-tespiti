"""21 - MAFAULDA hazirlik: csv oku -> takometreden donus hizi -> 50 kHz'den 5 kHz'e -> 1 sn pencere.

Brito'daki 07_hazirla.py'nin karsiligi. Girdi: envanter_mfd.csv (20 numarali script).
Cikti (data/processed_mfd/):
  X_5khz_mfd.npy    (pencere, 6 kanal, 5000 ornek) float32   <- Brito'daki X_5khz.npy gibi
  pencere_mfd.csv   her pencerenin dosyasi, sinifi, siddeti, donus hizi

Kapsam: normal, imbalance, horizontal- ve vertical-misalignment. Rulman arizalari yok.
Sinif eslemesi (Brito ile ayni mantik): imbalance -> dengesizlik,
horizontal + vertical misalignment -> eksen_kaciklik (iki tur BIRLESTIRILDI).
Sure: 880 csv okunacak, birkac on dakika surebilir.
"""
import time

import numpy as np
import pandas as pd
from scipy.signal import decimate

from config_mfd import (CEKIM_MFD, KANAL_SUTUNLARI, MFD_HAM, MFD_ISLENMIS, ORNEKLEME_HIZI,
                        PENCERE_ORNEK, TAKOMETRE_SUTUNU)

SINIF_ESLEME = {"normal": "normal", "imbalance": "dengesizlik",
                "horizontal-misalignment": "eksen_kaciklik",
                "vertical-misalignment": "eksen_kaciklik"}
BOLENLER = (5, 2)                    # toplam 10: 50 kHz -> 10 kHz -> 5 kHz (iki asamali, kararli)
assert int(np.prod(BOLENLER)) == CEKIM_MFD
TAKOMETRE_TOLERANS = 0.02            # takometre hizi dosya adindan %2'den fazla sapiyorsa isaretle

env = pd.read_csv(MFD_ISLENMIS / "envanter_mfd.csv")
env = env[env["sinif"].isin(SINIF_ESLEME)].reset_index(drop=True)
print(f"Islenecek dosya: {len(env)}", flush=True)


def takometre_hizi(t, fs):
    """Takometre kanalindan donus frekansi (Hz). Devir basina bir darbe olan sinyalde
    yukselen kenarlari bulur, ardisik kenarlar arasi sureden frekansi hesaplar.
    Esik: taban (medyan) ile darbe tepesi (%99.9) arasinin ortasi."""
    esik = 0.5 * (np.median(t) + np.percentile(t, 99.9))
    kenar = np.flatnonzero((t[:-1] < esik) & (t[1:] >= esik)) + 1
    if len(kenar) < 3:
        return np.nan
    p0 = np.median(np.diff(kenar))
    secilen = [kenar[0]]
    for i in kenar[1:]:                       # cok yakin ikinci kenarlari (gurultu) ele
        if i - secilen[-1] >= 0.5 * p0:
            secilen.append(i)
    if len(secilen) < 3:
        return np.nan
    return fs / np.median(np.diff(secilen))


parcalar, satirlar = [], []
uzunluk_farkli, t0 = 0, time.time()
for i, r in env.iterrows():
    x = pd.read_csv(MFD_HAM / r["yol"], header=None, dtype=np.float32).to_numpy()
    if x.shape[0] != 250000:
        uzunluk_farkli += 1

    hiz_tak = takometre_hizi(x[:, TAKOMETRE_SUTUNU].astype(np.float64), ORNEKLEME_HIZI)
    hiz_dosya = r["hiz_dosya_adi"]
    uyumlu = bool(np.isfinite(hiz_tak) and abs(hiz_tak - hiz_dosya) / hiz_dosya <= TAKOMETRE_TOLERANS)
    donus = hiz_tak if uyumlu else hiz_dosya     # takometre guvenilirse onu, degilse dosya adini kullan

    ivme = x[:, KANAL_SUTUNLARI].astype(np.float64)
    for q in BOLENLER:                           # alcak geciren filtreli azaltma (aliasing onlenir)
        ivme = decimate(ivme, q, axis=0, zero_phase=True)

    n_w = ivme.shape[0] // PENCERE_ORNEK
    w = ivme[:n_w * PENCERE_ORNEK].reshape(n_w, PENCERE_ORNEK, len(KANAL_SUTUNLARI))
    parcalar.append(np.ascontiguousarray(w.transpose(0, 2, 1), dtype=np.float32))
    for p in range(n_w):
        satirlar.append({"dosya": r["yol"], "pencere_no": p, "sinif": SINIF_ESLEME[r["sinif"]],
                         "alt_sinif": r["sinif"], "siddet": r["siddet"],
                         "hiz_dosya_adi": hiz_dosya, "hiz_takometre": hiz_tak,
                         "takometre_uyumlu": uyumlu, "donus_hz": donus})
    if (i + 1) % 50 == 0 or i + 1 == len(env):
        print(f"  {i + 1}/{len(env)} dosya | gecen sure {time.time() - t0:.0f} sn", flush=True)

X = np.concatenate(parcalar, axis=0)
meta = pd.DataFrame(satirlar)
assert len(meta) == X.shape[0]
np.save(MFD_ISLENMIS / "X_5khz_mfd.npy", X)
meta.to_csv(MFD_ISLENMIS / "pencere_mfd.csv", index=False)

print(f"\nX_5khz_mfd.npy: {X.shape} {X.dtype}   (kayit x kanal x ornek)")
print("Sinif basina pencere sayisi:")
print(meta.groupby("sinif").size().to_string())
print(f"\n250000 ornek olmayan dosya: {uzunluk_farkli}")
fark = (meta["hiz_takometre"] - meta["hiz_dosya_adi"]).abs() / meta["hiz_dosya_adi"]
dosya_bazli = meta.drop_duplicates("dosya")
print(f"Takometre hizi dosya adindan %2'den fazla sapan dosya: "
      f"{int((~dosya_bazli['takometre_uyumlu']).sum())} / {len(dosya_bazli)}")
print(f"Medyan goreli fark: %{100 * fark.median():.3f}  |  en buyuk: %{100 * fark.max():.2f}")
print("Takometre sutunu dogruysa fark cok kucuk (%0.1 mertebesi) cikmali.")