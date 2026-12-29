"""21a - Hiz kontrolu: dosya adindaki hiz mi, takometre hizi mi GERCEK donus frekansi?
(Brito'daki 08a_hiz_kontrol.py'nin karsiligi.)

Neden gerekli? 21'de takometre hizi dosya adindan sistematik olarak ~%2.3 farkli cikti. f2x-f4x
tepe aramasi +-2 Hz'lik pencerede yapildigi icin yanlis hiz, ozellikle yuksek hizlarda 2x-4x
tepelerini kacirir (ornek: 60 Hz'de %2.3 hata, 2x'te 2.8 Hz, 4x'te 5.5 Hz). Hakem: ivmeolcer
spektrumunun kendisi. Gercek donus frekansinda (1x) belirgin bir tepe olmali.

Yontem: bir dosyanin 5 penceresi art arda eklenerek kesintisiz 5 sn (0.2 Hz cozunurluk)
elde edilir, 6 kanalin Hann pencereli spektrumlari toplanir, 1x civarindaki en buyuk tepe
(parabolik enterpolasyonla) bulunur ve iki hizla karsilastirilir.
Dislananlar: 25 Hz alti (cozunurluk yetmez), 60 Hz sebeke gurultusunun band icinde oldugu
dosyalar, tepesi belirgin olmayanlar.
"""
import numpy as np
import pandas as pd

from config_mfd import CEKIM_MFD, MFD_ISLENMIS, ORNEKLEME_HIZI

FS = ORNEKLEME_HIZI // CEKIM_MFD
X = np.load(MFD_ISLENMIS / "X_5khz_mfd.npy", mmap_mode="r")
meta = pd.read_csv(MFD_ISLENMIS / "pencere_mfd.csv")

satirlar = []
for dosya, g in meta.groupby("dosya", sort=False):
    g = g.sort_values("pencere_no")
    sig = np.concatenate([np.asarray(X[i], dtype=np.float64) for i in g.index], axis=-1)   # (6, N)
    sig = sig - sig.mean(axis=-1, keepdims=True)
    N = sig.shape[-1]
    spek = np.abs(np.fft.rfft(sig * np.hanning(N), axis=-1)).sum(axis=0)
    fr = np.fft.rfftfreq(N, 1 / FS)
    f_tak, f_dos = g["hiz_takometre"].iloc[0], g["hiz_dosya_adi"].iloc[0]
    alt, ust = 0.93 * min(f_tak, f_dos), 1.07 * max(f_tak, f_dos)
    maske = (fr >= alt) & (fr <= ust)
    idx = np.flatnonzero(maske)
    k = idx[np.argmax(spek[maske])]
    d = 0.0
    if 0 < k < len(spek) - 1:
        a, b, c = np.log(spek[k - 1] + 1e-12), np.log(spek[k] + 1e-12), np.log(spek[k + 1] + 1e-12)
        d = 0.5 * (a - c) / (a - 2 * b + c)
    f_pik = (k + d) * (fr[1] - fr[0])
    satirlar.append({"dosya": dosya, "sinif": g["sinif"].iloc[0], "alt_sinif": g["alt_sinif"].iloc[0],
                     "f_takometre": f_tak, "f_dosya": f_dos, "f_pik": f_pik,
                     "oran_takometre": f_pik / f_tak, "oran_dosya": f_pik / f_dos,
                     "belirginlik": spek[k] / np.median(spek[maske]),
                     "sebeke_riski": (alt <= 61) and (ust >= 59)})
r = pd.DataFrame(satirlar)
r.to_csv(MFD_ISLENMIS / "hiz_kontrol_mfd.csv", index=False)

print(f"Takometre / dosya adi orani (medyan): {np.median(r['f_takometre'] / r['f_dosya']):.4f}  "
      f"(1.0000 olsaydi hizlar ayni olurdu)")
gecerli = (r["f_takometre"] >= 25) & (~r["sebeke_riski"]) & (r["belirginlik"] >= 10)
print(f"\nKarsilastirmada kullanilan dosya: {int(gecerli.sum())} / {len(r)}")
print("(oran = spektrumdaki gercek 1x tepesi / hiz;  1.000'e yakin olan hiz DOGRUDUR)\n")
ozet = r[gecerli].groupby("sinif").agg(dosya=("f_pik", "size"),
                                       oran_takometre=("oran_takometre", "median"),
                                       oran_dosya=("oran_dosya", "median"))
print(ozet.round(4).to_string())

sap_tak = (r.loc[gecerli, "oran_takometre"] - 1).abs()
sap_dos = (r.loc[gecerli, "oran_dosya"] - 1).abs()
print(f"\nMedyan mutlak sapma: takometre %{100 * sap_tak.median():.2f}  |  dosya adi %{100 * sap_dos.median():.2f}")
print(f"Takometrenin daha yakin oldugu dosya orani: %{100 * (sap_tak < sap_dos).mean():.0f}")
oneri = "takometre" if sap_tak.median() < sap_dos.median() else "dosya"
print(f"\nONERI: config_mfd.py icinde  HIZ_KAYNAGI = \"{oneri}\"   (sonra 22 ve 23'u yeniden calistir)")
print("Kaydedildi: hiz_kontrol_mfd.csv")