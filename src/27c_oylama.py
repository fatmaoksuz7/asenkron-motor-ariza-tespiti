"""27c - Cogunluk oylamasi: tek bir 1 sn'lik kayit yerine ayni deneyden K kayit birlikte karar verirse
dogruluk nasil degisir? (RF, SVM, CNN; ayni foldlar, ayni egitimler)

Her deneyin kayitlari K'lik gruplara bolunur (artik kayitlar atilir), her grupta en cok tahmin edilen
sinif (cogunluk) grubun karari olur; ayni deney icindeki gruplarin dogruluk ortalamasi alinir.
K = 1 ana sonuclarla AYNI cikmali (RF 0.877, SVM 0.849). K = 420 tum deneyin tek karari.

Iki bolme: (a) tablodaki SATIR SIRASI (dosya sirasi zaman sirasiysa ardisik kayitlar),
(b) KARISIK sira (zamandan bagimsiz). Ikisi benziyorsa sira onemli degildir.
Beklenti: oylama, kayitlarinin >%50'si dogru olan deneyleri duzeltir; sistematik yanlis deneyleri
(Test 9, 10) DUZELTMEZ, hatta tamamen yanlis yapabilir.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import PROJE_DIZINI, SONUC_DIZINI

KULLANILAN = ["normal", "dengesizlik", "gevseklik", "eksen_kaciklik"]
FOLD_SAYISI = 5
KLER = [1, 5, 10, 20, 60, 420]            # K kayit ~ K saniye (kayitlar ardisiksa)

islenmis = PROJE_DIZINI / "data" / "processed"
tablo = pd.read_csv(islenmis / "envanter_fold.csv")
ozellik = pd.read_csv(islenmis / "ozellikler.csv")
assert len(tablo) == len(ozellik)
maske = tablo["sinif"].isin(KULLANILAN).to_numpy()
X = ozellik.to_numpy()[maske]
y = tablo.loc[maske, "sinif"].to_numpy()
test_no = tablo.loc[maske, "test_no"].to_numpy()
roller = [tablo.loc[maske, f"fold{k}"].to_numpy() for k in range(FOLD_SAYISI)]
n = len(y)
kat_of = {tn: [k for k in range(FOLD_SAYISI) if (roller[k][test_no == tn] == "test").all()][0]
          for tn in sorted(set(test_no))}


def oof(kur):
    tahmin = np.empty(n, dtype=object)
    for k in range(FOLD_SAYISI):
        e = np.isin(roller[k], ["egitim", "dogrulama"])
        t = roller[k] == "test"
        m = kur()
        m.fit(X[e], y[e])
        tahmin[t] = m.predict(X[t])
    return tahmin


tahminler = {
    "RF": oof(lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                             random_state=0, n_jobs=-1))[None],
    "SVM": oof(lambda: make_pipeline(StandardScaler(),
                                     SVC(kernel="rbf", C=1.0, class_weight="balanced")))[None],
}
cnn = np.load(SONUC_DIZINI / "cnn_tahminler.npz")
cnn_sinif = [str(s) for s in cnn["siniflar"]]
assert np.array_equal(cnn["test_no"], test_no)
tahminler["CNN"] = np.array(cnn_sinif)[cnn["olasilik"].argmax(axis=2)]      # (tohum, n)


def cogunluk(dizi):
    deger, say = np.unique(dizi, return_counts=True)
    return deger[say.argmax()]                                              # esitlikte alfabetik ilk


def oylama_dogrulugu(tahmin, K, karisik, rastgele):
    """Kat basina oylama dogrulugu (tohumlar ortalanir) -> 5 degerli dizi."""
    kat_dogru = {k: [] for k in range(FOLD_SAYISI)}
    for tn in sorted(set(test_no)):
        idx = np.flatnonzero(test_no == tn)
        if karisik:
            idx = rastgele.permutation(idx)
        for g in range(len(idx) // K):
            grup = idx[g * K:(g + 1) * K]
            kat_dogru[kat_of[tn]].append(np.mean([cogunluk(t[grup]) == y[grup][0] for t in tahmin]))
    return np.array([np.mean(kat_dogru[k]) for k in range(FOLD_SAYISI)])


en_kisa = min((test_no == tn).sum() for tn in set(test_no))
satirlar = []
for K in [k for k in KLER if k <= en_kisa]:        # deneyden uzun grup olamaz
    satir = {"K_kayit": K}
    for ad, tah in tahminler.items():
        for karisik, et in ((False, "sira"), (True, "karisik")):
            a = oylama_dogrulugu(tah, K, karisik, np.random.default_rng(0))
            satir[f"{ad}_{et}"] = f"{a.mean():.3f} +- {a.std():.3f}"
    satirlar.append(satir)
sonuc = pd.DataFrame(satirlar)
print("=== Cogunluk oylamasi: dogruluk (kat ort. +- std). K=1 ana sonuclarla ayni olmali "
      "(RF 0.877, SVM 0.849, CNN 0.838) ===")
print(sonuc.to_string(index=False))
print("\n'sira': tablodaki satir sirasiyla ardisik K kayit | 'karisik': ayni deneyden rastgele K kayit")

# Deney duzeyinde: tum deneyin tek karari (K = 420) hangi deneylerde dogru?
print("\n=== Deney duzeyinde tek karar (tum 420 kayit uzerinden cogunluk) ===")
satirlar = []
for tn in sorted(set(test_no)):
    idx = np.flatnonzero(test_no == tn)
    satir = {"test_no": int(tn), "sinif": y[idx][0]}
    for ad, tah in tahminler.items():
        karar = [cogunluk(t[idx]) for t in tah]
        satir[ad] = karar[0] if len(set(karar)) == 1 else "/".join(sorted(set(karar)))
    satirlar.append(satir)
d = pd.DataFrame(satirlar)
for ad in tahminler:
    d[f"{ad}_dogru"] = d[ad] == d["sinif"]
print(d[["test_no", "sinif", "RF", "SVM", "CNN"]].to_string(index=False))
print("Deney duzeyinde dogru karar sayisi (20 uzerinden): " +
      ", ".join(f"{ad} {int(d[f'{ad}_dogru'].sum())}" for ad in tahminler))
sonuc.to_csv(SONUC_DIZINI / "ek_oylama.csv", index=False)
d.to_csv(SONUC_DIZINI / "ek_oylama_deney_karari.csv", index=False)
print("\nKaydedildi: results/ek_oylama.csv, ek_oylama_deney_karari.csv")