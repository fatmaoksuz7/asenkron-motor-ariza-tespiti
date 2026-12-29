"""27 - Brito ek analizler (geri bildirime yanit). Dort soruya cevap verir:

 1) Deney tablosu: hangi test numarasi hangi sinif, hangi katta TEST edildi
 2) Deney bazinda dogruluk: 20 deney x (RF, SVM, CNN) yan yana
 3) RF'in rastgele tohum degiskenligi (5 tohum)
 4) RF ozellik onemi (grup ve kanal bazinda) + ozellik grubu CIKARMA deneyi (RF ve SVM)
 5) RF + CNN olasilik ortalamasi (esit agirlik, onceden belirlenmis; ayarlanmadi)

Egitim ayarlari 09_baseline.py ile AYNI, foldlar ayni. Kontrol: RF 0.877 +- 0.160, SVM 0.849 +- 0.152.
CNN icin 16_cnn_dort_kanal.py'nin kaydettigi results/cnn_tahminler.npz gerekir.
Sure: RF 300 agacla ~60 egitim, birkac dakika - on dakika.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import PROJE_DIZINI, SONUC_DIZINI

KULLANILAN = ["normal", "dengesizlik", "gevseklik", "eksen_kaciklik"]
FOLD_SAYISI = 5
GRUPLAR = {"zaman": ["rms", "kurtosis", "carpiklik", "crest"],
           "harmonik": ["f1x", "f2x", "f3x", "f4x"],
           "bant": ["bant_100_500", "bant_500_1000", "bant_1000_2500"],
           "motor_mili": ["m1x", "m2x"]}
SONUC_DIZINI.mkdir(exist_ok=True)

# ---- Veri: 09_baseline.py ile ayni ---------------------------------------------------
islenmis = PROJE_DIZINI / "data" / "processed"
tablo = pd.read_csv(islenmis / "envanter_fold.csv")
ozellik = pd.read_csv(islenmis / "ozellikler.csv")
assert len(tablo) == len(ozellik)
maske = tablo["sinif"].isin(KULLANILAN).to_numpy()
X = ozellik.to_numpy()[maske]
adlar = list(ozellik.columns)
y = tablo.loc[maske, "sinif"].to_numpy()
test_no = tablo.loc[maske, "test_no"].to_numpy()
roller = [tablo.loc[maske, f"fold{k}"].to_numpy() for k in range(FOLD_SAYISI)]
n = len(y)
ozellik_grubu = np.array([next(g for g, l in GRUPLAR.items() if c.split("__")[1] in l) for c in adlar])
kanal_adi = np.array([c.split("__")[0] for c in adlar])


def rf(tohum=0):
    return lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                          random_state=tohum, n_jobs=-1)


def svm():
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, class_weight="balanced"))


def cv(kur, Xm, proba=False, sakla=False):
    """Deney bazli 5-fold. Dondurur: kat dogrulugu, kat makro-F1, OOF tahmin, (olasilik), (modeller)."""
    tahmin = np.empty(n, dtype=object)
    olas = np.zeros((n, len(KULLANILAN))) if proba else None
    acc, f1, modeller = [], [], []
    for k in range(FOLD_SAYISI):
        e = np.isin(roller[k], ["egitim", "dogrulama"])
        t = roller[k] == "test"
        m = kur()
        m.fit(Xm[e], y[e])
        tahmin[t] = m.predict(Xm[t])
        if proba:
            sut = [list(m.classes_).index(c) for c in KULLANILAN]
            olas[t] = m.predict_proba(Xm[t])[:, sut]
        acc.append(accuracy_score(y[t], tahmin[t]))
        f1.append(f1_score(y[t], tahmin[t], average="macro"))
        if sakla:
            modeller.append(m)
    return np.array(acc), np.array(f1), tahmin, olas, modeller


def ozet(a):
    return f"{a.mean():.3f} +- {a.std():.3f}"      # std: populasyon (ddof=0), 5 kat


# ---- 1) Deney tablosu -----------------------------------------------------------------
satirlar = []
for tn in sorted(set(test_no)):
    m = test_no == tn
    kat = [k for k in range(FOLD_SAYISI) if (roller[k][m] == "test").all()]
    assert len(kat) == 1, f"Test {tn} tam bir katta test olmali"
    satirlar.append({"test_no": int(tn), "sinif": y[m][0], "test_edildigi_kat": kat[0],
                     "kayit": int(m.sum())})
deney = pd.DataFrame(satirlar)
print("=== 1) Deney tablosu ===")
print(deney.to_string(index=False))
deney.to_csv(SONUC_DIZINI / "ek_deney_tablosu.csv", index=False)

# ---- Temel modeller (RF tohum 0, SVM) ------------------------------------------------------
acc_rf, f1_rf, tah_rf, olas_rf, modeller_rf = cv(rf(0), X, proba=True, sakla=True)
acc_svm, f1_svm, tah_svm, _, _ = cv(svm, X)
print(f"\nKontrol: RF {ozet(acc_rf)} (0.877 +- 0.160 olmali) | SVM {ozet(acc_svm)} (0.849 +- 0.152 olmali)")

# ---- 2) Deney bazinda dogruluk (RF, SVM, CNN) ------------------------------------------------
cnn = np.load(SONUC_DIZINI / "cnn_tahminler.npz")
cnn_sinif = [str(s) for s in cnn["siniflar"]]
assert np.array_equal(np.array([cnn_sinif[i] for i in cnn["etiket"]]), y), "CNN etiketleri uyusmuyor"
assert np.array_equal(cnn["test_no"], test_no), "CNN satir sirasi uyusmuyor"
cnn_tahmin_tohum = np.array(cnn_sinif)[cnn["olasilik"].argmax(axis=2)]          # (tohum, n)
d = pd.DataFrame({"test_no": test_no, "RF": tah_rf == y, "SVM": tah_svm == y,
                  "CNN": (cnn_tahmin_tohum == y[None]).mean(axis=0)})
dd = d.groupby("test_no").mean().round(2).reset_index()
dd = deney[["test_no", "sinif", "test_edildigi_kat"]].merge(dd, on="test_no")
print("\n=== 2) Deney bazinda dogruluk ===")
print(dd.to_string(index=False))
dd.to_csv(SONUC_DIZINI / "ek_deney_dogruluk.csv", index=False)

# ---- 3) RF tohum degiskenligi --------------------------------------------------------------------
print("\n=== 3) RF: 5 tohum ===")
tohum_satir = []
for t in range(5):
    a, f, _, _, _ = cv(rf(t), X)
    tohum_satir.append({"tohum": t, "dogruluk": round(a.mean(), 4), "makro_f1": round(f.mean(), 4)})
    print(f"tohum {t}: dogruluk {ozet(a)} | makro-F1 {ozet(f)}")
ts = pd.DataFrame(tohum_satir)
print(f"Tohumlar arasi: dogruluk {ts['dogruluk'].mean():.3f} +- {ts['dogruluk'].std(ddof=0):.4f} "
      f"(en kucuk {ts['dogruluk'].min():.3f}, en buyuk {ts['dogruluk'].max():.3f}); "
      f"makro-F1 {ts['makro_f1'].mean():.3f} +- {ts['makro_f1'].std(ddof=0):.4f}")
ts.to_csv(SONUC_DIZINI / "ek_rf_tohum.csv", index=False)

# ---- 4) Ozellik onemi ve grup cikarma -----------------------------------------------------------
imp = np.mean([m.feature_importances_ for m in modeller_rf], axis=0)
tum = pd.DataFrame({"ozellik": adlar, "grup": ozellik_grubu, "kanal": kanal_adi, "onem": imp})
print("\n=== 4a) RF ozellik onemi (ortalama azalan safsizlik; korele ozelliklerde yanilticidir) ===")
print("Ozellik grubuna gore toplam onem:")
print(tum.groupby("grup")["onem"].sum().sort_values(ascending=False).round(3).to_string())
print("Kanala gore toplam onem:")
print(tum.groupby("kanal")["onem"].sum().sort_values(ascending=False).round(3).to_string())
print("En onemli 10 ozellik:")
print(tum.sort_values("onem", ascending=False).head(10).round(4).to_string(index=False))
tum.sort_values("onem", ascending=False).to_csv(SONUC_DIZINI / "ek_ozellik_onemi.csv", index=False)

print("\n=== 4b) Ozellik grubu cikarma (ayni foldlar, ayni ayarlar) ===")
abl = []
for ad, cikar in [("tum 52 ozellik", None), ("- zaman alani", "zaman"), ("- harmonikler", "harmonik"),
                  ("- bant enerjileri", "bant"), ("- motor mili (m1x,m2x)", "motor_mili")]:
    sec = np.ones(len(adlar), dtype=bool) if cikar is None else ozellik_grubu != cikar
    for mad, kur in (("RF", rf(0)), ("SVM", svm)):
        a, f, _, _, _ = cv(kur, X[:, sec])
        abl.append({"ozellik_kumesi": ad, "ozellik_sayisi": int(sec.sum()), "model": mad,
                    "dogruluk": ozet(a), "makro_f1": ozet(f)})
abl = pd.DataFrame(abl)
print(abl.to_string(index=False))
abl.to_csv(SONUC_DIZINI / "ek_ablation.csv", index=False)

# ---- 5) RF + CNN olasilik ortalamasi ---------------------------------------------------------------
sut = [cnn_sinif.index(c) for c in KULLANILAN]
p_cnn = cnn["olasilik"].mean(axis=0)[:, sut].astype(np.float64)       # 3 tohumun ortalamasi
etiketler = np.array(KULLANILAN)
sonuc = []
for ad, p in (("RF", olas_rf), ("CNN (3 tohum olasilik ort.)", p_cnn), ("RF + CNN (0.5 / 0.5)", 0.5 * olas_rf + 0.5 * p_cnn)):
    tah = etiketler[p.argmax(axis=1)]
    a = [accuracy_score(y[roller[k] == "test"], tah[roller[k] == "test"]) for k in range(FOLD_SAYISI)]
    f = [f1_score(y[roller[k] == "test"], tah[roller[k] == "test"], average="macro") for k in range(FOLD_SAYISI)]
    sonuc.append({"yontem": ad, "dogruluk": ozet(np.array(a)), "makro_f1": ozet(np.array(f))})
sonuc = pd.DataFrame(sonuc)
print("\n=== 5) RF + CNN birlestirme (agirlik onceden 0.5 / 0.5, ayarlanmadi) ===")
print(sonuc.to_string(index=False))
print("Not: CNN satiri 3 tohumun olasiliklarini ortaladigi icin ana tablodaki 0.838'den farkli olabilir.")
sonuc.to_csv(SONUC_DIZINI / "ek_birlestirme.csv", index=False)
print("\nKaydedildi (results/): ek_deney_tablosu, ek_deney_dogruluk, ek_rf_tohum, ek_ozellik_onemi, "
      "ek_ablation, ek_birlestirme (.csv)")