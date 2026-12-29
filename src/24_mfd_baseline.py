"""24 - MAFAULDA baseline: RF ve SVM, grup bazli 5-fold. Brito'daki 09_baseline.py'nin karsiligi.

Iki ozellik kumesi, ONCEDEN belirlenmis ve ikisi de raporlanacak (hangisi iyi diye secilmeyecek):
  v66    : 66 ozellik (Brito ile ayni ozellik mantigi)
  v66hiz : 66 ozellik + donus_hz (takometreden olculen hiz ek ozellik)
Neden ikincisi? MAFAULDA'da hiz 12-62 Hz arasinda degisiyor ve titresim genligi hizla artiyor;
model hizi bilmeden ayni genligin "normal mi, ariza mi" oldugunu ayiramayabilir. Takometre
gercek sistemde de olculebildigi icin hiz bilgisi kullanmak adil bir girdidir.

Siniflar dengesiz (normal sadece 245 pencere), bu yuzden DOGRULUK TEK BASINA YANILTICIDIR:
ana olcutler makro-F1, dengeli dogruluk ve sinif bazli duyarliliktir.
Egitim ayarlari 09_baseline.py ile ayni (RF: 300 agac, SVM: RBF, C=1, ikisi de class_weight=balanced).
Her pencerenin skoru da kaydedilir (RF: olasilik, SVM: karar fonksiyonu) -> ROC icin.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config_mfd import FOLD_CSV, HIZ_KAYNAGI, MFD_ISLENMIS, PROTOKOL, SONUC_AKTIF as MFD_SONUC

SINIFLAR = ["normal", "dengesizlik", "eksen_kaciklik"]
FOLD_SAYISI = 5
MFD_SONUC.mkdir(parents=True, exist_ok=True)

# ---- Veri ve hizalama kontrolleri -------------------------------------------
print(f"PROTOKOL: {PROTOKOL}  (fold dosyasi: {FOLD_CSV}, sonuclar: {MFD_SONUC})\n")
meta = pd.read_csv(MFD_ISLENMIS / FOLD_CSV)
pencere = pd.read_csv(MFD_ISLENMIS / "pencere_mfd.csv")
ozellik = pd.read_csv(MFD_ISLENMIS / "ozellikler_mfd.csv")
assert len(meta) == len(ozellik) == len(pencere), "satir sayilari uyusmuyor"
assert (meta["dosya"].to_numpy() == pencere["dosya"].to_numpy()).all() and \
       (meta["pencere_no"].to_numpy() == pencere["pencere_no"].to_numpy()).all(), \
       "fold dosyasi ile ozellik dosyasinin satir sirasi farkli"
hiz_sutunu = {"takometre": "hiz_takometre", "dosya": "hiz_dosya_adi"}[HIZ_KAYNAGI]
donus = pencere[hiz_sutunu].to_numpy()
assert np.allclose(donus, meta["donus_hz"].to_numpy()), \
    "23'teki hiz kaynagi ile config_mfd.HIZ_KAYNAGI farkli: 22 ve 23'u ayni ayarla yeniden calistir"

X = ozellik.to_numpy()
y_ad = meta["sinif"].to_numpy()
y = np.array([SINIFLAR.index(s) for s in y_ad])
n = len(y)
roller = [meta[f"fold{k}"].to_numpy() for k in range(FOLD_SAYISI)]
VARYANTLAR = {"v66": ("66 ozellik", X),
              "v66hiz": ("66 ozellik + donus_hz", np.column_stack([X, donus]))}

MODELLER = {
    "RF": lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                         random_state=0, n_jobs=-1),
    "SVM": lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, class_weight="balanced")),
}
SKOR = {"RF": lambda m, Z: m.predict_proba(Z), "SVM": lambda m, Z: m.decision_function(Z)}

en_sik = np.bincount(y).max() / n
print(f"Referans: her pencereye en sik sinifi (eksen_kaciklik) deseydik dogruluk {en_sik:.3f}, "
      f"makro-F1 {f1_score(y, np.full(n, np.bincount(y).argmax()), average='macro', zero_division=0):.3f}\n")

ozet, kat_satirlari, sinif_satirlari, grup_satirlari, kayit = [], [], [], [], {}
for vk, (vad, XV) in VARYANTLAR.items():
    for mk, kur in MODELLER.items():
        tahmin = np.full(n, -1)
        skor = np.zeros((n, len(SINIFLAR)))
        acc, bal, f1 = [], [], []
        for k in range(FOLD_SAYISI):
            egitim = roller[k] == "egitim"
            sinav = roller[k] == "test"
            model = kur()
            model.fit(XV[egitim], y_ad[egitim])                      # 09 gibi metin etiketle egit
            sutun = [list(model.classes_).index(c) for c in SINIFLAR]  # sutunlari SINIFLAR sirasina cevir
            tahmin[sinav] = [SINIFLAR.index(c) for c in model.predict(XV[sinav])]
            skor[sinav] = SKOR[mk](model, XV[sinav])[:, sutun]
            acc.append(accuracy_score(y[sinav], tahmin[sinav]))
            bal.append(balanced_accuracy_score(y[sinav], tahmin[sinav]))
            f1.append(f1_score(y[sinav], tahmin[sinav], average="macro", labels=range(3), zero_division=0))
            duy = [np.mean(tahmin[sinav][y[sinav] == c] == c) for c in range(3)]
            kat_satirlari.append({"varyant": vad, "model": mk, "kat": k,
                                  "dogruluk": acc[-1], "dengeli_dogruluk": bal[-1], "makro_f1": f1[-1],
                                  **{f"duyarlilik_{SINIFLAR[c]}": duy[c] for c in range(3)}})
        assert (tahmin >= 0).all(), "her pencere tam bir katta test olmali"

        cm = confusion_matrix(y, tahmin, labels=range(3))
        kes, duy, f1s = cm.diagonal() / cm.sum(axis=0), cm.diagonal() / cm.sum(axis=1), None
        f1s = 2 * kes * duy / (kes + duy)
        print(f"=== {mk} | {vad} ===")
        print("Kat basina dogruluk      :", np.round(acc, 3))
        print(f"Dogruluk                 : {np.mean(acc):.3f} +- {np.std(acc):.3f}")
        print(f"Dengeli dogruluk         : {np.mean(bal):.3f} +- {np.std(bal):.3f}")
        print(f"Makro-F1                 : {np.mean(f1):.3f} +- {np.std(f1):.3f}")
        print(pd.DataFrame(cm, index=SINIFLAR, columns=SINIFLAR))
        print("Sinif bazinda (birlestirilmis): kesinlik", np.round(kes, 3), "duyarlilik", np.round(duy, 3),
              "F1", np.round(f1s, 3))

        dogru = pd.DataFrame({"grup": meta["grup"], "dogru": tahmin == y})
        gt = dogru.groupby("grup")["dogru"].mean().sort_values()
        print("En zor 5 grup (dogruluk):", ", ".join(f"{g}: {v:.2f}" for g, v in gt.head(5).items()), "\n")
        for g, v in gt.items():
            grup_satirlari.append({"varyant": vad, "model": mk, "grup": g, "dogruluk": round(v, 3)})
        ozet.append({"varyant": vad, "model": mk,
                     "dogruluk": f"{np.mean(acc):.3f} +- {np.std(acc):.3f}",
                     "dengeli_dogruluk": f"{np.mean(bal):.3f} +- {np.std(bal):.3f}",
                     "makro_f1": f"{np.mean(f1):.3f} +- {np.std(f1):.3f}"})
        for c in range(3):
            sinif_satirlari.append({"varyant": vad, "model": mk, "sinif": SINIFLAR[c],
                                    "kesinlik": round(kes[c], 3), "duyarlilik": round(duy[c], 3),
                                    "f1": round(f1s[c], 3), "destek": int(cm[c].sum())})
        kayit[f"{vk}__{mk}__tahmin"] = tahmin
        kayit[f"{vk}__{mk}__skor"] = skor

ozet = pd.DataFrame(ozet)
print("=== OZET (kat ortalamasi +- kat std) ===")
print(ozet.to_string(index=False))
ozet.to_csv(MFD_SONUC / "mfd_baseline_ozet.csv", index=False)
pd.DataFrame(kat_satirlari).round(3).to_csv(MFD_SONUC / "mfd_baseline_kat.csv", index=False)
pd.DataFrame(sinif_satirlari).to_csv(MFD_SONUC / "mfd_baseline_sinif.csv", index=False)
pd.DataFrame(grup_satirlari).to_csv(MFD_SONUC / "mfd_baseline_grup.csv", index=False)
np.savez_compressed(MFD_SONUC / "mfd_baseline_tahminler.npz", y=y, siniflar=np.array(SINIFLAR), **kayit)
print("\nKaydedildi (results/mafaulda/): mfd_baseline_ozet/kat/sinif/grup.csv, mfd_baseline_tahminler.npz")