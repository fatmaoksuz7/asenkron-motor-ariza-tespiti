"""17 - Degerlendirme: karmasiklik matrisi, siniflandirma olcutleri (dogruluk, kesinlik,
duyarlilik, F1) ve ROC egrileri. RF, SVM ve CNN icin AYNI foldlarda, AYNI egitim deneyleriyle.

Calistirma sirasi:
  1) 16_cnn_dort_kanal.py   -> results/cnn_tahminler.npz   (CNN sinif olasiliklari)
  2) 17_degerlendirme.py    -> results/ altina PNG ve CSV'ler

Neden RF ve SVM burada yeniden egitiliyor? ROC egrisi icin sadece tahmin edilen etiket degil,
her sinifin SKORU gerekir (RF: olasilik, SVM: karar fonksiyonu). 09_baseline.py yalnizca
etiketleri tutuyordu. Egitim ayarlari 09 ile birebir ayni; sonuc 0.877 / 0.849 cikmali.
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")          # pencere acmadan dosyaya cizer
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, auc, f1_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import PROJE_DIZINI, SONUC_DIZINI

# ---- Ayarlar ---------------------------------------------------------------
KULLANILAN = ["normal", "dengesizlik", "gevseklik", "eksen_kaciklik"]   # 09 ile ayni sira
ETIKET_TR = ["Normal", "Dengesizlik", "Gevşeklik", "Eksen kaçıklığı"]   # grafik yazilari
FOLD_SAYISI = 5
SINIF_SAYISI = len(KULLANILAN)
GOSTERIM = {"RF": "Rastgele orman", "SVM": "SVM", "CNN": "CNN (4 kanal)"}

# ---- Veri: 09_baseline.py ile ayni yukleme ----------------------------------
islenmis = PROJE_DIZINI / "data" / "processed"
tablo = pd.read_csv(islenmis / "envanter_fold.csv")
ozellik = pd.read_csv(islenmis / "ozellikler.csv")
assert len(tablo) == len(ozellik)

maske = tablo["sinif"].isin(KULLANILAN).to_numpy()
X = ozellik.to_numpy()[maske]
y_ad = tablo.loc[maske, "sinif"].to_numpy()
test_no = tablo.loc[maske, "test_no"].to_numpy()
roller = [tablo.loc[maske, f"fold{k}"].to_numpy() for k in range(FOLD_SAYISI)]
y = np.array([KULLANILAN.index(s) for s in y_ad])        # metin sinif -> 0..3 (KULLANILAN sirasi)
n = len(y)

# ---- 1) RF ve SVM: her pencere TEST kumesindeyken tahmin + skor topla -------
MODELLER = {
    "RF": lambda: RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=0, n_jobs=-1),
    "SVM": lambda: make_pipeline(
        StandardScaler(), SVC(kernel="rbf", C=1.0, class_weight="balanced")),
}
# RF: sinif olasiligi. SVM: karar fonksiyonu (olasilik degil ama ROC sadece SIRALAMAYA bakar)
SKOR = {"RF": lambda m, Z: m.predict_proba(Z),
        "SVM": lambda m, Z: m.decision_function(Z)}

tahminler, skorlar = {}, {}            # kisa ad -> (tohum, n) ve (tohum, n, 4)
for kisa, kur in MODELLER.items():
    tahmin = np.zeros(n, dtype=int)
    skor = np.zeros((n, SINIF_SAYISI))
    kapsam = np.zeros(n, dtype=int)
    for k in range(FOLD_SAYISI):
        egitim = np.isin(roller[k], ["egitim", "dogrulama"])
        sinav = roller[k] == "test"
        model = kur()
        model.fit(X[egitim], y_ad[egitim])               # 09 gibi metin etiketle egit
        # sklearn siniflari alfabetik siralar; sutunlari KULLANILAN sirasina cevir
        sutun = [list(model.classes_).index(c) for c in KULLANILAN]
        tahmin[sinav] = [KULLANILAN.index(c) for c in model.predict(X[sinav])]
        skor[sinav] = SKOR[kisa](model, X[sinav])[:, sutun]
        kapsam[sinav] += 1
    assert (kapsam == 1).all(), "her pencere tam bir katta test olmali"
    tahminler[kisa] = tahmin[None]
    skorlar[kisa] = skor[None]
    print(f"{kisa} bitti", flush=True)

# ---- 2) CNN: 16'nin kaydettigi olasiliklar -----------------------------------
cnn = np.load(SONUC_DIZINI / "cnn_tahminler.npz")
cnn_sinif = [str(s) for s in cnn["siniflar"]]
# hizalama kontrolu: CNN ile bu script ayni pencereye ayni etiketi vermeli
assert np.array_equal(np.array([cnn_sinif[i] for i in cnn["etiket"]]), y_ad), \
    "CNN dosyasindaki etiketler bu scriptteki sirayla uyusmuyor"
assert np.array_equal(cnn["test_no"], test_no)
sutun = [cnn_sinif.index(c) for c in KULLANILAN]
cnn_skor = cnn["olasilik"][:, :, sutun].astype(np.float64)      # (tohum, n, 4)
skorlar["CNN"] = cnn_skor
tahminler["CNN"] = cnn_skor.argmax(axis=2)

SONUC_DIZINI.mkdir(exist_ok=True)


# ---- Yardimci fonksiyonlar --------------------------------------------------
def kat_olcutleri(tahmin):
    """Kat basina dogruluk ve makro-F1 (tohumlar ortalanir). 09 ve 16'daki hesabin aynisi."""
    acc, f1 = [], []
    for k in range(FOLD_SAYISI):
        m = roller[k] == "test"
        acc.append(np.mean([accuracy_score(y[m], t[m]) for t in tahmin]))
        f1.append(np.mean([f1_score(y[m], t[m], average="macro", labels=range(SINIF_SAYISI),
                                    zero_division=0) for t in tahmin]))
    return np.array(acc), np.array(f1)


def kat_auc(skor):
    """Kat basina makro ROC-AUC: her sinif "o sinif / diger uc sinif" olarak ayri hesaplanir."""
    degerler = []
    for k in range(FOLD_SAYISI):
        m = roller[k] == "test"
        v = [np.mean([roc_auc_score(y[m] == c, skor[s, m, c]) for c in range(SINIF_SAYISI)])
             for s in range(skor.shape[0])]
        degerler.append(np.mean(v))
    return np.array(degerler)


def havuz_cm(tahmin):
    """Tum foldlarin test tahminlerini toplar (8400 pencere). CNN'de tohum ortalamasi."""
    cm = np.zeros((SINIF_SAYISI, SINIF_SAYISI))
    for t in tahmin:
        for gercek, tah in zip(y, t):
            cm[gercek, tah] += 1
    return cm / len(tahmin)


def sinif_olcutleri(cm):
    """Karmasiklik matrisinden sinif basina kesinlik, duyarlilik, F1, destek."""
    tp = np.diag(cm)
    kesinlik = tp / cm.sum(axis=0)       # sutun toplami: o sinif olarak TAHMIN edilenler
    duyarlilik = tp / cm.sum(axis=1)     # satir toplami: gercekte o sinifta olanlar
    f1 = 2 * kesinlik * duyarlilik / (kesinlik + duyarlilik)
    return kesinlik, duyarlilik, f1, cm.sum(axis=1)


def roc_havuz(skor):
    """Her sinif icin "bir-digerlerine karsi" ROC (tum foldlarin test skorlari birlestirilir),
    ve dort sinifin makro ortalamasi."""
    yy = np.tile(y, skor.shape[0])
    ss = skor.reshape(-1, SINIF_SAYISI)
    egriler = {}
    for c in range(SINIF_SAYISI):
        fpr, tpr, _ = roc_curve(yy == c, ss[:, c])
        egriler[c] = (fpr, tpr, auc(fpr, tpr))
    ortak_fpr = np.linspace(0, 1, 501)
    tpr_ort = np.mean([np.interp(ortak_fpr, egriler[c][0], egriler[c][1])
                       for c in range(SINIF_SAYISI)], axis=0)
    egriler["makro"] = (ortak_fpr, tpr_ort, auc(ortak_fpr, tpr_ort))
    return egriler


def cm_ciz(ax, cm, baslik):
    oran = cm / cm.sum(axis=1, keepdims=True)            # satir orani = duyarlilik
    im = ax.imshow(oran, vmin=0, vmax=1, cmap="Blues")
    for i in range(SINIF_SAYISI):
        for j in range(SINIF_SAYISI):
            renk = "white" if oran[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]:.0f}\n(%{100 * oran[i, j]:.1f})",
                    ha="center", va="center", color=renk, fontsize=9)
    ax.set_xticks(range(SINIF_SAYISI))
    ax.set_xticklabels(ETIKET_TR, rotation=30, ha="right")
    ax.set_yticks(range(SINIF_SAYISI))
    ax.set_yticklabels(ETIKET_TR)
    ax.set_xlabel("Tahmin edilen sınıf")
    ax.set_ylabel("Gerçek sınıf")
    ax.set_title(baslik)
    return im


# ---- 3) Dogruluk ve F1 ------------------------------------------------------
ozet, kat_tablosu = [], []
for kisa in ["RF", "SVM", "CNN"]:
    acc, f1 = kat_olcutleri(tahminler[kisa])
    a = kat_auc(skorlar[kisa])
    ozet.append({"yontem": GOSTERIM[kisa],
                 "dogruluk": f"{acc.mean():.3f} +- {acc.std():.3f}",
                 "makro_f1": f"{f1.mean():.3f} +- {f1.std():.3f}",
                 "makro_auc": f"{a.mean():.3f} +- {a.std():.3f}"})
    kat_tablosu.append({"yontem": GOSTERIM[kisa],
                        **{f"kat{k}_dogruluk": round(acc[k], 3) for k in range(FOLD_SAYISI)},
                        **{f"kat{k}_auc": round(a[k], 3) for k in range(FOLD_SAYISI)}})
ozet = pd.DataFrame(ozet)
print("\n=== Ozet (kat ortalamasi +- kat std) ===")
print(ozet.to_string(index=False))
print("Kontrol: RF 0.877 +- 0.160 ve SVM 0.849 +- 0.152 cikmali (09_baseline.py)")
ozet.to_csv(SONUC_DIZINI / "ozet_olcutler.csv", index=False)
pd.DataFrame(kat_tablosu).to_csv(SONUC_DIZINI / "kat_bazinda_olcutler.csv", index=False)

# ---- 4) Karmasiklik matrisleri ----------------------------------------------
cmler = {kisa: havuz_cm(tahminler[kisa]) for kisa in ["RF", "SVM", "CNN"]}
fig, eksenler = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)
for ax, (kisa, cm) in zip(eksenler, cmler.items()):
    im = cm_ciz(ax, cm, GOSTERIM[kisa])
fig.colorbar(im, ax=eksenler, fraction=0.02, label="Satır oranı (duyarlılık)")
fig.savefig(SONUC_DIZINI / "karmasiklik_matrisleri.png", dpi=200)
plt.close(fig)
for kisa, cm in cmler.items():                      # teze ayri ayri koymak icin
    fig, ax = plt.subplots(figsize=(6, 5.2), constrained_layout=True)
    cm_ciz(ax, cm, GOSTERIM[kisa])
    fig.savefig(SONUC_DIZINI / f"karmasiklik_{kisa}.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(cm.round(0).astype(int), index=ETIKET_TR, columns=ETIKET_TR).to_csv(
        SONUC_DIZINI / f"karmasiklik_{kisa}.csv")

# ---- 5) Sinif bazinda kesinlik / duyarlilik / F1 -----------------------------
satirlar = []
for kisa, cm in cmler.items():
    kes, duy, f1, destek = sinif_olcutleri(cm)
    for c in range(SINIF_SAYISI):
        satirlar.append({"yontem": GOSTERIM[kisa], "sinif": ETIKET_TR[c],
                         "kesinlik": round(kes[c], 3), "duyarlilik": round(duy[c], 3),
                         "f1": round(f1[c], 3), "destek": int(round(destek[c]))})
sinif_tablosu = pd.DataFrame(satirlar)
print("\n=== Sinif bazinda olcutler (8400 pencere, foldlar birlestirilmis) ===")
print(sinif_tablosu.to_string(index=False))
print("Not: buradaki makro-F1 (birlestirilmis) ile yukaridaki kat ortalamali makro-F1 FARKLI "
      "hesaplardir; tezde ikisini karistirma.")
sinif_tablosu.to_csv(SONUC_DIZINI / "siniflandirma_olcutleri.csv", index=False)

# Ikili bakis: "ariza var / yok". Bakim acisindan en onemli iki oran.
ikili = []
for kisa, cm in cmler.items():
    kacirilan = cm[1:, 0].sum() / cm[1:].sum()      # gercekte arizali, "normal" denmis
    yanlis_alarm = cm[0, 1:].sum() / cm[0].sum()    # gercekte normal, "arizali" denmis
    ikili.append({"yontem": GOSTERIM[kisa],
                  "kacirilan_ariza": round(kacirilan, 3),
                  "yanlis_alarm": round(yanlis_alarm, 3)})
ikili = pd.DataFrame(ikili)
print("\n=== Ariza var/yok bakisi ===")
print(ikili.to_string(index=False))
ikili.to_csv(SONUC_DIZINI / "ikili_ariza_olcutleri.csv", index=False)

# ---- 6) ROC egrileri ---------------------------------------------------------
fig, eksenler = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)
auc_satirlari = []
for ax, kisa in zip(eksenler, ["RF", "SVM", "CNN"]):
    egriler = roc_havuz(skorlar[kisa])
    for c in range(SINIF_SAYISI):
        fpr, tpr, a = egriler[c]
        ax.plot(fpr, tpr, label=f"{ETIKET_TR[c]} (AUC = {a:.3f})")
        auc_satirlari.append({"yontem": GOSTERIM[kisa], "sinif": ETIKET_TR[c],
                              "auc": round(a, 3)})
    fpr, tpr, a = egriler["makro"]
    ax.plot(fpr, tpr, "k--", linewidth=2, label=f"Makro ortalama (AUC = {a:.3f})")
    auc_satirlari.append({"yontem": GOSTERIM[kisa], "sinif": "Makro ortalama",
                          "auc": round(a, 3)})
    ax.plot([0, 1], [0, 1], color="grey", linestyle=":", label="Rastgele tahmin")
    ax.set_xlabel("Yanlış pozitif oranı")
    ax.set_ylabel("Doğru pozitif oranı")
    ax.set_title(f"ROC: {GOSTERIM[kisa]}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
fig.savefig(SONUC_DIZINI / "roc_egrileri.png", dpi=200)
plt.close(fig)

auc_tablosu = pd.DataFrame(auc_satirlari)
print("\n=== ROC-AUC (bir-digerlerine karsi, foldlar birlestirilmis) ===")
print(auc_tablosu.pivot(index="sinif", columns="yontem", values="auc").to_string())
auc_tablosu.to_csv(SONUC_DIZINI / "roc_auc.csv", index=False)

print("\nKaydedildi (results/): ozet_olcutler.csv, kat_bazinda_olcutler.csv, "
      "siniflandirma_olcutleri.csv, ikili_ariza_olcutleri.csv, roc_auc.csv, "
      "karmasiklik_*.png/csv, karmasiklik_matrisleri.png, roc_egrileri.png")