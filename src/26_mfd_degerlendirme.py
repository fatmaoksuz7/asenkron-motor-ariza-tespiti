"""26 - MAFAULDA degerlendirme: karmasiklik matrisi, siniflandirma olcutleri (dogruluk, dengeli
dogruluk, kesinlik, duyarlilik, F1) ve ROC egrileri. RF, SVM ve CNN icin AYNI foldlarda.
Brito'daki 17_degerlendirme.py'nin karsiligi; RF/SVM'i YENIDEN EGITMEZ, 24'un kaydettigi
tahmin ve skorlari kullanir.

Calistirma sirasi (her protokol icin, PROTOKOL config_mfd.py'de):
  24_mfd_baseline.py  ->  25_mfd_cnn.py  ->  26_mfd_degerlendirme.py
Sadece 66 ozellikli RF/SVM gosterilir (hiz ozelligi hicbir protokolde fayda saglamadi).
Ciktilar results/mafaulda/[protokol_X/] altina mfd_ onekiyle yazilir.
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, auc, balanced_accuracy_score, f1_score,
                             roc_auc_score, roc_curve)

from config_mfd import FOLD_CSV, MFD_ISLENMIS, PROTOKOL, SONUC_AKTIF

SINIFLAR = ["normal", "dengesizlik", "eksen_kaciklik"]
ETIKET_TR = ["Normal", "Dengesizlik", "Eksen kaçıklığı"]
FOLD_SAYISI = 5
K = len(SINIFLAR)
GOSTERIM = {"RF": "Rastgele orman", "SVM": "SVM", "CNN": "CNN (6 kanal)"}

# ---- Veri ve girdiler -------------------------------------------------------------
print(f"PROTOKOL: {PROTOKOL}  (fold dosyasi: {FOLD_CSV}, sonuclar: {SONUC_AKTIF})\n")
meta = pd.read_csv(MFD_ISLENMIS / FOLD_CSV)
y = np.array([SINIFLAR.index(s) for s in meta["sinif"]])
n = len(y)
roller = [meta[f"fold{k}"].to_numpy() for k in range(FOLD_SAYISI)]

baz = np.load(SONUC_AKTIF / "mfd_baseline_tahminler.npz")
cnn = np.load(SONUC_AKTIF / "mfd_cnn_tahminler.npz")
for kayit, ad in ((baz, "mfd_baseline_tahminler.npz"), (cnn, "mfd_cnn_tahminler.npz")):
    assert [str(s) for s in kayit["siniflar"]] == SINIFLAR, f"{ad}: sinif sirasi farkli"
    assert np.array_equal(kayit["y"], y), f"{ad}: etiketler bu protokoldeki fold dosyasiyla uyusmuyor"

tahminler = {"RF": baz["v66__RF__tahmin"][None], "SVM": baz["v66__SVM__tahmin"][None]}
skorlar = {"RF": baz["v66__RF__skor"][None], "SVM": baz["v66__SVM__skor"][None]}
cnn_skor = cnn["olasilik"].astype(np.float64)                       # (tohum, n, 3)
skorlar["CNN"] = cnn_skor
tahminler["CNN"] = cnn_skor.argmax(axis=2)
SONUC_AKTIF.mkdir(parents=True, exist_ok=True)


# ---- Yardimci fonksiyonlar ---------------------------------------------------------
def kat_olcutleri(tahmin):
    """Kat basina dogruluk, dengeli dogruluk, makro-F1 (tohumlar ortalanir)."""
    acc, bal, f1 = [], [], []
    for k in range(FOLD_SAYISI):
        m = roller[k] == "test"
        acc.append(np.mean([accuracy_score(y[m], t[m]) for t in tahmin]))
        bal.append(np.mean([balanced_accuracy_score(y[m], t[m]) for t in tahmin]))
        f1.append(np.mean([f1_score(y[m], t[m], average="macro", labels=range(K), zero_division=0)
                           for t in tahmin]))
    return np.array(acc), np.array(bal), np.array(f1)


def kat_auc(skor):
    """Kat basina makro ROC-AUC (bir-digerlerine karsi, 3 sinifin ortalamasi)."""
    degerler = []
    for k in range(FOLD_SAYISI):
        m = roller[k] == "test"
        v = [np.mean([roc_auc_score(y[m] == c, skor[s, m, c]) for c in range(K)])
             for s in range(skor.shape[0])]
        degerler.append(np.mean(v))
    return np.array(degerler)


def havuz_cm(tahmin):
    cm = np.zeros((K, K))
    for t in tahmin:
        for gercek, tah in zip(y, t):
            cm[gercek, tah] += 1
    return cm / len(tahmin)


def sinif_olcutleri(cm):
    tp = np.diag(cm)
    kesinlik, duyarlilik = tp / cm.sum(axis=0), tp / cm.sum(axis=1)
    return kesinlik, duyarlilik, 2 * kesinlik * duyarlilik / (kesinlik + duyarlilik), cm.sum(axis=1)


def roc_havuz(skor):
    yy = np.tile(y, skor.shape[0])
    ss = skor.reshape(-1, K)
    egriler = {}
    for c in range(K):
        fpr, tpr, _ = roc_curve(yy == c, ss[:, c])
        egriler[c] = (fpr, tpr, auc(fpr, tpr))
    ortak = np.linspace(0, 1, 501)
    tpr_ort = np.mean([np.interp(ortak, egriler[c][0], egriler[c][1]) for c in range(K)], axis=0)
    egriler["makro"] = (ortak, tpr_ort, auc(ortak, tpr_ort))
    return egriler


def cm_ciz(ax, cm, baslik):
    oran = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(oran, vmin=0, vmax=1, cmap="Blues")
    for i in range(K):
        for j in range(K):
            renk = "white" if oran[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]:.0f}\n(%{100 * oran[i, j]:.1f})", ha="center", va="center",
                    color=renk, fontsize=9)
    ax.set_xticks(range(K))
    ax.set_xticklabels(ETIKET_TR, rotation=30, ha="right")
    ax.set_yticks(range(K))
    ax.set_yticklabels(ETIKET_TR)
    ax.set_xlabel("Tahmin edilen sınıf")
    ax.set_ylabel("Gerçek sınıf")
    ax.set_title(baslik)
    return im


MODELLER = ["RF", "SVM", "CNN"]

# ---- 1) Genel olcutler ---------------------------------------------------------------
ozet, kat_tablosu = [], []
for m in MODELLER:
    acc, bal, f1 = kat_olcutleri(tahminler[m])
    a = kat_auc(skorlar[m])
    ozet.append({"protokol": PROTOKOL, "yontem": GOSTERIM[m],
                 "dogruluk": f"{acc.mean():.3f} +- {acc.std():.3f}",
                 "dengeli_dogruluk": f"{bal.mean():.3f} +- {bal.std():.3f}",
                 "makro_f1": f"{f1.mean():.3f} +- {f1.std():.3f}",
                 "makro_auc": f"{a.mean():.3f} +- {a.std():.3f}"})
    kat_tablosu.append({"yontem": GOSTERIM[m],
                        **{f"kat{k}_dogruluk": round(acc[k], 3) for k in range(FOLD_SAYISI)},
                        **{f"kat{k}_makro_f1": round(f1[k], 3) for k in range(FOLD_SAYISI)},
                        **{f"kat{k}_auc": round(a[k], 3) for k in range(FOLD_SAYISI)}})
ozet = pd.DataFrame(ozet)
print("=== Ozet (kat ortalamasi +- kat std) ===")
print(ozet.to_string(index=False))
print("Kontrol: RF ve SVM satirlari 24'un ozetindeki '66 ozellik' satirlariyla ayni olmali.\n")
ozet.to_csv(SONUC_AKTIF / "mfd_ozet_olcutler.csv", index=False)
pd.DataFrame(kat_tablosu).to_csv(SONUC_AKTIF / "mfd_kat_bazinda_olcutler.csv", index=False)

# ---- 2) Karmasiklik matrisleri ----------------------------------------------------------
cmler = {m: havuz_cm(tahminler[m]) for m in MODELLER}
fig, eksenler = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)
for ax, (m, cm) in zip(eksenler, cmler.items()):
    im = cm_ciz(ax, cm, GOSTERIM[m])
fig.colorbar(im, ax=eksenler, fraction=0.02, label="Satır oranı (duyarlılık)")
fig.savefig(SONUC_AKTIF / "mfd_karmasiklik_matrisleri.png", dpi=200)
plt.close(fig)
for m, cm in cmler.items():
    fig, ax = plt.subplots(figsize=(6, 5.2), constrained_layout=True)
    cm_ciz(ax, cm, GOSTERIM[m])
    fig.savefig(SONUC_AKTIF / f"mfd_karmasiklik_{m}.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(cm.round(0).astype(int), index=ETIKET_TR, columns=ETIKET_TR).to_csv(
        SONUC_AKTIF / f"mfd_karmasiklik_{m}.csv")

# ---- 3) Sinif bazinda olcutler ------------------------------------------------------------
satirlar = []
for m, cm in cmler.items():
    kes, duy, f1, destek = sinif_olcutleri(cm)
    for c in range(K):
        satirlar.append({"protokol": PROTOKOL, "yontem": GOSTERIM[m], "sinif": ETIKET_TR[c],
                         "kesinlik": round(kes[c], 3), "duyarlilik": round(duy[c], 3),
                         "f1": round(f1[c], 3), "destek": int(round(destek[c]))})
sinif_tablosu = pd.DataFrame(satirlar)
print("=== Sinif bazinda olcutler (foldlar birlestirilmis) ===")
print(sinif_tablosu.to_string(index=False))
print("Not: birlestirilmis F1 ile kat ortalamali makro-F1 FARKLI hesaplardir; tezde karistirma.\n")
sinif_tablosu.to_csv(SONUC_AKTIF / "mfd_siniflandirma_olcutleri.csv", index=False)

# Ikili bakis: "ariza var / yok" (normal = saglikli)
ikili = []
for m, cm in cmler.items():
    ikili.append({"protokol": PROTOKOL, "yontem": GOSTERIM[m],
                  "kacirilan_ariza": round(cm[1:, 0].sum() / cm[1:].sum(), 3),
                  "yanlis_alarm": round(cm[0, 1:].sum() / cm[0].sum(), 3)})
ikili = pd.DataFrame(ikili)
print("=== Ariza var/yok bakisi ===")
print(ikili.to_string(index=False), "\n")
ikili.to_csv(SONUC_AKTIF / "mfd_ikili_ariza_olcutleri.csv", index=False)

# ---- 4) ROC egrileri --------------------------------------------------------------------------
fig, eksenler = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)
auc_satirlari = []
for ax, m in zip(eksenler, MODELLER):
    egriler = roc_havuz(skorlar[m])
    for c in range(K):
        fpr, tpr, a = egriler[c]
        ax.plot(fpr, tpr, label=f"{ETIKET_TR[c]} (AUC = {a:.3f})")
        auc_satirlari.append({"protokol": PROTOKOL, "yontem": GOSTERIM[m], "sinif": ETIKET_TR[c],
                              "auc": round(a, 3)})
    fpr, tpr, a = egriler["makro"]
    ax.plot(fpr, tpr, "k--", linewidth=2, label=f"Makro ortalama (AUC = {a:.3f})")
    auc_satirlari.append({"protokol": PROTOKOL, "yontem": GOSTERIM[m], "sinif": "Makro ortalama",
                          "auc": round(a, 3)})
    ax.plot([0, 1], [0, 1], color="grey", linestyle=":", label="Rastgele tahmin")
    ax.set_xlabel("Yanlış pozitif oranı")
    ax.set_ylabel("Doğru pozitif oranı")
    ax.set_title(f"ROC: {GOSTERIM[m]}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
fig.savefig(SONUC_AKTIF / "mfd_roc_egrileri.png", dpi=200)
plt.close(fig)
auc_tablosu = pd.DataFrame(auc_satirlari)
print("=== ROC-AUC (bir-digerlerine karsi, foldlar birlestirilmis) ===")
print(auc_tablosu.pivot(index="sinif", columns="yontem", values="auc").to_string())
print("Not: SVM'in karar fonksiyonu skorlari katlar arasi ayni olcekte olmayabilir; birlestirilmis AUC "
      "yerine yukaridaki kat ortalamali makro-AUC daha guvenilirdir.")
auc_tablosu.to_csv(SONUC_AKTIF / "mfd_roc_auc.csv", index=False)
print(f"\nKaydedildi ({SONUC_AKTIF}): mfd_ozet_olcutler.csv, mfd_kat_bazinda_olcutler.csv, "
      "mfd_siniflandirma_olcutleri.csv, mfd_ikili_ariza_olcutleri.csv, mfd_roc_auc.csv, "
      "mfd_karmasiklik_*.png/csv, mfd_karmasiklik_matrisleri.png, mfd_roc_egrileri.png")