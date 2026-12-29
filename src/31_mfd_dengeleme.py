import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score

from config_mfd import FOLD_CSV, MFD_ISLENMIS, PROTOKOL

meta = pd.read_csv(MFD_ISLENMIS / FOLD_CSV)
X = pd.read_csv(MFD_ISLENMIS / "ozellikler_mfd.csv").to_numpy()
SINIFLAR = ["normal", "dengesizlik", "eksen_kaciklik"]
y = np.array([SINIFLAR.index(s) for s in meta["sinif"]])


def dene(dengele, tohum=0):
    rng = np.random.default_rng(tohum)
    tahmin = np.full(len(y), -1)
    bal, f1 = [], []
    for k in range(5):
        egitim = np.where(meta[f"fold{k}"] == "egitim")[0]
        sinav = np.where(meta[f"fold{k}"] == "test")[0]
        if dengele:  # her sınıftan en küçük sınıf kadar pencere al
            n = np.bincount(y[egitim]).min()
            egitim = np.concatenate([
                rng.choice(egitim[y[egitim] == c], n, replace=False) for c in range(3)])
        model = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                       random_state=0, n_jobs=-1)
        model.fit(X[egitim], y[egitim])
        tahmin[sinav] = model.predict(X[sinav])
        bal.append(balanced_accuracy_score(y[sinav], tahmin[sinav]))
        f1.append(f1_score(y[sinav], tahmin[sinav], average="macro",
                           labels=[0, 1, 2], zero_division=0))
    normal_duy = np.mean(tahmin[y == 0] == 0)
    return normal_duy, np.mean(bal), np.mean(f1)


print("PROTOKOL:", PROTOKOL)
print("Orijinal  : normal duyarlilik %.3f | dengeli dogruluk %.3f | makro-F1 %.3f" % dene(False))
sonuc = np.array([dene(True, t) for t in range(5)])
for ad, ort, std in zip(["normal duyarlilik", "dengeli dogruluk", "makro-F1"],
                        sonuc.mean(axis=0), sonuc.std(axis=0)):
    print(f"Dengelenmis {ad}: {ort:.3f} +- {std:.3f}")