import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
from config import PROJE_DIZINI

FOLD_SAYISI = 5
TEKRAR = 3

islenmis = PROJE_DIZINI / "data" / "processed"
tablo = pd.read_csv(islenmis / "envanter_fold.csv")

y = tablo["sinif"].to_numpy()
test_no = tablo["test_no"].to_numpy()
roller = [tablo[f"fold{k}"].to_numpy() for k in range(FOLD_SAYISI)]
SINIFLAR = sorted(set(y))
deney_sinifi = tablo.groupby("test_no")["sinif"].first()


def yeni_modeller():
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=0, n_jobs=-1),
        "SVM": make_pipeline(
            StandardScaler(), SVC(kernel="rbf", C=1.0, class_weight="balanced")),
    }


def deney_sec(k, n, tekrar):
    rng = np.random.default_rng(1000 * k + tekrar)
    secilen = []
    for sinif in SINIFLAR:
        havuz = [
            t for t in deney_sinifi.index[deney_sinifi == sinif]
            if roller[k][test_no == t][0] in ("egitim", "dogrulama")
        ]
        secilen += list(rng.choice(havuz, size=n, replace=False))
    return secilen


def degerlendir(X, n=4):
    tekrarlar = 1 if n == 4 else TEKRAR
    tur_sonuclari = {ad: [] for ad in yeni_modeller()}
    for k in range(FOLD_SAYISI):
        sinav = roller[k] == "test"
        fold_acc = {ad: [] for ad in tur_sonuclari}
        for t in range(tekrarlar):
            egitim = np.isin(test_no, deney_sec(k, n, t))
            for ad, model in yeni_modeller().items():
                model.fit(X[egitim], y[egitim])
                fold_acc[ad].append(accuracy_score(y[sinav], model.predict(X[sinav])))
        for ad in tur_sonuclari:
            tur_sonuclari[ad].append(np.mean(fold_acc[ad]))
    return {ad: (np.mean(v), np.std(v)) for ad, v in tur_sonuclari.items()}