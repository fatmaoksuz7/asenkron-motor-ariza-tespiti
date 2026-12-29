import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from config import PROJE_DIZINI

KULLANILAN = ["normal", "dengesizlik", "gevseklik", "eksen_kaciklik"]
FOLD_SAYISI = 5

islenmis = PROJE_DIZINI / "data" / "processed"
tablo = pd.read_csv(islenmis / "envanter_fold.csv")
ozellik = pd.read_csv(islenmis / "ozellikler_deney_fr.csv")
assert len(tablo) == len(ozellik)

maske = tablo["sinif"].isin(KULLANILAN).to_numpy()
X = ozellik.to_numpy()[maske]
y = tablo.loc[maske, "sinif"].to_numpy()
test_no = tablo.loc[maske, "test_no"].to_numpy()
roller = [tablo.loc[maske, f"fold{k}"].to_numpy() for k in range(FOLD_SAYISI)]

MODELLER = {
    "RandomForest": lambda: RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=0, n_jobs=-1),
    "SVM": lambda: make_pipeline(
        StandardScaler(), SVC(kernel="rbf", C=1.0, class_weight="balanced")),
}

sonuc = {ad: {"acc": [], "f1": [], "gercek": [], "tahmin": [], "test_no": []}
         for ad in MODELLER}

for k in range(FOLD_SAYISI):
    egitim = np.isin(roller[k], ["egitim", "dogrulama"])
    sinav = roller[k] == "test"
    for ad, kur in MODELLER.items():
        model = kur()
        model.fit(X[egitim], y[egitim])
        tahmin = model.predict(X[sinav])
        r = sonuc[ad]
        r["acc"].append(accuracy_score(y[sinav], tahmin))
        r["f1"].append(f1_score(y[sinav], tahmin, average="macro"))
        r["gercek"] += list(y[sinav])
        r["tahmin"] += list(tahmin)
        r["test_no"] += list(test_no[sinav])
    print(f"Fold {k} bitti")

for ad, r in sonuc.items():
    print(f"\n=== {ad} ===")
    print("Tur basina dogruluk:", np.round(r["acc"], 3))
    print(f"Dogruluk: {np.mean(r['acc']):.3f} +- {np.std(r['acc']):.3f}")
    print(f"Macro-F1: {np.mean(r['f1']):.3f} +- {np.std(r['f1']):.3f}")

    cm = confusion_matrix(r["gercek"], r["tahmin"], labels=KULLANILAN)
    print(pd.DataFrame(cm, index=KULLANILAN, columns=KULLANILAN))

    deney = pd.DataFrame({
        "test_no": r["test_no"],
        "dogru": np.array(r["gercek"]) == np.array(r["tahmin"]),
    })
    print("Deney basina dogruluk:")
    print(deney.groupby("test_no")["dogru"].mean().round(2).to_string())