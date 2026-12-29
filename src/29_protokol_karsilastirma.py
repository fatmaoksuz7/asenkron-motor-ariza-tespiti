import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from config import PROJE_DIZINI

islenmis = PROJE_DIZINI / "data" / "processed"
F = pd.read_csv(islenmis / "ozellikler.csv")
E = pd.read_csv(islenmis / "envanter.csv")
y, t = E["sinif"].values, E["test_no"].values

# Tablo 1'deki katlar: her katta sinif basina 1 deney test edilir
KATLAR = [[1,4,5,2], [3,7,8,10], [6,15,12,11], [9,18,14,13], [17,20,19,16]]

def rf(seed=0):  # raporla ayni ayarlar
    return RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                  random_state=seed, n_jobs=-1)
def svm():
    # StandardScaler pipeline icinde: olcek istatistigi sadece egitim kisminda hesaplanir
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, class_weight="balanced"))

def deney_bazli(X, model):
    sonuc = []
    for testler in KATLAR:
        te = np.isin(t, testler)                      # test = bu katin deneyleri
        sonuc.append((model().fit(X[~te], y[~te]).predict(X[te]) == y[te]).mean())
    return np.array(sonuc)

def pencere_bazli(X, model, tohumlar=range(5)):
    sonuc = []
    for s in tohumlar:
        # deney numarasina bakmadan, siniflar dengeli sekilde rastgele %70/%30
        tr, te = train_test_split(np.arange(len(y)), test_size=0.30, stratify=y, random_state=s)
        sonuc.append((model(s).fit(X[tr], y[tr]).predict(X[te]) == y[te]).mean())
    return np.array(sonuc)

def yaz(ad, a):   # popülasyon std (ddof=0), rapordaki gibi
    print(f"{ad}: {a.mean():.3f} ± {a.std():.3f}")

for ad, sutunlar in [("52 ozellik", list(F.columns)),
                     ("yatay_kasnak 13 ozellik", [c for c in F.columns if c.startswith("yatay_kasnak__")])]:
    X = F[sutunlar].values
    print("==", ad)
    yaz("Deney bazli RF ", deney_bazli(X, lambda: rf(0)))
    yaz("Deney bazli SVM", deney_bazli(X, svm))
    yaz("Pencere bazli RF ", pencere_bazli(X, lambda s: rf(s)))
    yaz("Pencere bazli SVM", pencere_bazli(X, lambda s: svm()))