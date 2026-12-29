import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from config import PROJE_DIZINI, KANAL_ADLARI

islenmis = PROJE_DIZINI / "data" / "processed"
X = pd.read_csv(islenmis / "ozellikler.csv")
tablo = pd.read_csv(islenmis / "envanter.csv")
test_no = tablo["test_no"].to_numpy()
sinif = tablo["sinif"].to_numpy()

# 1) Harmonikler: zor deney, kendi sınıfının diğer deneyleri ve normal
for t, kendi in [(7, "dengesizlik"), (10, "eksen_kaciklik")]:
    print(f"\n=== Test {t} ({kendi}) ===")
    satirlar = []
    for k in KANAL_ADLARI:
        for h in ["f1x", "f2x", "f3x"]:
            v = X[f"{k}__{h}"].to_numpy()
            satirlar.append({
                "kanal": k, "harmonik": h,
                "bu_deney": v[test_no == t].mean(),
                "sinif_diger": v[(sinif == kendi) & (test_no != t)].mean(),
                "normal": v[sinif == "normal"].mean(),
            })
    print(pd.DataFrame(satirlar).to_string(index=False, float_format="%.5f"))

# 2) Kat 1 modeli (test: 3, 7, 8, 10) ne olasılık veriyor?
egitim = ~np.isin(test_no, [3, 7, 8, 10])
rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                            random_state=0, n_jobs=-1)
rf.fit(X[egitim], sinif[egitim])
for t in (7, 10):
    olasilik = rf.predict_proba(X[test_no == t]).mean(axis=0)
    dogruluk = (rf.predict(X[test_no == t]) == sinif[test_no == t]).mean()
    print(f"\nTest {t}: doğruluk {dogruluk:.2f}")
    for s, p in zip(rf.classes_, olasilik):
        print(f"  {s}: {p:.3f}")