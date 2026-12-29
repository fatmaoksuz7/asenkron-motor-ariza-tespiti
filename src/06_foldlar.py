import pandas as pd
from config import PROJE_DIZINI

islenmis = PROJE_DIZINI / "data" / "processed"
tablo = pd.read_csv(islenmis / "envanter.csv")

FOLD_SAYISI = 5
SINIFLAR = sorted(tablo["sinif"].unique())

test_listeleri = {
    sinif: sorted(int(t) for t in tablo.loc[tablo["sinif"] == sinif, "test_no"].unique())
    for sinif in SINIFLAR
}


def fold_testleri(k):
    egitim, dogrulama, test = [], [], []
    for sinif in SINIFLAR:
        testler = test_listeleri[sinif]
        t_idx = k
        d_idx = (k + 1) % FOLD_SAYISI
        test.append(testler[t_idx])
        dogrulama.append(testler[d_idx])
        egitim += [t for i, t in enumerate(testler) if i not in (t_idx, d_idx)]
    return egitim, dogrulama, test


for k in range(FOLD_SAYISI):
    egitim, dogrulama, test = fold_testleri(k)

    assert not set(egitim) & set(test)
    assert not set(egitim) & set(dogrulama)
    assert not set(dogrulama) & set(test)

    tablo[f"fold{k}"] = tablo["test_no"].map(
        lambda t: "test" if t in test else ("dogrulama" if t in dogrulama else "egitim")
    )

    print(f"Fold {k}: test={sorted(test)} | dogrulama={sorted(dogrulama)}")
    print("   ", tablo[f"fold{k}"].value_counts().to_dict())

tum_testler = [t for k in range(FOLD_SAYISI) for t in fold_testleri(k)[2]]
assert sorted(tum_testler) == list(range(1, 21))
print("Kontrol tamam: 20 testin her biri tam 1 kez sinav oldu.")

tablo.to_csv(islenmis / "envanter_fold.csv", index=False)