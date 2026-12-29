import pandas as pd
from config import PROJE_DIZINI

islenmis = PROJE_DIZINI / "data" / "processed"
tablo = pd.read_csv(islenmis / "envanter.csv")
ozellik = pd.read_csv(islenmis / "ozellikler.csv")

SECILEN = [
    "dikey_disk__f1x", "dikey_disk__f2x", "dikey_disk__f3x",
    "dikey_disk__m1x", "dikey_disk__m2x",
    "dikey_disk__bant_100_500", "dikey_disk__rms",
]

ozet = ozellik[SECILEN].copy()
ozet["sinif"] = tablo["sinif"]
ozet["test_no"] = tablo["test_no"]

sonuc = ozet.groupby(["sinif", "test_no"]).mean().round(5)
print(sonuc.to_string())