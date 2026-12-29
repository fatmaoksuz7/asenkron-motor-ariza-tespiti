import numpy as np
import pandas as pd
from scipy.signal import decimate
from config import VERI_DIZINI, PROJE_DIZINI

CEKIM = 5

islenmis = PROJE_DIZINI / "data" / "processed"
tablo = pd.read_csv(islenmis / "envanter.csv")
n = len(tablo)

ornek = np.load(VERI_DIZINI / tablo.loc[0, "dosya"])
yeni_uzunluk = decimate(ornek, CEKIM, axis=1, zero_phase=True).shape[1]

X = np.lib.format.open_memmap(
    islenmis / "X_5khz.npy", mode="w+", dtype=np.float32, shape=(n, 4, yeni_uzunluk)
)

for i, dosya in enumerate(tablo["dosya"]):
    x = np.load(VERI_DIZINI / dosya)
    X[i] = decimate(x, CEKIM, axis=1, zero_phase=True).astype(np.float32)
    if i % 500 == 0:
        print(i, "/", n)

X.flush()
print("Bitti:", X.shape, X.dtype)