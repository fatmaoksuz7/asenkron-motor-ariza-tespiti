import numpy as np
import pandas as pd
from config import PROJE_DIZINI, ORNEKLEME_HIZI, CEKIM

FS = ORNEKLEME_HIZI // CEKIM
islenmis = PROJE_DIZINI / "data" / "processed"

X = np.load(islenmis / "X_5khz.npy", mmap_mode="r")
tablo = pd.read_csv(islenmis / "envanter.csv")

uzunluk = X.shape[-1]
frekans = np.fft.rfftfreq(uzunluk, d=1 / FS)


def en_yuksek_tepe(spektrum, alt, ust):
    maske = (frekans >= alt) & (frekans <= ust)
    return frekans[maske][np.argmax(spektrum[maske])]


for test_no, grup in tablo.groupby("test_no"):
    ilk = grup.index[0]
    x = np.asarray(X[ilk:ilk + 100, 2, :], dtype=np.float64)
    x = x - x.mean(axis=-1, keepdims=True)
    ort_spektrum = (np.abs(np.fft.rfft(x, axis=-1)) / uzunluk).mean(axis=0)

    p1 = en_yuksek_tepe(ort_spektrum, 15, 26)
    p2 = en_yuksek_tepe(ort_spektrum, 36, 50)
    p3 = en_yuksek_tepe(ort_spektrum, 56, 72)
    print(f"{grup['sinif'].iloc[0]:15s} Test {test_no:2d}   1x={p1:5.1f}   2x={p2:5.1f}   3x={p3:5.1f}")