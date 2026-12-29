import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from config import PROJE_DIZINI, KANAL_ADLARI, ORNEKLEME_HIZI, DONUS_HZ, MOTOR_HZ, CEKIM

FS = ORNEKLEME_HIZI // CEKIM
islenmis = PROJE_DIZINI / "data" / "processed"

X = np.load(islenmis / "X_5khz.npy", mmap_mode="r")
tablo = pd.read_csv(islenmis / "envanter.csv")
n, kanal_sayisi, uzunluk = X.shape
frekans = np.fft.rfftfreq(uzunluk, d=1 / FS)
KASNAK_ORANI = MOTOR_HZ / DONUS_HZ


def deney_fr(x, alt=16.5, ust=23.0):
    nfft = 10 * FS  # 0,1 Hz adımlı spektrum
    S = np.zeros(nfft // 2 + 1)
    for k in range(x.shape[1]):
        S += np.abs(np.fft.rfft(x[:, k, :], n=nfft, axis=-1)).mean(axis=0)
    adaylar = np.arange(alt, ust + 0.05, 0.1)
    skor = [sum(S[int(round(h * f * 10))] for h in (1, 2, 3, 4)) for f in adaylar]
    return float(adaylar[int(np.argmax(skor))])


def tepe_genligi(spektrum, merkez):
    maske = (frekans >= merkez - 2) & (frekans <= merkez + 2)
    return spektrum[..., maske].max(axis=-1)


def bant_genligi(spektrum, alt, ust):
    maske = (frekans >= alt) & (frekans < ust)
    return np.sqrt((spektrum[..., maske] ** 2).mean(axis=-1))


OZELLIK_ADLARI = [
    "rms", "kurtosis", "carpiklik", "crest",
    "f1x", "f2x", "f3x", "f4x",
    "bant_100_500", "bant_500_1000", "bant_1000_2500",
    "m1x", "m2x",
]

F = np.zeros((n, kanal_sayisi, len(OZELLIK_ADLARI)))
fr_listesi = []

for test_no in sorted(tablo["test_no"].unique()):
    idx = np.where(tablo["test_no"].to_numpy() == test_no)[0]
    x = np.asarray(X[idx], dtype=np.float64)
    x = x - x.mean(axis=-1, keepdims=True)

    fr = deney_fr(x)
    fm = fr * KASNAK_ORANI
    fr_listesi.append({"test_no": test_no, "fr": round(fr, 1), "fm": round(fm, 1)})

    rms = np.sqrt((x ** 2).mean(axis=-1))
    kurt = kurtosis(x, axis=-1)
    carp = skew(x, axis=-1)
    crest = np.abs(x).max(axis=-1) / rms

    spektrum = np.abs(np.fft.rfft(x, axis=-1)) / uzunluk
    tepeler = [tepe_genligi(spektrum, k * fr) for k in (1, 2, 3, 4)]
    bantlar = [
        bant_genligi(spektrum, 100, 500),
        bant_genligi(spektrum, 500, 1000),
        bant_genligi(spektrum, 1000, 2500),
    ]
    motor_tepeleri = [tepe_genligi(spektrum, k * fm) for k in (1, 2)]

    F[idx] = np.stack([rms, kurt, carp, crest] + tepeler + bantlar + motor_tepeleri, axis=-1)

sutunlar = [f"{k}__{o}" for k in KANAL_ADLARI for o in OZELLIK_ADLARI]
ozellikler = pd.DataFrame(F.reshape(n, -1), columns=sutunlar)
ozellikler.to_csv(islenmis / "ozellikler.csv", index=False)

fr_tablosu = pd.DataFrame(fr_listesi)
fr_tablosu.to_csv(islenmis / "deney_fr.csv", index=False)
print(fr_tablosu.to_string(index=False))
print("Bitti:", ozellikler.shape)