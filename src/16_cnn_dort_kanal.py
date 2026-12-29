"""16 - PyTorch 1B-CNN, 4 kanal, 5 kHz: arıza sınıflandırma.

Amac: RF/SVM (script 09) ile AYNI foldlar ve AYNI egitim deneyleriyle, 4 ivmeolcerin
ham dalga bicimini dogrudan CNN'e verip dogrulugu karsilastirmak.
Ozellik cikarimi YOK: ag, ozellikleri kendisi ogrenir.

Script 15'ten farklar:
  - 4 kanal birden (script 15 tek kanal dikey_disk'ti)
  - 5000 Hz, pencere basina 5000 ornek (script 15 250 Hz'e indirgiyordu)
  - bozulma zinciri (decimate / nicemleme) yok: burada amac ucuz sensor degil, ariza tespiti
  - confusion matrix ve deney basina dogruluk de raporlanir (09 ile ayni format)
"""
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score

from config import PROJE_DIZINI, SONUC_DIZINI, KANAL_ADLARI
# RF/SVM ile ayni fold ve ayni egitim deneyi secimi icin ortak.py'den alinir
from ortak import roller, test_no, y, SINIFLAR, deney_sec, FOLD_SAYISI

# ---- Ayarlar ---------------------------------------------------------------
EPOCH = 30            # sabit: ayri dogrulama deneyi yok, teste bakip epoch secmiyoruz
BATCH = 64
LR = 1e-3
TOHUMLAR = (0, 1, 2)  # CNN egitimi rastgele; her foldda 3 tohum calistirilir
EGITIM_DENEY = 4      # RF/SVM'deki ile ayni: sinif basina 4 egitim deneyi
KAYIPLAR = []  # her kat ve tohum için 30 epokluk kayıp listesi

cihaz = "cuda" if torch.cuda.is_available() else "cpu"
# Ayni tohumla ayni sonucu verebilmek icin cuDNN deterministik calistirilir (biraz yavaslatabilir)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ---- Veri ------------------------------------------------------------------
islenmis = PROJE_DIZINI / "data" / "processed"
X = np.load(islenmis / "X_5khz.npy", mmap_mode="r")      # (pencere, kanal, ornek)
n, kanal_sayisi, uzunluk = X.shape
assert kanal_sayisi == len(KANAL_ADLARI), "kanal sayisi config ile uyusmuyor"
assert n == len(y), "X_5khz pencere sayisi ile etiket sayisi uyusmuyor"
etiket = np.array([SINIFLAR.index(s) for s in y])        # metin sinif -> 0..3

# Tum veriyi float32 olarak RAM'e al (~670 MB). Pencere basina, kanal basina
# ortalamayi cikar: RF/SVM'deki ozellik cikariminin ilk adimiyla ayni (DC yok).
# Genligi pencere basina normalize ETMIYORUZ: RMS gibi genlik bilgisi sinifi ayirir.
Xc = np.array(X, dtype=np.float32)
Xc -= Xc.mean(axis=-1, keepdims=True, dtype=np.float64).astype(np.float32)
Xt = torch.from_numpy(Xc)                                # kopya yok, ayni bellek

print(f"Cihaz: {cihaz} | veri: {tuple(Xt.shape)} | kanallar: {KANAL_ADLARI} | "
      f"siniflar: {SINIFLAR}\n", flush=True)


def kanal_std(idx):
    """Sadece EGITIM pencerelerinden kanal basina std (test bilgisi sizmaz).
    Pencereler ortalamasiz oldugu icin std = RMS; parca parca hesaplanir ki
    tum egitim verisinin kopyasi RAM'de olusmasin."""
    toplam = torch.zeros(kanal_sayisi, dtype=torch.float64)
    sayi = 0
    for i in range(0, len(idx), 512):
        p = Xt[idx[i:i + 512]].double()
        toplam += (p ** 2).sum(dim=(0, 2))
        sayi += p.shape[0] * p.shape[2]
    return ((toplam / sayi).sqrt().float() + 1e-8).view(1, -1, 1)


class DortKanalCNN(nn.Module):
    """4 evrisim blogu + global ortalama havuzlama + tek dogrusal katman.
    Pencere 5000 ornek oldugu icin ilk iki blokta havuz 4: 5000 -> 1250 -> 312 -> 156 -> 78.
    Global havuzlama sayesinde parametre sayisi girdi uzunluguna bagli degil."""

    def __init__(self, giris_kanal=4, sinif_sayisi=4,
                 kanallar=(16, 32, 64, 64), havuz=(4, 4, 2, 2), k=7):
        super().__init__()
        self.giris_kanal, self.sinif_sayisi = giris_kanal, sinif_sayisi
        self.kanallar, self.havuz, self.k = kanallar, havuz, k
        katmanlar, c_giris = [], giris_kanal
        for c, h in zip(kanallar, havuz):
            katmanlar += [nn.Conv1d(c_giris, c, k, padding=k // 2),
                          nn.BatchNorm1d(c), nn.ReLU(), nn.MaxPool1d(h)]
            c_giris = c
        self.ozellik = nn.Sequential(*katmanlar)
        self.siniflandir = nn.Linear(c_giris, sinif_sayisi)

    def forward(self, x):
        return self.siniflandir(self.ozellik(x).mean(dim=-1))

    def maliyet(self, N):
        """Parametre sayisi ve yaklasik MAC (BN/ReLU ihmal)."""
        param = sum(p.numel() for p in self.parameters())
        mac, uz, c_giris = 0, N, self.giris_kanal
        for c, h in zip(self.kanallar, self.havuz):
            mac += uz * c * c_giris * self.k
            uz //= h
            c_giris = c
        mac += c_giris * self.sinif_sayisi
        return param, mac


def olasilik_et(model, idx, sd):
    """Her test penceresi icin 4 sinifin softmax olasiliklari (n_test, 4).
    ROC egrisi sadece etiketle degil, bu skorlarla cizilebilir."""
    model.eval()
    cikti = []
    with torch.no_grad():
        for i in range(0, len(idx), 512):
            xb = Xt[idx[i:i + 512]].to(cihaz) / sd.to(cihaz)
            cikti.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(cikti)


def egit_degerlendir(egitim, sinav, sd, tohum):
    """Bir fold + bir tohum icin modeli egitir, test pencereleri icin sinif olasiliklarini dondurur."""
    torch.manual_seed(tohum)
    uretec = torch.Generator().manual_seed(tohum)       # karistirma sirasi da tohuma bagli
    egitim_idx = torch.from_numpy(np.flatnonzero(egitim))
    sinav_idx = torch.from_numpy(np.flatnonzero(sinav))
    ytr = torch.from_numpy(etiket[egitim_idx.numpy()])

    model = DortKanalCNN(kanal_sayisi, len(SINIFLAR)).to(cihaz)
    agirlik = len(ytr) / (len(SINIFLAR) * np.bincount(ytr.numpy(), minlength=len(SINIFLAR)))
    kayip = nn.CrossEntropyLoss(weight=torch.tensor(agirlik, dtype=torch.float32, device=cihaz))
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sd_c = sd.to(cihaz)

    kayiplar = []
    for _ in range(EPOCH):
        model.train()
        sira = torch.randperm(len(egitim_idx), generator=uretec)
        toplam = 0.0
        for i in range(0, len(sira), BATCH):
            b = sira[i:i + BATCH]
            xb = Xt[egitim_idx[b]].to(cihaz) / sd_c
            yb = ytr[b].to(cihaz)
            opt.zero_grad()
            L = kayip(model(xb), yb)
            L.backward()
            opt.step()
            toplam += L.item() * len(b)  # son paket küçük olabilir
        kayiplar.append(toplam / len(sira))
    KAYIPLAR.append(kayiplar)
    return olasilik_et(model, sinav_idx, sd)


# ---- Ana dongu: RF/SVM ile ayni 5 fold -------------------------------------
param, mac = DortKanalCNN(kanal_sayisi, len(SINIFLAR)).maliyet(uzunluk)
print(f"Model: {param} parametre, ~{mac / 1e6:.1f} M MAC / pencere\n", flush=True)

fold_acc, fold_f1 = [], []
gercek_hepsi, tahmin_hepsi, test_no_hepsi = [], [], []
# Her pencerenin, TEST kumesindeyken modelin verdigi olasiliklar (tohum, pencere, sinif).
# Her pencere tam bir katta test oldugu icin dizi eksiksiz dolar (ROC icin gerekli).
OOF = np.zeros((len(TOHUMLAR), n, len(SINIFLAR)), dtype=np.float32)
doldu = np.zeros(n, dtype=bool)
t0 = time.time()

for k in range(FOLD_SAYISI):
    egitim = np.isin(test_no, deney_sec(k, EGITIM_DENEY, 0))
    egitim_09 = np.isin(roller[k], ["egitim", "dogrulama"])
    # Karsilastirmanin adil olmasi icin 09_baseline.py ile AYNI egitim penceresi sart
    assert (egitim == egitim_09).all(), \
        f"fold {k}: deney_sec ile 09'daki egitim kumesi farkli, karsilastirma adil olmaz"
    sinav = roller[k] == "test"
    assert not (egitim & sinav).any(), f"fold {k}: egitim ve test cakisiyor"

    sd = kanal_std(torch.from_numpy(np.flatnonzero(egitim)))
    gercek = etiket[sinav]
    acc_t, f1_t = [], []
    for s_i, t in enumerate(TOHUMLAR):
        olasilik = egit_degerlendir(egitim, sinav, sd, t)
        OOF[s_i, sinav] = olasilik
        tahmin = olasilik.argmax(1)
        acc_t.append((tahmin == gercek).mean())
        f1_t.append(f1_score(gercek, tahmin, average="macro"))
        gercek_hepsi.append(gercek)
        tahmin_hepsi.append(tahmin)
        test_no_hepsi.append(test_no[sinav])
    fold_acc.append(np.mean(acc_t))
    fold_f1.append(np.mean(f1_t))
    assert not doldu[sinav].any(), f"fold {k}: bazi pencereler birden fazla katta test olmus"
    doldu[sinav] = True
    print(f"Fold {k} bitti: dogruluk {fold_acc[-1]:.3f} "
          f"(tohumlar: {np.round(acc_t, 3)}) | gecen sure {time.time() - t0:.0f} sn",
          flush=True)

# ---- Rapor (09 ile ayni format) ---------------------------------------------
gercek_hepsi = np.concatenate(gercek_hepsi)
tahmin_hepsi = np.concatenate(tahmin_hepsi)
test_no_hepsi = np.concatenate(test_no_hepsi)

print("\n=== CNN (4 kanal, 5 kHz) ===")
print("Tur basina dogruluk:", np.round(fold_acc, 3))
print(f"Dogruluk: {np.mean(fold_acc):.3f} +- {np.std(fold_acc):.3f}")
print(f"Macro-F1: {np.mean(fold_f1):.3f} +- {np.std(fold_f1):.3f}")

# Matris 3 tohumun toplamidir; RF/SVM ile ayni olcekte (toplam 8400) olsun diye bolunur
cm = confusion_matrix(gercek_hepsi, tahmin_hepsi, labels=range(len(SINIFLAR))) / len(TOHUMLAR)
print("(tohum ortalamasi)")
print(pd.DataFrame(cm.round(0).astype(int), index=SINIFLAR, columns=SINIFLAR))

deney = pd.DataFrame({"test_no": test_no_hepsi,
                      "dogru": gercek_hepsi == tahmin_hepsi})
deney_acc = deney.groupby("test_no")["dogru"].mean().round(2)
print("Deney basina dogruluk:")
print(deney_acc.to_string())

print("\nKarsilastirma (ayni foldlar, ayni egitim deneyleri):")
print("  RF  (52 ozellik, 4 kanal, 5 kHz): 0.877 +- 0.160")
print("  SVM (52 ozellik, 4 kanal, 5 kHz): 0.849 +- 0.152")
print("  CNN (script 15, tek kanal, 250 Hz): 0.845 +- 0.115")

SONUC_DIZINI.mkdir(exist_ok=True)
pd.DataFrame([{
    "kanal": "4 kanal", "hiz_hz": 5000, "pencere_ornek": uzunluk,
    "parametre": param, "mac": mac, "epoch": EPOCH, "tohum_sayisi": len(TOHUMLAR),
    "dogruluk": f"{np.mean(fold_acc):.3f} +- {np.std(fold_acc):.3f}",
    "macro_f1": f"{np.mean(fold_f1):.3f} +- {np.std(fold_f1):.3f}",
}]).to_csv(SONUC_DIZINI / "cnn_dort_kanal.csv", index=False)
deney_acc.rename("dogruluk").to_csv(SONUC_DIZINI / "cnn_dort_kanal_deney.csv")
assert doldu.all(), "bazi pencereler hicbir katta test olmamis"
# 17_degerlendirme.py (ROC, karmasiklik matrisi) bu dosyayi okur
np.savez_compressed(SONUC_DIZINI / "cnn_tahminler.npz", olasilik=OOF, etiket=etiket,
                    test_no=test_no, siniflar=np.array(SINIFLAR))
print("\nKaydedildi: cnn_dort_kanal.csv, cnn_dort_kanal_deney.csv, cnn_tahminler.npz")

import matplotlib.pyplot as plt

K = np.array(KAYIPLAR).reshape(FOLD_SAYISI, len(TOHUMLAR), EPOCH)
np.save(SONUC_DIZINI / "cnn_kayiplar.npy", K)

fig, eksenler = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
for k, ax in enumerate(eksenler.flat[:FOLD_SAYISI]):
    for s, t in enumerate(TOHUMLAR):
        ax.plot(range(1, EPOCH + 1), K[k, s], label=f"Tohum {t}")
    ax.set_title(f"Kat {k}")
    ax.set_xlabel("Epok")
    ax.set_ylabel("Eğitim kaybı")
    ax.grid(alpha=0.3)
eksenler.flat[0].legend()
eksenler.flat[-1].axis("off")  # 6. panel boş
plt.tight_layout()
plt.savefig(SONUC_DIZINI / "cnn_kayip_egrileri.png", dpi=200)
print("Kaydedildi: cnn_kayip_egrileri.png")