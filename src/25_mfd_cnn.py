"""25 - MAFAULDA 6 kanalli 1B-CNN. Brito'daki 16_cnn_dort_kanal.py'nin karsiligi.

AYNI mimari ve egitim ayarlari: 4 evrisim blogu, global ortalama havuzlama, sabit 30 epoch
(ayri dogrulama grubu yok, teste bakip epoch secmiyoruz), Adam (lr 1e-3, agirlik sonumu 1e-4),
batch 64, sinif agirlikli kayip, her katta 3 tohum. Farklar: 6 ivmeolcer kanali, 3 sinif,
foldlar config_mfd.PROTOKOL'e gore (A / B / C).
Girdi: ham sinyal (4400, 6, 5000). Ozellik cikarimi YOK ve dönüş hizi modele VERILMEZ
(24'te hiz ozelligi RF/SVM'e fayda saglamadi).

Her pencerenin TEST kumesindeyken verilen sinif olasiliklari kaydedilir (26'da ROC icin).
Ciktilar results/mafaulda/[protokol_X/]: mfd_cnn_ozet/kat/sinif/grup.csv, mfd_cnn_tahminler.npz
Sure: Brito'daki 16 gibi birkac dakika (GPU'da).
"""
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

from config_mfd import FOLD_CSV, MFD_ISLENMIS, PROTOKOL, SONUC_AKTIF

SINIFLAR = ["normal", "dengesizlik", "eksen_kaciklik"]
FOLD_SAYISI = 5
EPOCH = 30
BATCH = 64
LR = 1e-3
TOHUMLAR = (0, 1, 2)

cihaz = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.deterministic = True         # ayni tohum -> ayni sonuc (biraz yavaslatabilir)
torch.backends.cudnn.benchmark = False
SONUC_AKTIF.mkdir(parents=True, exist_ok=True)

# ---- Veri ve hizalama kontrolleri -------------------------------------------
print(f"PROTOKOL: {PROTOKOL}  (fold dosyasi: {FOLD_CSV}, sonuclar: {SONUC_AKTIF})")
meta = pd.read_csv(MFD_ISLENMIS / FOLD_CSV)
pencere = pd.read_csv(MFD_ISLENMIS / "pencere_mfd.csv")
assert len(meta) == len(pencere)
assert (meta["dosya"].to_numpy() == pencere["dosya"].to_numpy()).all() and \
       (meta["pencere_no"].to_numpy() == pencere["pencere_no"].to_numpy()).all(), \
       "fold dosyasi ile X_5khz_mfd.npy'nin satir sirasi farkli"
y = np.array([SINIFLAR.index(s) for s in meta["sinif"]])
roller = [meta[f"fold{k}"].to_numpy() for k in range(FOLD_SAYISI)]

# Tum veri float32 olarak RAM'de (~530 MB). Pencere ve kanal basina ortalama cikarilir
# (RF/SVM'deki ozellik cikariminin ilk adimi, Brito'daki 16 ile ayni). Genlik normalize EDILMEZ.
Xc = np.array(np.load(MFD_ISLENMIS / "X_5khz_mfd.npy"), dtype=np.float32)
assert Xc.shape[0] == len(meta)
Xc -= Xc.mean(axis=-1, keepdims=True, dtype=np.float64).astype(np.float32)
Xt = torch.from_numpy(Xc)
n, kanal_sayisi, uzunluk = Xt.shape
print(f"Cihaz: {cihaz} | veri: {tuple(Xt.shape)} | siniflar: {SINIFLAR}\n", flush=True)


def kanal_std(idx):
    """Sadece EGITIM pencerelerinden kanal basina std (test bilgisi sizmaz). Pencereler
    ortalamasiz oldugu icin std = RMS; parca parca hesaplanir (RAM'de kopya olusmasin)."""
    toplam = torch.zeros(kanal_sayisi, dtype=torch.float64)
    sayi = 0
    for i in range(0, len(idx), 512):
        p = Xt[idx[i:i + 512]].double()
        toplam += (p ** 2).sum(dim=(0, 2))
        sayi += p.shape[0] * p.shape[2]
    return ((toplam / sayi).sqrt().float() + 1e-8).view(1, -1, 1)


class AltiKanalCNN(nn.Module):
    """16'daki DortKanalCNN ile ayni mimari; girdi 6 kanal, cikti 3 sinif.
    5000 -> 1250 -> 312 -> 156 -> 78, sonra global ortalama havuzlama + tek dogrusal katman."""

    def __init__(self, giris_kanal=6, sinif_sayisi=3,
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
        param = sum(p.numel() for p in self.parameters())
        mac, uz, c_giris = 0, N, self.giris_kanal
        for c, h in zip(self.kanallar, self.havuz):
            mac += uz * c * c_giris * self.k
            uz //= h
            c_giris = c
        mac += c_giris * self.sinif_sayisi
        return param, mac


def olasilik_et(model, idx, sd):
    """Her test penceresi icin 3 sinifin softmax olasiliklari (n_test, 3)."""
    model.eval()
    cikti = []
    with torch.no_grad():
        for i in range(0, len(idx), 512):
            xb = Xt[idx[i:i + 512]].to(cihaz) / sd.to(cihaz)
            cikti.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(cikti)


def egit_degerlendir(egitim, sinav, sd, tohum):
    """Bir fold + bir tohum: modeli egitir, test pencereleri icin sinif olasiliklarini dondurur."""
    torch.manual_seed(tohum)
    uretec = torch.Generator().manual_seed(tohum)
    egitim_idx = torch.from_numpy(np.flatnonzero(egitim))
    sinav_idx = torch.from_numpy(np.flatnonzero(sinav))
    ytr = torch.from_numpy(y[egitim_idx.numpy()])

    model = AltiKanalCNN(kanal_sayisi, len(SINIFLAR)).to(cihaz)
    agirlik = len(ytr) / (len(SINIFLAR) * np.bincount(ytr.numpy(), minlength=len(SINIFLAR)))
    kayip = nn.CrossEntropyLoss(weight=torch.tensor(agirlik, dtype=torch.float32, device=cihaz))
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sd_c = sd.to(cihaz)

    for _ in range(EPOCH):
        model.train()
        sira = torch.randperm(len(egitim_idx), generator=uretec)
        for i in range(0, len(sira), BATCH):
            b = sira[i:i + BATCH]
            xb = Xt[egitim_idx[b]].to(cihaz) / sd_c
            yb = ytr[b].to(cihaz)
            opt.zero_grad()
            kayip(model(xb), yb).backward()
            opt.step()
    return olasilik_et(model, sinav_idx, sd)


# ---- Ana dongu ----------------------------------------------------------------
param, mac = AltiKanalCNN(kanal_sayisi, len(SINIFLAR)).maliyet(uzunluk)
print(f"Model: {param} parametre, ~{mac / 1e6:.1f} M MAC / pencere\n", flush=True)

OOF = np.zeros((len(TOHUMLAR), n, len(SINIFLAR)), dtype=np.float32)
doldu = np.zeros(n, dtype=bool)
kat_satirlari, fold_acc, fold_bal, fold_f1 = [], [], [], []
t0 = time.time()
for k in range(FOLD_SAYISI):
    egitim = roller[k] == "egitim"
    sinav = roller[k] == "test"
    assert not (egitim & sinav).any(), f"fold {k}: egitim ve test cakisiyor"
    assert not doldu[sinav].any(), f"fold {k}: bazi pencereler birden fazla katta test olmus"
    sd = kanal_std(torch.from_numpy(np.flatnonzero(egitim)))
    gercek = y[sinav]
    acc_t, bal_t, f1_t, duy_t = [], [], [], []
    for s_i, t in enumerate(TOHUMLAR):
        olasilik = egit_degerlendir(egitim, sinav, sd, t)
        OOF[s_i, sinav] = olasilik
        tahmin = olasilik.argmax(1)
        acc_t.append((tahmin == gercek).mean())
        bal_t.append(balanced_accuracy_score(gercek, tahmin))
        f1_t.append(f1_score(gercek, tahmin, average="macro", labels=range(3), zero_division=0))
        duy_t.append([np.mean(tahmin[gercek == c] == c) for c in range(3)])
    doldu[sinav] = True
    fold_acc.append(np.mean(acc_t))
    fold_bal.append(np.mean(bal_t))
    fold_f1.append(np.mean(f1_t))
    duy = np.mean(duy_t, axis=0)
    kat_satirlari.append({"kat": k, "dogruluk": fold_acc[-1], "dengeli_dogruluk": fold_bal[-1],
                          "makro_f1": fold_f1[-1],
                          **{f"duyarlilik_{SINIFLAR[c]}": duy[c] for c in range(3)}})
    print(f"Kat {k} bitti: dogruluk {fold_acc[-1]:.3f} (tohumlar: {np.round(acc_t, 3)}) | "
          f"normal duyarliligi {duy[0]:.2f} | gecen sure {time.time() - t0:.0f} sn", flush=True)
assert doldu.all(), "bazi pencereler hicbir katta test olmamis"

# ---- Rapor (24 ile ayni bicim) ---------------------------------------------------
tahmin_s = OOF.argmax(axis=2)                                         # (tohum, n)
cm = sum(confusion_matrix(y, t, labels=range(3)) for t in tahmin_s) / len(TOHUMLAR)
kes, duy_h = cm.diagonal() / cm.sum(axis=0), cm.diagonal() / cm.sum(axis=1)
f1s = 2 * kes * duy_h / (kes + duy_h)

print(f"\n=== CNN (6 kanal, 5 kHz) | PROTOKOL {PROTOKOL} ===")
print("Kat basina dogruluk      :", np.round(fold_acc, 3))
print(f"Dogruluk                 : {np.mean(fold_acc):.3f} +- {np.std(fold_acc):.3f}")
print(f"Dengeli dogruluk         : {np.mean(fold_bal):.3f} +- {np.std(fold_bal):.3f}")
print(f"Makro-F1                 : {np.mean(fold_f1):.3f} +- {np.std(fold_f1):.3f}")
print("(tohum ortalamasi)")
print(pd.DataFrame(cm.round(0).astype(int), index=SINIFLAR, columns=SINIFLAR))
print("Sinif bazinda (birlestirilmis): kesinlik", np.round(kes, 3), "duyarlilik", np.round(duy_h, 3),
      "F1", np.round(f1s, 3))

dogru = pd.DataFrame({"grup": meta["grup"], "dogru": (tahmin_s == y[None]).mean(axis=0)})
gt = dogru.groupby("grup")["dogru"].mean().sort_values()
print("En zor 5 grup (dogruluk):", ", ".join(f"{g}: {v:.2f}" for g, v in gt.head(5).items()))
print("\nKarsilastirma icin 24'teki RF/SVM sonuclari results klasorunde (mfd_baseline_ozet.csv).")

pd.DataFrame([{"model": "CNN", "protokol": PROTOKOL, "parametre": param, "mac": mac,
               "dogruluk": f"{np.mean(fold_acc):.3f} +- {np.std(fold_acc):.3f}",
               "dengeli_dogruluk": f"{np.mean(fold_bal):.3f} +- {np.std(fold_bal):.3f}",
               "makro_f1": f"{np.mean(fold_f1):.3f} +- {np.std(fold_f1):.3f}"}]
             ).to_csv(SONUC_AKTIF / "mfd_cnn_ozet.csv", index=False)
pd.DataFrame(kat_satirlari).round(3).to_csv(SONUC_AKTIF / "mfd_cnn_kat.csv", index=False)
pd.DataFrame({"sinif": SINIFLAR, "kesinlik": kes.round(3), "duyarlilik": duy_h.round(3),
              "f1": f1s.round(3), "destek": cm.sum(axis=1).round(0).astype(int)}
             ).to_csv(SONUC_AKTIF / "mfd_cnn_sinif.csv", index=False)
gt.round(3).rename("dogruluk").to_csv(SONUC_AKTIF / "mfd_cnn_grup.csv")
np.savez_compressed(SONUC_AKTIF / "mfd_cnn_tahminler.npz", olasilik=OOF, y=y,
                    siniflar=np.array(SINIFLAR))
print(f"\nKaydedildi ({SONUC_AKTIF}): mfd_cnn_ozet/kat/sinif/grup.csv, mfd_cnn_tahminler.npz")