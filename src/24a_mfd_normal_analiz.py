"""24a - MAFAULDA normal sinifi hata analizi: hata hiza mi bagli?

24'te RF normal pencerelerin sadece %45'ini yakaladi (SVM %83). En zor gruplar normal hiz
bloklariydi (blok0, blok6-9). Bu script her NORMAL DOSYA icin su soruyu cevaplar:
  - dosyanin hizi nedir, hangi katta test edilmis,
  - o katin EGITIMINDEKI normal dosyalarin hiz araligi nedir (dosya bu araligin disinda mi),
  - en yakin egitim normal hizina uzakligi kac Hz,
  - RF ve SVM bu dosyanin pencerelerinin kacini "normal" bulmus.
Boylece hatanin hiz ekstrapolasyonundan mi (egitimde gorulmemis hiz), yoksa ic hizlarda da
mi oldugunu goruruz. Bu bir TEŞHIS: sonucu fold yapisini degistirmek icin kullanmadan once konusuruz.
Girdi: 24_mfd_baseline.py'nin kaydettigi mfd_baseline_tahminler.npz
"""
import numpy as np
import pandas as pd

from config_mfd import FOLD_CSV, MFD_ISLENMIS, PROTOKOL, SONUC_AKTIF as MFD_SONUC

SINIFLAR = ["normal", "dengesizlik", "eksen_kaciklik"]
FOLD_SAYISI = 5

print(f"PROTOKOL: {PROTOKOL}\n")
meta = pd.read_csv(MFD_ISLENMIS / FOLD_CSV)
kayit = np.load(MFD_SONUC / "mfd_baseline_tahminler.npz")
assert list(kayit["siniflar"]) == SINIFLAR
y = np.array([SINIFLAR.index(s) for s in meta["sinif"]])
assert (kayit["y"] == y).all(), "24'teki satir sirasi ile fold dosyasi uyusmuyor"

satirlar = []
for dosya, g in meta[meta["sinif"] == "normal"].groupby("dosya"):
    idx = g.index.to_numpy()
    k = [kk for kk in range(FOLD_SAYISI) if g[f"fold{kk}"].iloc[0] == "test"][0]
    egit = meta[(meta["sinif"] == "normal") & (meta[f"fold{k}"] == "egitim")]["donus_hz"]
    hiz = float(g["donus_hz"].iloc[0])
    satir = {"hiz_hz": round(hiz, 1), "grup": g["grup"].iloc[0], "kat": k,
             "egitim_normal_hizlari": f"{egit.min():.0f}-{egit.max():.0f}",
             "kapsam_ici": bool(egit.min() <= hiz <= egit.max()),
             "en_yakin_egitim_hz": round(float(np.abs(egit.unique() - hiz).min()), 1)}
    for vk in ("v66", "v66hiz"):
        for mk in ("RF", "SVM"):
            satir[f"{mk}_{vk}"] = round(float(np.mean(kayit[f"{vk}__{mk}__tahmin"][idx] == 0)), 2)
    satirlar.append(satir)

df = pd.DataFrame(satirlar).sort_values("hiz_hz").reset_index(drop=True)
df.to_csv(MFD_SONUC / "mfd_normal_analiz.csv", index=False)

print("Normal dosyalar, hiz sirasina gore (RF/SVM = dosyanin pencerelerinden 'normal' bulunan oran):\n")
print(df[["hiz_hz", "grup", "kat", "egitim_normal_hizlari", "kapsam_ici", "en_yakin_egitim_hz",
          "RF_v66", "SVM_v66"]].to_string())

print("\n=== Ozet (66 ozellik) ===")
for mk in ("RF_v66", "SVM_v66"):
    ic, dis = df[df["kapsam_ici"]], df[~df["kapsam_ici"]]
    print(f"{mk}: egitim hiz araligi ICINDEKI dosyalar ({len(ic)}): ortalama {ic[mk].mean():.2f}"
          + (f"  |  DISINDAKI dosyalar ({len(dis)}): ortalama {dis[mk].mean():.2f}" if len(dis) else
             "  |  disinda dosya yok"))
    rho = df["hiz_hz"].corr(df[mk], method="spearman")
    print(f"{'':8}hiz ile basari arasi Spearman korelasyonu: {rho:.2f}  (negatif = hiz artinca basari dusuyor)")
    dusuk = df[df[mk] < 0.5]
    print(f"{'':8}yarisindan azini yakaladigi dosya: {len(dusuk)} / {len(df)}, hizlari: "
          f"{dusuk['hiz_hz'].min() if len(dusuk) else '-'} - {dusuk['hiz_hz'].max() if len(dusuk) else '-'} Hz")
print("\nKaydedildi: results/mafaulda/mfd_normal_analiz.csv")