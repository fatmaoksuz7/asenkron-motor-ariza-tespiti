"""23 - MAFAULDA foldlari: GRUP bazli, sizintisiz 5-fold. Brito'daki 06_foldlar.py'nin karsiligi.

Neden grup? Her csv bagimsiz bir 5 sn'lik kayit, ama ayni siddetin komsu hizlardaki (1 Hz farkli)
dosyalari neredeyse ayni sinyali verir. Dosya bazli bolersek Brito'da engelledigimiz sizinti geri gelir.
Bu yuzden:
  - dengesizlik / eksen kaciklik: grup = alt sinif + siddet (ornek: imbalance/10g). Bir siddetin
    TUM hizlari ayni katta olur.
  - normal: siddet yok; hiza gore siralanip NORMAL_BLOK ardisik dosyalik bloklara bolunur,
    her blok bir grup.
Ayni dosyanin 5 penceresi her zaman ayni katta. StratifiedGroupKFold siniflari katlara dengeler.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from config_mfd import FOLD_CSV, HIZ_KAYNAGI, MFD_ISLENMIS, PROTOKOL

FOLD_SAYISI = 5
NORMAL_BLOK = 5          # normal sinifta ardisik 5 hiz = 1 grup (~10 blok)
TOHUM_DENEME = 200       # en dengeli bolmeyi bulmak icin denenen rastgele tohum sayisi

print(f"PROTOKOL: {PROTOKOL}  ->  {FOLD_CSV}")
meta = pd.read_csv(MFD_ISLENMIS / "pencere_mfd.csv")
# normal sinifin hiz bloklari, 22 ile AYNI hiz kaynagina gore siralanir
meta["donus_hz"] = meta[{"takometre": "hiz_takometre", "dosya": "hiz_dosya_adi"}[HIZ_KAYNAGI]]

# --- dosya bazli tablo ve gruplar -------------------------------------------
dosya = meta.drop_duplicates("dosya")[["dosya", "sinif", "alt_sinif", "siddet", "donus_hz"]].copy()
dosya = dosya.reset_index(drop=True)
dosya["grup"] = dosya["alt_sinif"] + "/" + dosya["siddet"]
normal = dosya["sinif"] == "normal"
sira = dosya.loc[normal, "donus_hz"].rank(method="first").astype(int) - 1       # 0..48
dosya.loc[normal, "grup"] = "normal/blok" + (sira // NORMAL_BLOK).astype(str)

print("Grup sayisi (sinif bazinda):")
print(dosya.groupby("sinif")["grup"].nunique().to_string())

# --- katlari ata (protokole gore) ---------------------------------------------
pencere_sayisi = meta.groupby("dosya").size().reindex(dosya["dosya"]).to_numpy()
siniflar = sorted(dosya["sinif"].unique())
normal_idx = np.flatnonzero(normal.to_numpy())
normal_kat = (sira // NORMAL_BLOK).to_numpy() % FOLD_SAYISI      # serpistirilmis atama: blok j -> kat j % 5


def kat_payi(katlar):
    """Katlarda sinif basina test pencere payi; her katin testinde VE egitiminde uc sinif da var mi?"""
    pay = np.zeros((FOLD_SAYISI, len(siniflar)))
    gecerli = True
    for k in range(FOLD_SAYISI):
        for j, s in enumerate(siniflar):
            sinif_maske = (dosya["sinif"] == s).to_numpy()
            test_say = pencere_sayisi[sinif_maske & (katlar == k)].sum()
            egit_say = pencere_sayisi[sinif_maske & (katlar != k)].sum()
            if test_say == 0 or egit_say == 0:
                gecerli = False
            pay[k, j] = test_say / pencere_sayisi[sinif_maske].sum()
    return gecerli, pay


if PROTOKOL == "B":
    # B: arizali dosyalarin katlari A ile AYNI (A'nin fold dosyasindan okunur). SADECE normal hiz
    # bloklari serpistirilir. Boylece A ile B arasindaki fark yalnizca normal sinifin atamasidir.
    a = pd.read_csv(MFD_ISLENMIS / "envanter_fold_mfd.csv").drop_duplicates("dosya").set_index("dosya")
    a_kat = {d: [k for k in range(FOLD_SAYISI) if a.loc[d, f"fold{k}"] == "test"][0] for d in a.index}
    katlar = dosya["dosya"].map(a_kat).to_numpy().astype(int)
    katlar[normal_idx] = normal_kat
    gecerli, pay = kat_payi(katlar)
    assert gecerli, "B: bir katin testinde veya egitiminde bir sinif yok"
    tohum, skor = "A'dan kopyalandi", float(pay.std(axis=0).sum())
else:
    # A: tum dosyalar StratifiedGroupKFold ile.
    # C: normal bloklar serpistirilir (sabit), StratifiedGroupKFold SADECE arizali dosyalara uygulanir;
    #    arizali gruplarin kat atamasi A'dan BAGIMSIZ yeni bir bolmedir.
    alt = np.arange(len(dosya)) if PROTOKOL == "A" else np.flatnonzero(~normal.to_numpy())
    en_iyi = None
    for tohum in range(TOHUM_DENEME):
        sgkf = StratifiedGroupKFold(n_splits=FOLD_SAYISI, shuffle=True, random_state=tohum)
        katlar = np.full(len(dosya), -1)
        if PROTOKOL == "C":
            katlar[normal_idx] = normal_kat
        for k, (_, test_idx) in enumerate(sgkf.split(np.zeros(len(alt)), dosya["sinif"].iloc[alt],
                                                      dosya["grup"].iloc[alt])):
            katlar[alt[test_idx]] = k
        gecerli, pay = kat_payi(katlar)
        if not gecerli:
            continue
        skor = pay.std(axis=0).sum()              # sinif basina katlar arasi pay sapmasi (kucuk = dengeli)
        if en_iyi is None or skor < en_iyi[0]:
            en_iyi = (skor, tohum, katlar.copy(), pay)
    assert en_iyi is not None, "Gecerli bolme bulunamadi: bir sinifin grup sayisi 5'ten az olabilir"
    skor, tohum, katlar, pay = en_iyi
dosya["kat"] = katlar
print(f"\nSecilen tohum: {tohum} (denge skoru {skor:.3f}, kucuk = daha dengeli)")

# --- pencere duzeyine tasi ----------------------------------------------------
meta = meta.merge(dosya[["dosya", "grup", "kat"]], on="dosya", how="left")
for k in range(FOLD_SAYISI):
    meta[f"fold{k}"] = np.where(meta["kat"] == k, "test", "egitim")

# --- dogrulama: sizinti yok mu? ------------------------------------------------
for k in range(FOLD_SAYISI):
    test_gruplar = set(meta.loc[meta["kat"] == k, "grup"])
    egitim_gruplar = set(meta.loc[meta["kat"] != k, "grup"])
    assert not (test_gruplar & egitim_gruplar), f"kat {k}: ayni grup hem egitimde hem testte"
    test_dosyalar = set(meta.loc[meta["kat"] == k, "dosya"])
    egitim_dosyalar = set(meta.loc[meta["kat"] != k, "dosya"])
    assert not (test_dosyalar & egitim_dosyalar), f"kat {k}: ayni dosya iki tarafta"
print("Kontrol gecti: hicbir grup/dosya hem egitimde hem testte degil.")

# --- ozet ----------------------------------------------------------------------
print("\nKat basina TEST pencere sayisi (sinif bazinda):")
tablo = meta[meta["kat"].notna()].pivot_table(index="kat", columns="sinif", values="dosya",
                                              aggfunc="count", fill_value=0)
tablo["toplam"] = tablo.sum(axis=1)
print(tablo.to_string())
print("\nKat basina test gruplari:")
for k in range(FOLD_SAYISI):
    gr = sorted(set(meta.loc[meta["kat"] == k, "grup"]))
    print(f"  kat {k}: {', '.join(gr)}")

meta.drop(columns=["kat"]).to_csv(MFD_ISLENMIS / FOLD_CSV, index=False)
print(f"\nKaydedildi: {FOLD_CSV}")