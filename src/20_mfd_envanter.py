"""20 - MAFAULDA envanteri: klasor yapisini tarar, sinif / siddet / hiz bilgisini cikarir.

Bu script veriyi DEGISTIRMEZ, sadece okur. Amac: sonraki adimlarda (hazirlik, foldlar)
klasor yapisini TAHMIN etmek yerine gercek yapiya gore kod yazabilmek.

Beklenen yerlesim:  data/raw/mafaulda/<sinif>/[<siddet>/]<dosya>.csv
Ornek:              data/raw/mafaulda/imbalance/6g/12.288.csv
"""
import numpy as np
import pandas as pd

from config_mfd import MFD_HAM, MFD_ISLENMIS

MFD_ISLENMIS.mkdir(parents=True, exist_ok=True)

dosyalar = sorted(MFD_HAM.rglob("*.csv"))
assert dosyalar, f"{MFD_HAM} altinda csv bulunamadi. Veriyi buraya cikardin mi?"

satirlar = []
for d in dosyalar:
    goreli = d.relative_to(MFD_HAM).parts            # ('imbalance', '6g', '12.288.csv')
    sinif = goreli[0]                                # ilk klasor = sinif
    siddet = "/".join(goreli[1:-1]) or "-"           # aradaki klasorler = siddet / alt tur
    try:
        hiz = float(d.stem)                          # dosya adi hiz bilgisi tasiyor olmali
    except ValueError:
        hiz = np.nan
    satirlar.append({"yol": d.relative_to(MFD_HAM).as_posix(), "sinif": sinif,
                     "siddet": siddet, "hiz_dosya_adi": hiz})
env = pd.DataFrame(satirlar)
env.to_csv(MFD_ISLENMIS / "envanter_mfd.csv", index=False)

print(f"Toplam csv: {len(env)}  (tum veri setinde 1951 olmali)\n")
print("Sinif basina dosya sayisi:")
print(env.groupby("sinif").size().to_string())
print("\nBeklenen (veri seti makalesi): normal 49, imbalance 333, horizontal-misalignment 197,")
print("vertical-misalignment 301, underhang 558, overhang 513. Sadece indirdiklerin gelir.\n")

print("Sinif / siddet bazinda dosya sayisi ve dosya adindaki hiz araligi:")
ozet = env.groupby(["sinif", "siddet"])["hiz_dosya_adi"].agg(["count", "min", "max"])
print(ozet.to_string())
print(f"\nDosya adindan hiz okunamayan dosya: {int(env['hiz_dosya_adi'].isna().sum())}")

# Her sinifin ilk dosyasini ac: sekil ve sutun istatistikleri (hangi sutun ne, buradan anlasilir)
print("\nSinif basina ilk dosyanin yapisi:")
for sinif, grup in env.groupby("sinif"):
    yol = grup["yol"].iloc[0]
    x = (pd.read_csv(MFD_HAM / yol, header=None)
         .apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float))
    print(f"\n{sinif}: {yol}  sekil = {x.shape}  (beklenen ~250000 x 8)  NaN: {int(np.isnan(x).sum())}")
    print("  sutun ort :", np.round(np.nanmean(x, axis=0), 4))
    print("  sutun std :", np.round(np.nanstd(x, axis=0), 4))
    print("  sutun min :", np.round(np.nanmin(x, axis=0), 3))
    print("  sutun max :", np.round(np.nanmax(x, axis=0), 3))
print("\nTakometre sutunu, iki seviyeli (sifir / yuksek) darbe dizisi gibi gorunen sutundur.")