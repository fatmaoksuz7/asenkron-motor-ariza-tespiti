import pandas as pd
from config import VERI_DIZINI, PROJE_DIZINI

ETIKET_HARITASI = {
    "Normal Condition": "normal",
    "Unbalance": "dengesizlik",
    "Looseness": "gevseklik",
    "Misalignment": "eksen_kaciklik",
}

satirlar = []
for klasor in sorted(VERI_DIZINI.iterdir()):
    if not klasor.is_dir():
        continue
    if not klasor.name.startswith("Test ") or "_" not in klasor.name:
        print("Atlandi:", klasor.name)
        continue
    test_adi, sinif_adi = klasor.name.split("_", 1)
    test_no = int(test_adi.split()[1])
    sinif = ETIKET_HARITASI[sinif_adi]
    for sira, dosya in enumerate(sorted(klasor.glob("*.npy"))):
        satirlar.append({
            "dosya": str(dosya.relative_to(VERI_DIZINI)),
            "test_no": test_no,
            "sinif": sinif,
            "sira": sira,
        })

tablo = pd.DataFrame(satirlar)

islenmis = PROJE_DIZINI / "data" / "processed"
islenmis.mkdir(parents=True, exist_ok=True)
tablo.to_csv(islenmis / "envanter.csv", index=False)

print(tablo.shape)
print(tablo.groupby(["sinif", "test_no"]).size())