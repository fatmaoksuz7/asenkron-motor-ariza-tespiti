from pathlib import Path

PROJE_DIZINI = Path(__file__).resolve().parent.parent
VERI_DIZINI = PROJE_DIZINI / "data" / "raw" / "brito"
SONUC_DIZINI = PROJE_DIZINI / "results"

ORNEKLEME_HIZI = 25000
KANAL_ADLARI = ["dikey_kasnak", "yatay_kasnak", "dikey_disk", "yatay_disk"]

CEKIM = 5
DONUS_HZ = 21.5
MOTOR_HZ = DONUS_HZ * 80 / 60