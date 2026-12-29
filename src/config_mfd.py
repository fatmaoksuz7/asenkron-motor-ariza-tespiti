"""MAFAULDA ayarlari. Brito'nun config.py'sine DOKUNMAZ; MAFAULDA scriptleri bunu kullanir."""
from pathlib import Path

PROJE_DIZINI = Path(__file__).resolve().parent.parent

MFD_HAM = PROJE_DIZINI / "data" / "raw" / "mafaulda"          # indirilen csv'ler buraya
MFD_ISLENMIS = PROJE_DIZINI / "data" / "processed_mfd"        # Brito'nun data/processed'indan ayri
MFD_SONUC = PROJE_DIZINI / "results" / "mafaulda"             # Brito sonuclarindan ayri

ORNEKLEME_HIZI = 50000      # Hz (veri seti: 50 kHz, 5 sn, 250.000 ornek)
CEKIM_MFD = 10              # 50 kHz -> 5 kHz (Brito ile ayni bant genisligi: 0-2.5 kHz)
PENCERE_ORNEK = 5000        # 5 kHz'de 1 saniye = 5000 ornek (Brito ile ayni pencere)

# Sutun duzeni (20_mfd_envanter.py ciktisiyla uyumlu): 0 = takometre, 1-6 = ivmeolcerler,
# 7 = mikrofon. Ivmeolcer sirasi veri seti aciklamasina gore: once bir yatagin 3 ekseni, sonra
# digerinin 3 ekseni. [DOGRULA: eksen sirasi ve hangi yatagin "und"/"ovr" oldugu]
TAKOMETRE_SUTUNU = 0
KANAL_SUTUNLARI = [1, 2, 3, 4, 5, 6]
KANAL_ADLARI_MFD = ["und_eksenel", "und_radyal", "und_teget",
                    "ovr_eksenel", "ovr_radyal", "ovr_teget"]

# Donus hizi kaynagi (22 ve 23 kullanir). Hangisinin dogru oldugunu 21a_mfd_hiz_kontrol.py gosterir:
#   "takometre": takometre sutunundan olculen hiz
#   "dosya"    : csv dosya adindaki hiz
HIZ_KAYNAGI = "takometre"

# Degerlendirme protokolu (23, 24, 24a ve sonraki scriptler kullanir). Degistirince 23'u,
# sonra 24'u yeniden calistir; sonuclar ayri klasorlere yazilir, birbirini ezmez.
#   "A": ASIL protokol (onceden belirlendi). Normal sinifin 5'er dosyalik hiz bloklari da
#        StratifiedGroupKFold ile atanir.
#   "B": A'nin sonuclari goruldukten sonra eklenen DUYARLILIK analizi. Arizali dosyalarin katlari
#        A ile AYNI (A'nin fold dosyasindan okunur), SADECE normal hiz bloklari katlara
#        serpistirilir (blok j -> kat j % 5). A ile B arasindaki tek fark normal sinifin atamasidir.
#        B'yi calistirmadan once A ile 23 calistirilmis olmali.
#   "C": ikinci duyarlilik analizi: arizali gruplar A'dan BAGIMSIZ yeni bir bolmeyle atanir
#        (StratifiedGroupKFold sadece arizali dosyalara) + normal bloklar serpistirilir.
#        A'ya gore hem normal hem arizali atama degisir; bolme secimine duyarliligi gosterir.
PROTOKOL = "A"
FOLD_CSV = {"A": "envanter_fold_mfd.csv", "B": "envanter_fold_mfd_B.csv",
            "C": "envanter_fold_mfd_C.csv"}[PROTOKOL]
SONUC_AKTIF = {"A": MFD_SONUC, "B": MFD_SONUC / "protokol_B",
               "C": MFD_SONUC / "protokol_C"}[PROTOKOL]