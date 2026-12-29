# Asenkron Motorlarda Titreşim Tabanlı Arıza Tespiti

Bitirme çalışması kodları (Rastgele Orman, SVM, 1B-CNN).

## Veri
Veri setleri depoda yoktur, kaynağından indirilmelidir:
- Brito: Mendeley Data, doi 10.17632/zx8pfhdtnb.3
- MAFAULDA: http://www02.smt.ufrj.br/~offshore/mfs/page_01.html

Klasör yolları config.py ve config_mfd.py dosyalarındadır.

## Kurulum
Python 3.11. PyTorch 2.5.1 (CUDA 12.1) pytorch.org üzerinden kurulmalı,
diğer paketler requirements.txt dosyasındadır.

## Çalıştırma
Betikler src klasöründedir ve numara sırasıyla çalıştırılır.
05–17 ve 27–32 arası çoğunlukla Brito, 20–26 ve 31 MAFAULDA içindir.
Protokol B ve C için config_mfd.py içindeki PROTOKOL değiştirilir.