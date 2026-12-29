import sys, platform
import numpy, scipy, sklearn, pandas, matplotlib, torch

# Yazılım sürümleri: raporda "Python x ile scikit-learn y..." diye yazılacak
print("Python      :", sys.version.split()[0])
print("scikit-learn:", sklearn.__version__)
print("PyTorch     :", torch.__version__)
print("SciPy       :", scipy.__version__)
print("NumPy       :", numpy.__version__)
print("pandas      :", pandas.__version__)
print("matplotlib  :", matplotlib.__version__)

# Donanım: CNN'in hangi cihazda eğitildiğini anlamak için
print("İşletim sis.:", platform.platform())
print("İşlemci     :", platform.processor())
print("GPU var mı  :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU         :", torch.cuda.get_device_name(0))