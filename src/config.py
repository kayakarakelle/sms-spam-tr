"""
config.py — Projenin bütün ayarları tek yerde.

Diğer dosyalar dosya yolu, sütun adı veya seed gibi bilgileri kendileri yazmaz,
buradan okur. Bir ayar değişirse sadece bu dosyayı düzenleriz.
"""

from pathlib import Path  # Dosya yollarıyla işletim sisteminden bağımsız çalışmayı sağlar (Windows "\" / Linux "/")

# ---------------------------------------------------------------------------
# DOSYA YOLLARI
# ---------------------------------------------------------------------------

# __file__ = bu dosyanın (config.py) yolu.
# .resolve() onu tam yola çevirir: C:\dev\sms-spam-tr\src\config.py
# .parent bir üst klasöre çıkar: ...\src → bir .parent daha: proje kökü.
# Böylece proje hangi bilgisayarda, hangi klasörde olursa olsun yollar doğru hesaplanır.
ROOT_DIR = Path(__file__).resolve().parent.parent

# Path nesnelerinde "/" operatörü yolları birleştirir. Windows'ta da çalışır,
# pathlib arka planda doğru ayırıcıyı (\) kendisi kullanır.
DATA_RAW = ROOT_DIR / "data" / "raw" / "TurkishSMSCollection.csv"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
TRAIN_FILE = DATA_PROCESSED_DIR / "train.csv"  # data.py bir kez ayırıp buraya yazacak
VAL_FILE = DATA_PROCESSED_DIR / "val.csv"      # Ayar seçimi buna bakarak yapılır (test'e asla bakılmaz)
TEST_FILE = DATA_PROCESSED_DIR / "test.csv"    # İki model de AYNI test setiyle ölçülecek
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

# ---------------------------------------------------------------------------
# HAM VERİNİN YAPISI
# ---------------------------------------------------------------------------

CSV_SEPARATOR = ";"          # Bu veri setinde ayırıcı noktalı virgül
TEXT_COLUMN = "Message"      # Mesaj metninin bulunduğu sütun
RAW_LABEL_COLUMN = "Group"   # Ham etiket sütunu: 1 = Spam, 2 = Normal

# Ham etiketleri ML geleneğine çeviriyoruz: yakalamak istediğimiz sınıf (spam) = 1.
# Precision/recall gibi metrikler varsayılan olarak "1" sınıfına göre hesaplanır.
RAW_LABEL_MAP = {1: 1, 2: 0}

LABEL_COLUMN = "label"                  # İşlenmiş veride kullanacağımız etiket sütununun adı
LABEL_NAMES = {0: "normal", 1: "spam"}  # Grafiklerde ve çıktılarda sayı yerine isim göstermek için

# ---------------------------------------------------------------------------
# DENEY AYARLARI
# ---------------------------------------------------------------------------

TEST_SIZE = 0.2    # Tüm verinin %20'si test: en başta ayrılır, en sonda bir kez açılır
VAL_SIZE = 0.1     # Tüm verinin %10'u validation: hiperparametre seçimi için
                   # (Kalan %70 train. data.py bu oranları tüm veriye göre hesaplayacak.)
RANDOM_SEED = 42   # Rastgeleliği sabitler: aynı kod her çalıştığında aynı bölme ve aynı sonuç.

# ---------------------------------------------------------------------------
# NOTLAR (sorularına göre dolduracağız)
# ---------------------------------------------------------------------------
#