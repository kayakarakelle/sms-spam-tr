"""
preprocess.py — Türkçe SMS metinlerini temizler.

İki fonksiyon sunar:
  - clean_text():             Klasik model (TF-IDF + Logistic Regression) için tam temizlik
  - clean_for_transformer():  BERTurk için hafif temizlik (Türkçe karakterler ve büyük/küçük harf korunur)

Bu dosya veri yüklemez, model eğitmez; yalnızca "metin al → temiz metin döndür" işini yapar.
"""

import re  # Regular expressions (düzenli ifadeler): metinde kalıp arayıp değiştirmek için

# ---------------------------------------------------------------------------
# KALIPLAR (REGEX)
# re.compile ile kalıbı bir kez derleyip saklıyoruz. Fonksiyon binlerce mesaj için çağrılacak,
# kalıbı her seferinde yeniden derlemek gereksiz yavaşlık olur.
# ---------------------------------------------------------------------------

# Link kalıbı. Üç biçimi yakalar:
#   http://... veya https://...   →  https?://\S+   ("s?" = s harfi olabilir de olmayabilir de, \S+ = boşluğa kadar her şey)
#   www.ornek.com                 →  www\.\S+        (\. = gerçek nokta karakteri; tek başına "." "herhangi bir karakter" demek)
#   ornek.com/kampanya            →  uzantıya bakarak (.com, .net, .co, .tr ...)
URL_PATTERN = re.compile(
    r"https?://\S+"
    r"|www\.\S+"
    r"|\b(?:[\w-]+\.)+(?:com|net|org|co|tr|biz|info|ly|me)\b(?:/\S*)?"  # (?:...)+ → m.kigili.com gibi alt alan adlarını da yakalar
)

# Bir veya daha fazla rakamdan oluşan dizi: "125", "3838", "05321234567"
NUMBER_PATTERN = re.compile(r"\d+")

# Harf, rakam veya boşluk OLMAYAN her karakter = noktalama ve semboller.
# Python 3'te \w Türkçe harfleri de kapsar (ç, ş, ğ ...), yani onlar silinmez.
PUNCT_PATTERN = re.compile(r"[^\w\s]")

# Birden fazla ardışık boşluk (temizlik sonrası "a   b" gibi durumlar oluşacak)
WHITESPACE_PATTERN = re.compile(r"\s+")

# Türkçe harfleri ASCII karşılıklarına çeviren tablo.
# str.maketrans iki eşit uzunlukta metin alır: 1. metindeki her karakter, 2. metinde aynı sıradakine dönüşür.
# Şapkalı harfler (â, î, û) de eklendi: "kâr" ve "kar" aynı kelime olsun.
ASCII_FOLD_TABLE = str.maketrans("çğıöşüâîû", "cgiosuaiu")

# Ortak kelimeler: başında/sonunda boşluk var ki komşu kelimeye yapışmasınlar ("bak:http..." → "bak: urltoken ")
URL_TOKEN = " urltoken "
NUM_TOKEN = " numtoken "


# ---------------------------------------------------------------------------
# YARDIMCI FONKSİYON
# ---------------------------------------------------------------------------

def turkish_lower(text: str) -> str:
    """Türkçe kurallarına uygun küçük harfe çevirme."""
    # Python'un lower() fonksiyonu İngilizce kuralıyla çalışır:
    #   "I".lower() → "i"   (Türkçede "ı" olmalı)
    #   "İ".lower() → "i̇"   (i + görünmez birleşik nokta; ekranda "i" gibi görünür ama farklı bir karakterdir!)
    # Bu iki harfi lower()'dan ÖNCE elle düzeltirsek sorun ortadan kalkar.
    text = text.replace("I", "ı").replace("İ", "i")
    return text.lower()


# ---------------------------------------------------------------------------
# ANA FONKSİYONLAR
# ---------------------------------------------------------------------------

def clean_text(text: str, ascii_fold: bool = True) -> str:
    """Klasik model için tam temizlik.

    Sıra önemli: link → sayı → ASCII → noktalama → boşluk.
    Linki önce yakalamazsak içindeki nokta ve "/" işaretleri silinir, link parçalanır.
    """
    # Veride boş hücre (NaN) varsa pandas onu float olarak verir; str metodları çöker.
    # isinstance ile tipi kontrol edip metin değilse boş döndürüyoruz.
    if not isinstance(text, str):
        return ""

    text = turkish_lower(text)
    text = URL_PATTERN.sub(URL_TOKEN, text)    # .sub(yeni, metin): kalıba uyan her yeri "yeni" ile değiştirir
    text = NUMBER_PATTERN.sub(NUM_TOKEN, text)

    if ascii_fold:
        # translate: ASCII_FOLD_TABLE'daki her harfi karşılığıyla değiştirir.
        # Not: "ISTANBUL" turkish_lower'da "ıstanbul" olur, burada "istanbul"a döner.
        # Yani ASCII katlama, büyük harfli yazımlardaki I/İ belirsizliğini de çözüyor.
        text = text.translate(ASCII_FOLD_TABLE)

    text = PUNCT_PATTERN.sub(" ", text)              # Noktalamayı boşlukla değiştir ("merhaba,nasılsın" bitişmesin)
    text = WHITESPACE_PATTERN.sub(" ", text).strip()  # Fazla boşlukları teke indir, baş/son boşlukları sil
    return text


def clean_for_transformer(text: str) -> str:
    """BERTurk için hafif temizlik.

    BERTurk düzgün Türkçe metinlerle önceden eğitildi; Türkçe karakterleri, büyük/küçük harfi ve
    noktalamayı kendisi anlamlandırabilir. Bu yüzden sadece link ve sayıları normalleştiriyoruz.
    """
    if not isinstance(text, str):
        return ""
    text = URL_PATTERN.sub(URL_TOKEN, text)
    text = NUMBER_PATTERN.sub(NUM_TOKEN, text)
    return WHITESPACE_PATTERN.sub(" ", text).strip()


# ---------------------------------------------------------------------------
# HIZLI KONTROL
# Bu blok sadece dosya doğrudan çalıştırılınca (python -m src.preprocess) çalışır.
# Başka bir dosya "from src.preprocess import clean_text" dediğinde ÇALIŞMAZ.
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import pandas as pd
    from src import config

    df = pd.read_csv(config.DATA_RAW, sep=config.CSV_SEPARATOR, encoding="utf-8")

    # Gerçek veriden rastgele 8 mesaj (seed sabit → her çalıştırmada aynı 8 mesaj)
    sample = df.sample(8, random_state=config.RANDOM_SEED)

    for raw, group in zip(sample[config.TEXT_COLUMN], sample["GroupText"]):
        print(f"[{group}]")
        print(f"  HAM        : {raw}")
        print(f"  KLASİK     : {clean_text(raw)}")
        print(f"  TRANSFORMER: {clean_for_transformer(raw)}")
        print()


# ---------------------------------------------------------------------------
# NOTLAR (sorularına göre dolduracağız)
# ---------------------------------------------------------------------------
#
# [İleride denenecek] "!" işaretini silmek yerine özel bir kelimeye çevirmek spam tespitini iyileştirir mi?