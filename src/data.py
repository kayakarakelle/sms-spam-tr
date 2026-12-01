"""
data.py — Ham veriyi yükler, temizler, ayıklar ve train / validation / test olarak böler.

Bir kez çalıştırılır:  python -m src.data
Çıktılar: data/processed/train.csv, val.csv, test.csv
Diğer dosyalar veriyi load_processed() ile buradan okur; bölmeyi kendileri tekrar yapmaz.
"""

import pandas as pd
from sklearn.model_selection import train_test_split  # scikit-learn'ün hazır rastgele bölme fonksiyonu

from src import config
from src.preprocess import clean_text, clean_for_transformer

LABEL = config.LABEL_COLUMN  # Kısa yazmak için: "label"


def load_raw() -> pd.DataFrame:
    """Ham CSV'yi olduğu gibi okur."""
    # keep_default_na=False: pandas "NA", "null" gibi metinleri boş hücre SANMASIN.
    # Aksi hâlde içeriği "NA" olan bir SMS sessizce kaybolur.
    return pd.read_csv(
        config.DATA_RAW,
        sep=config.CSV_SEPARATOR,
        encoding="utf-8",
        keep_default_na=False,
    )


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Etiketleri çevirir, iki temiz metin sütunu ekler, sorunlu satırları ayıklar."""
    df = pd.DataFrame({
        "message": raw[config.TEXT_COLUMN],
        # .map(sözlük): her değeri sözlükteki karşılığıyla değiştirir → 1 (Spam) → 1, 2 (Normal) → 0.
        # Sözlükte olmayan bir değer gelirse NaN olur; bunu hemen aşağıda yakalıyoruz.
        LABEL: raw[config.RAW_LABEL_COLUMN].map(config.RAW_LABEL_MAP),
    })

    # Beklenmedik bir etiket varsa sessizce devam etmek yerine hata verip duruyoruz.
    # Veri hatasını en başta yakalamak, model sonuçlarında aramaktan çok daha kolay.
    if df[LABEL].isna().any():
        raise ValueError("RAW_LABEL_MAP'te olmayan etiket bulundu, ham veriyi kontrol et.")
    df[LABEL] = df[LABEL].astype(int)

    # .apply(fonksiyon): fonksiyonu sütundaki her satıra tek tek uygular.
    df["text_classic"] = df["message"].apply(clean_text)
    df["text_transformer"] = df["message"].apply(clean_for_transformer)

    n_start = len(df)

    # 1) Temizlik sonrası boş kalan mesajlar (sadece emoji/noktalamadan oluşanlar) model için anlamsız
    df = df[df["text_classic"] != ""]
    n_after_empty = len(df)

    # 2) Çelişkili etiketler: aynı temiz metin hem spam hem normal olarak etiketlenmişse ikisini de çıkar.
    #    groupby(metin)[etiket].nunique() → her metin için kaç FARKLI etiket var? 1'den fazlaysa çelişki.
    label_counts = df.groupby("text_classic")[LABEL].nunique()
    conflicting = label_counts[label_counts > 1].index
    df = df[~df["text_classic"].isin(conflicting)]  # ~ = "değil": çelişkili OLMAYANLARI tut
    n_after_conflict = len(df)

    # 3) Tekrarlar: temiz metni aynı olanlardan yalnızca ilkini tut.
    #    Temiz metne bakıyoruz ki sadece linki/kodu farklı aynı kampanya mesajları da tekrar sayılsın.
    #    Tekrarları BÖLMEDEN ÖNCE silmek şart: yoksa bir kopya train'e, biri test'e düşer (veri sızıntısı).
    df = df.drop_duplicates(subset="text_classic", keep="first")
    n_final = len(df)

    print(f"Başlangıç                 : {n_start}")
    print(f"Boş metin silindi         : -{n_start - n_after_empty}")
    print(f"Çelişkili etiket silindi  : -{n_after_empty - n_after_conflict}")
    print(f"Tekrar silindi            : -{n_after_conflict - n_final}")
    print(f"Kalan                     : {n_final}\n")

    # Satır silince index'te boşluklar oluşur (0, 1, 5, 9...); reset_index ile 0'dan yeniden numaralandırıyoruz.
    return df.reset_index(drop=True)


def split(df: pd.DataFrame):
    """Önce test'i, sonra kalan kısımdan validation'ı ayırır. stratify ile spam oranı her parçada korunur."""
    # 1. aşama: tüm verinin %20'si → test (kasaya kilitlenir)
    train_val, test = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        stratify=df[LABEL],             # spam/normal oranını test'te de aynı tut
        random_state=config.RANDOM_SEED,
    )

    # 2. aşama: validation tüm verinin %10'u olmalı ama kalan %80'den ayırıyoruz → 0.10 / 0.80 = 0.125
    val_ratio = config.VAL_SIZE / (1 - config.TEST_SIZE)
    train, val = train_test_split(
        train_val,
        test_size=val_ratio,
        stratify=train_val[LABEL],
        random_state=config.RANDOM_SEED,
    )
    return train, val, test


def load_processed(name: str) -> pd.DataFrame:
    """Diğer dosyalar bölünmüş veriyi buradan okur: load_processed("train") / ("val") / ("test")"""
    paths = {"train": config.TRAIN_FILE, "val": config.VAL_FILE, "test": config.TEST_FILE}
    # Burada da keep_default_na=False: temiz metni "nan" olan bir mesaj boş hücreye dönüşmesin
    return pd.read_csv(paths[name], encoding="utf-8", keep_default_na=False)


def main():
    raw = load_raw()
    df = prepare(raw)
    train, val, test = split(df)

    # parents=True: üst klasörler yoksa onları da oluştur; exist_ok=True: zaten varsa hata verme
    config.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for part, path in [(train, config.TRAIN_FILE), (val, config.VAL_FILE), (test, config.TEST_FILE)]:
        part.to_csv(path, index=False, encoding="utf-8")  # index=False: pandas'ın satır numaralarını dosyaya yazma

    # Stratify'ın çalıştığını kontrol: spam oranı üç parçada da yaklaşık aynı olmalı.
    # label sütunu 0/1 olduğu için ortalaması = spam oranı.
    print(f"{'Parça':<6} {'Mesaj':>6} {'Spam oranı':>11}")
    for name, part in [("train", train), ("val", val), ("test", test)]:
        print(f"{name:<6} {len(part):>6} {part[LABEL].mean():>10.1%}")


if __name__ == "__main__":
    main()