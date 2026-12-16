"Turkish display vocabulary and reversible Turkish numeric input; no scientific keys change."

from __future__ import annotations

import math
import re

import pandas as pd

from shopsense.schema import COUNTS, FEATURES, IDENTIFIERS, MONTHS, NUMERIC, VISITORS, DataError

PAGE_TR = {
    "Executive Overview": "Genel Bakış",
    "Prediction Lab": "Tahmin Laboratuvarı",
    "Academic Analysis Center": "Akademik Analiz",
}
FAMILY_TR = {
    "tree": "Karar Ağacı",
    "svc": "SVC",
    "mlp": "MLP",
    "forest": "Random Forest",
    "dummy": "Dummy (temel)",
}
MODE_TR = {
    "all": "Tüm modeller",
    "full": "Tüm 17 özellik",
    "without_PageValues": "PageValues olmadan · 16 özellik",
}
METRIC_TR = {
    "average_precision": "Ortalama Kesinlik (AP)",
    "accuracy": "Doğruluk",
    "precision": "Kesinlik",
    "recall": "Duyarlılık",
    "f1": "F1 skoru",
    "roc_auc": "ROC-AUC",
}
METRIC_SHORT = {
    "average_precision": "Ortalama kesinlik",
    "accuracy": "Doğruluk",
    "precision": "Kesinlik",
    "recall": "Duyarlılık",
    "f1": "F1",
    "roc_auc": "ROC-AUC",
}
HELP_TR = {
    "average_precision": (
        "Satın alan ziyaretler sıralamanın üstüne ne kadar iyi "
        "taşınıyor? Yüksek değer daha iyidir. Referans satın alma "
        "payı %15,49'dur; Average Precision, trapez yöntemiyle PR "
        "alanı değildir."
    ),
    "accuracy": (
        "Tüm ziyaretlerin ne kadarı doğru sınıflandı? Hiç satın alma "
        "demeyen temel model bile %84,51 doğruluk sağlar."
    ),
    "precision": (
        "Satın alma denilen ziyaretlerin ne kadarı gerçekten satın "
        "aldı? Yanlış alarmlar azaldıkça kesinlik yükselir."
    ),
    "recall": (
        "Gerçek satın almaların ne kadarı yakalandı? Kaçırılan satın "
        "almalar azaldıkça duyarlılık yükselir."
    ),
    "f1": ("Modelin değişmemiş sınıf kararı için kesinlik ile duyarlılığı birlikte özetler."),
    "roc_auc": (
        "Satın alan bir ziyareti satın almayanın üzerinde sıralama "
        "gücüdür. Rastgele sıralamanın referansı 0,5'tir."
    ),
}
FEATURE_TR = {
    "Administrative": "Yönetim sayfası sayısı",
    "Administrative_Duration": "Yönetim sayfalarında süre",
    "Informational": "Bilgi sayfası sayısı",
    "Informational_Duration": "Bilgi sayfalarında süre",
    "ProductRelated": "Ürün sayfası sayısı",
    "ProductRelated_Duration": "Ürün sayfalarında süre",
    "BounceRates": "Hemen çıkma özeti",
    "ExitRates": "Çıkış oranı özeti",
    "PageValues": "Sayfa değeri (PageValues)",
    "SpecialDay": "Özel güne yakınlık",
    "Month": "Ziyaret ayı",
    "OperatingSystems": "İşletim sistemi kodu",
    "Browser": "Tarayıcı kodu",
    "Region": "Bölge kodu",
    "TrafficType": "Trafik kaynağı kodu",
    "VisitorType": "Ziyaretçi türü",
    "Weekend": "Hafta sonu ziyareti",
}
FEATURE_HELP = {
    "Administrative": ("Hesap ve yönetim türündeki sayfaların sayısı. Örnek: 3; sıfır geçerlidir."),
    "Administrative_Duration": (
        "Yönetim sayfalarında geçirilen süre. Kaynak ölçüm birimini belirtmez. Örnek: 90,5."
    ),
    "Informational": "Bilgi amaçlı sayfaların sayısı. Örnek: 2; tam sayı olmalıdır.",
    "Informational_Duration": (
        "Bilgi sayfalarında geçirilen süre; ölçüm birimi belirtilmemiştir. Örnek: 60,0."
    ),
    "ProductRelated": "İncelenen ürün sayfalarının sayısı. Örnek: 28; negatif olamaz.",
    "ProductRelated_Duration": (
        "Ürün sayfalarında geçirilen süre; ölçüm birimi belirtilmemiştir. Örnek: 1.200,0."
    ),
    "BounceRates": (
        "Ziyaretin sayfalarına ait hemen çıkma özeti; 0 ile 1 arasında kesir. Örnek: 0,08."
    ),
    "ExitRates": ("Ziyaretin sayfalarına ait çıkış özeti; 0 ile 1 arasında kesir. Örnek: 0,12."),
    "PageValues": (
        "Sayfa dönüşüm değeri özeti; para birimi ve satın almadan "
        "önce kullanılabilirliği bilinmiyor. Örnek: 24,0."
    ),
    "SpecialDay": "Özel bir güne yakınlık; 0 ile 1 arasında. Örnek: 0,0.",
    "Month": (
        "Kaydın ayı. Örnek: Mayıs. Bazı geçerli aylar modelin öğrenme örneklerinde "
        "görülmemiş olabilir."
    ),
    "OperatingSystems": (
        "1–8 arasında nominal tanımlayıcı. Örnek: 2. Sayıların sırası bir üstünlük göstermez."
    ),
    "Browser": "1–13 arasında nominal tarayıcı tanımlayıcısı. Örnek: 2.",
    "Region": "1–9 arasında nominal bölge tanımlayıcısı; demografi değildir. Örnek: 3.",
    "TrafficType": (
        "1–20 arasında nominal kaynak tanımlayıcısı; mesafe veya büyüklük değildir. Örnek: 2."
    ),
    "VisitorType": (
        "Yeni, geri dönen veya diğer ziyaretçi türü; doğrulanmış müşteri kimliği değildir. "
        "Örnek: Yeni ziyaretçi."
    ),
    "Weekend": "Oturumun hafta sonuna denk gelip gelmediği. Örnek: Evet.",
}
MONTH_TR = dict(
    zip(
        MONTHS,
        [
            "Ocak",
            "Şubat",
            "Mart",
            "Nisan",
            "Mayıs",
            "Haziran",
            "Temmuz",
            "Ağustos",
            "Eylül",
            "Ekim",
            "Kasım",
            "Aralık",
        ],
        strict=True,
    )
)
VISITOR_TR = dict(zip(VISITORS, ["Geri dönen ziyaretçi", "Yeni ziyaretçi", "Diğer"], strict=True))
EXAMPLE_TR = {
    "Brief browsing": "Kısa ürün gezintisi",
    "Extended browsing": "Ayrıntılı ürün incelemesi",
    "Zero activity": "Etkinlik yok · sınır örneği",
}
STATUS_TR = {
    "SUCCESS": "Başarıyla tamamlandı",
    "BUDGET_CAPPED": "İterasyon bütçesi doldu · yakınsamadı",
    "CONVERGED": "Tanımlı ölçüte göre yakınsadı",
    "FAILED": "Başarısız",
}
GROUPS = {
    "Sayfa ve Ürün Etkinliği": list(FEATURES[:6]),
    "Kullanıcı Etkileşimi": list(FEATURES[6:10]),
    "Ziyaret ve Oturum Bağlamı": list(FEATURES[10:]),
}


def number(value, decimals=4, *, signed=False):
    if value is None or pd.isna(value):
        return "—"
    if not math.isfinite(float(value)):
        raise DataError("Sonlu olmayan sayı gösterilemez")
    text = format(float(value), ("+" if signed else "") + f",.{decimals}f")
    return text.translate(str.maketrans({",": ".", ".": ","}))


def percent(value, decimals=2):
    return "%" + number(float(value) * 100, decimals)


def integer(value):
    return number(value, 0)


def metric_value(metric, value):
    """Shared display convention; the stored scientific value is never changed."""
    if metric not in METRIC_TR:
        raise DataError("Bilinmeyen başarı ölçütü")
    if value is None or not math.isfinite(float(value)):
        raise DataError("Ölçüt sonlu olmalıdır")
    return percent(value) if metric in ("accuracy", "precision", "recall") else number(value)


def parse_number(text: str, *, count=False):
    if not isinstance(text, str) or not re.fullmatch(
        r"(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?", text.strip()
    ):
        raise DataError("Sayı biçimi geçersiz; ondalık için virgül, binlik için nokta kullanın")
    canonical = text.strip().replace(".", "").replace(",", ".")
    value = float(canonical)
    if not math.isfinite(value) or value > 1e12 or (count and not value.is_integer()):
        raise DataError("Sonlu, uygun aralıkta bir sayı girin; sayfa sayıları tam olmalıdır")
    return int(value) if count else value


def category(column, value):
    if column == "Month":
        return MONTH_TR.get(value, str(value))
    if column == "VisitorType":
        return VISITOR_TR.get(value, str(value))
    if column == "Weekend":
        return "Evet" if value in (True, 1, "1", "TRUE", "True") else "Hayır"
    return str(value)


def decision(value):
    return "Satın alma · 1" if value else "Satın alma yok · 0"


def dictionary_tr():
    rows = []
    for n in FEATURES:
        domain = (
            "Negatif olmayan tam sayı"
            if n in COUNTS
            else "0–1 arası kesir"
            if n in ("BounceRates", "ExitRates", "SpecialDay")
            else "Negatif olmayan ölçüm; birim belirtilmemiş"
            if n in NUMERIC
            else f"1–{IDENTIFIERS[n]} arası nominal kod"
            if n in IDENTIFIERS
            else "Ay adı"
            if n == "Month"
            else "Yeni / geri dönen / diğer"
            if n == "VisitorType"
            else "Evet / Hayır"
        )
        rows.append(
            {
                "Özellik": FEATURE_TR[n],
                "UCI adı": n,
                "Anlamı ve örnek": FEATURE_HELP[n],
                "Tür / kabul edilen alan": domain,
            }
        )
    return pd.DataFrame(rows)


def display_table(frame):
    names = {
        "Revenue": "Satın alma sonucu",
        "sessions": "Oturum sayısı",
        "fraction": "Pay",
        "feature": "Özellik",
        "category": "Kategori",
        "positives": "Satın alma sayısı",
        "purchase_rate": "Satın alma oranı",
        "small_support": "Az örnek",
        "minimum": "En küçük",
        "median": "Ortanca",
        "maximum": "En büyük",
        "mean": "Ortalama",
        "p95": "Yüzdelik 95",
        "p99": "Yüzdelik 99",
        "zeros": "Sıfır sayısı",
        "zero_fraction": "Sıfır payı",
        "Unnamed: 0": "Özellik",
    }
    out = frame.copy()
    if "category" in out and "feature" in out:
        out["category"] = [
            category(n, v) for n, v in zip(frame["feature"], frame["category"], strict=True)
        ]
    for col in out:
        if col in ("feature", "Unnamed: 0"):
            out[col] = out[col].map(lambda v: FEATURE_TR.get(v, v))
        elif col == "Revenue":
            out[col] = out[col].map(lambda v: decision(int(v)))
        elif col == "small_support":
            out[col] = out[col].map({True: "Evet", False: "Hayır"})
        elif pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].map(
                lambda v, column=col: (
                    integer(v) if column in ["sessions", "positives", "zeros"] else number(v)
                )
            )
    return out.rename(columns=lambda c: names.get(c, FEATURE_TR.get(c, c)))
