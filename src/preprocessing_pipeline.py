from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)


TEXT_COLUMN_CANDIDATES = (
    "text",
    "yorum",
    "comment",
    "review",
    "sentence",
    "cumle",
    "metin",
)

LABEL_COLUMN_CANDIDATES = (
    "label",
    "etiket",
    "sentiment",
    "duygu",
    "sinif",
    "class",
)

ALLOWED_LABELS = {"pozitif", "negatif", "notr"}
LABEL_ALIASES = {
    "pozitif": "pozitif",
    "positive": "pozitif",
    "pos": "pozitif",
    "negatif": "negatif",
    "negative": "negatif",
    "neg": "negatif",
    "notr": "notr",
    "nötr": "notr",
    "neutral": "notr",
    "neu": "notr",
}

TURKISH_STOPWORDS = {
    "acaba",
    "ama",
    "aslinda",
    "az",
    "bazi",
    "belki",
    "beni",
    "benim",
    "beri",
    "bile",
    "bir",
    "biraz",
    "bircok",
    "biri",
    "birkac",
    "birkez",
    "birsey",
    "biz",
    "bize",
    "bizi",
    "bizim",
    "bu",
    "buna",
    "bunda",
    "bundan",
    "bunlar",
    "bunlari",
    "bunlarin",
    "bunu",
    "bunun",
    "burada",
    "boyle",
    "boylece",
    "da",
    "daha",
    "dahi",
    "de",
    "defa",
    "diye",
    "dolayi",
    "elbette",
    "en",
    "fakat",
    "gibi",
    "hala",
    "hangi",
    "hatta",
    "hem",
    "hep",
    "hepsi",
    "her",
    "herhangi",
    "herkes",
    "hic",
    "icin",
    "ile",
    "ise",
    "iste",
    "kadar",
    "karsin",
    "kez",
    "ki",
    "kim",
    "kimse",
    "madem",
    "mi",
    "mu",
    "mi",
    "mu",
    "nasil",
    "ne",
    "neden",
    "nedenle",
    "nerde",
    "nerede",
    "nereye",
    "niye",
    "nicin",
    "o",
    "sanki",
    "sadece",
    "sen",
    "senden",
    "seni",
    "senin",
    "siz",
    "sizden",
    "sizi",
    "sizin",
    "sey",
    "su",
    "tum",
    "ve",
    "veya",
    "ya",
    "yani",
    "cok",
    "cunku",
    "oyle",
    "uzere",
}

TURKISH_SUFFIXES = (
    "lardan",
    "lerden",
    "lar",
    "ler",
    "siniz",
    "sunuz",
    "siniz",
    "sunuz",
    "imiz",
    "imiz",
    "umuz",
    "umuz",
    "iniz",
    "iniz",
    "unuz",
    "unuz",
    "dir",
    "dir",
    "dur",
    "dur",
    "tir",
    "tir",
    "tur",
    "tur",
    "dan",
    "den",
    "tan",
    "ten",
    "nin",
    "nin",
    "nun",
    "nun",
    "in",
    "in",
    "un",
    "un",
    "ecek",
    "acak",
    "iyor",
    "iyor",
    "uyor",
    "uyor",
    "di",
    "di",
    "du",
    "du",
    "ti",
    "ti",
    "tu",
    "tu",
    "lik",
    "lik",
    "luk",
    "luk",
    "li",
    "li",
    "lu",
    "lu",
)

ENGLISH_STOPWORDS = set(ENGLISH_STOP_WORDS)
ENGLISH_SUFFIXES = (
    "ization",
    "ational",
    "fulness",
    "ousness",
    "iveness",
    "tional",
    "biliti",
    "lessli",
    "entli",
    "ation",
    "alism",
    "aliti",
    "ousli",
    "iviti",
    "fulli",
    "enci",
    "anci",
    "abli",
    "izer",
    "ator",
    "alli",
    "bli",
    "ogi",
    "li",
    "ingly",
    "edly",
    "ing",
    "ed",
    "ly",
    "ment",
    "ness",
)


def normalize_text(text: str) -> str:
    text = str(text).lower().strip()
    text = text.replace("ı", "i")
    text = text.replace("ğ", "g").replace("ü", "u").replace("ş", "s")
    text = text.replace("ö", "o").replace("ç", "c")
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^0-9a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    return [token for token in text.split() if token]


def simple_turkish_stem(token: str) -> str:
    for suffix in TURKISH_SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def simple_english_stem(token: str) -> str:
    if len(token) <= 3:
        return token

    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"

    for suffix in ENGLISH_SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            stem = token[: -len(suffix)]
            if len(stem) >= 2 and stem[-1] == stem[-2]:
                stem = stem[:-1]
            return stem

    if token.endswith("es") and len(token) > 4:
        return token[:-2]

    if token.endswith("s") and len(token) > 3 and not token.endswith("ss"):
        return token[:-1]

    return token


def detect_language(texts: pd.Series) -> str:
    sample_texts = texts.dropna().astype(str).head(50)
    scores = {"tr": 0, "en": 0}

    for text in sample_texts:
        tokens = tokenize(normalize_text(text))
        scores["tr"] += sum(token in TURKISH_STOPWORDS for token in tokens)
        scores["en"] += sum(token in ENGLISH_STOPWORDS for token in tokens)

    if scores["en"] > scores["tr"]:
        return "en"
    return "tr"


def get_stopwords(language: str) -> set[str]:
    if language == "en":
        return ENGLISH_STOPWORDS
    return TURKISH_STOPWORDS


def stem_token(token: str, language: str) -> str:
    if language == "en":
        return simple_english_stem(token)
    return simple_turkish_stem(token)


def preprocess_text(
    text: str,
    *,
    language: str = "tr",
    remove_stopwords: bool = True,
    apply_stemming: bool = True,
) -> str:
    cleaned = normalize_text(text)
    tokens = tokenize(cleaned)

    if remove_stopwords:
        stopwords = get_stopwords(language)
        tokens = [token for token in tokens if token not in stopwords]

    if apply_stemming:
        tokens = [stem_token(token, language) for token in tokens]

    return " ".join(token for token in tokens if token)


def detect_column(columns: list[str], candidates: tuple[str, ...], explicit_name: str | None) -> str:
    if explicit_name:
        if explicit_name not in columns:
            raise ValueError(
                f"Istenen sutun bulunamadi: '{explicit_name}'. Mevcut sutunlar: {columns}"
            )
        return explicit_name

    normalized_map = {normalize_text(column): column for column in columns}
    for candidate in candidates:
        if candidate in normalized_map:
            return normalized_map[candidate]

    raise ValueError(
        f"Uygun sutun otomatik bulunamadi. Mevcut sutunlar: {columns}"
    )


def load_dataset(input_path: Path) -> pd.DataFrame:
    if not input_path.exists():
        raise FileNotFoundError(f"Girdi dosyasi bulunamadi: {input_path}")
    return pd.read_csv(input_path, sep=None, engine="python")


def normalize_label(label: str) -> str:
    normalized = normalize_text(label)
    return LABEL_ALIASES.get(normalized, normalized)


def validate_labels(labels: pd.Series) -> pd.Series:
    normalized_labels = labels.astype(str).apply(normalize_label)
    invalid_labels = sorted(set(normalized_labels) - ALLOWED_LABELS)

    if invalid_labels:
        raise ValueError(
            "Desteklenmeyen etiketler bulundu: "
            f"{invalid_labels}. Beklenen etiketler: pozitif, negatif, notr "
            "(ayrica positive, negative, neutral de kabul edilir)"
        )

    return normalized_labels


def build_features(texts: pd.Series, method: str = "tfidf"):
    if method == "bow":
        vectorizer = CountVectorizer()
    else:
        vectorizer = TfidfVectorizer()

    matrix = vectorizer.fit_transform(texts)
    feature_names = vectorizer.get_feature_names_out()
    return vectorizer, matrix, feature_names


def write_summary(
    output_dir: Path,
    *,
    input_path: Path,
    text_column: str,
    label_column: str,
    language: str,
    method: str,
    row_count: int,
    feature_count: int,
    label_distribution: dict[str, int],
) -> Path:
    summary_path = output_dir / "preprocessing_summary.json"
    summary = {
        "input_path": str(input_path),
        "text_column": text_column,
        "label_column": label_column,
        "language": language,
        "method": method,
        "row_count": row_count,
        "feature_count": feature_count,
        "label_distribution": label_distribution,
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary_path


def run_pipeline(
    input_path: Path,
    output_dir: Path,
    *,
    text_column: str | None = None,
    label_column: str | None = None,
    language: str = "auto",
    method: str = "tfidf",
) -> None:
    df = load_dataset(input_path)

    detected_text_column = detect_column(list(df.columns), TEXT_COLUMN_CANDIDATES, text_column)
    detected_label_column = detect_column(list(df.columns), LABEL_COLUMN_CANDIDATES, label_column)

    output_dir.mkdir(parents=True, exist_ok=True)

    working_df = df.copy()
    working_df[detected_text_column] = working_df[detected_text_column].astype(str)
    working_df[detected_label_column] = validate_labels(working_df[detected_label_column])
    selected_language = (
        detect_language(working_df[detected_text_column])
        if language == "auto"
        else language
    )
    working_df["clean_text"] = working_df[detected_text_column].apply(
        lambda text: preprocess_text(text, language=selected_language)
    )

    vectorizer, matrix, feature_names = build_features(working_df["clean_text"], method=method)

    processed_csv = output_dir / "processed_dataset.csv"
    features_csv = output_dir / f"{method}_features.csv"
    sparse_path = output_dir / f"{method}_features_sparse.npz"
    vocab_txt = output_dir / f"{method}_vocabulary.txt"
    vectorizer_pkl = output_dir / f"{method}_vectorizer.pkl"

    working_df.to_csv(processed_csv, index=False)
    pd.DataFrame(matrix.toarray(), columns=feature_names).to_csv(features_csv, index=False)
    sparse.save_npz(sparse_path, matrix)
    vocab_txt.write_text("\n".join(feature_names), encoding="utf-8")
    vectorizer_pkl.write_bytes(pickle.dumps(vectorizer))

    summary_path = write_summary(
        output_dir,
        input_path=input_path,
        text_column=detected_text_column,
        label_column=detected_label_column,
        language=selected_language,
        method=method,
        row_count=len(working_df),
        feature_count=len(feature_names),
        label_distribution=working_df[detected_label_column].value_counts().to_dict(),
    )

    print(f"Islenmis veri kaydedildi: {processed_csv}")
    print(f"Oznitelik matrisi kaydedildi: {features_csv}")
    print(f"Sparse matris kaydedildi: {sparse_path}")
    print(f"Sozluk kaydedildi: {vocab_txt}")
    print(f"Vectorizer kaydedildi: {vectorizer_pkl}")
    print(f"Ozet kaydedildi: {summary_path}")
    print(f"Toplam kayit sayisi: {len(working_df)}")
    print(f"Oznitelik sayisi: {len(feature_names)}")
    print(f"Kullanilan yontem: {method}")
    print(f"On isleme dili: {selected_language}")
    print(f"Metin sutunu: {detected_text_column}")
    print(f"Etiket sutunu: {detected_label_column}")
    print(
        "Etiket dagilimi:\n"
        f"{working_df[detected_label_column].value_counts()}"
    )
    print(
        "Ornek temiz metin:\n"
        f"{working_df[[detected_text_column, 'clean_text']].head(5).to_string(index=False)}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Musteri geri bildirimleri icin on isleme ve oz nitelik cikarma araci."
    )
    parser.add_argument(
        "--input",
        default="data/veriseti.csv",
        help="Girdi CSV dosyasi. Varsayilan: data/veriseti.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Cikti klasoru. Varsayilan: outputs",
    )
    parser.add_argument(
        "--text-column",
        default=None,
        help="Metin sutunu adi. Verilmezse otomatik bulunur.",
    )
    parser.add_argument(
        "--label-column",
        default=None,
        help="Etiket sutunu adi. Verilmezse otomatik bulunur.",
    )
    parser.add_argument(
        "--language",
        choices=("auto", "tr", "en"),
        default="auto",
        help="On isleme dili. Varsayilan: auto",
    )
    parser.add_argument(
        "--method",
        choices=("tfidf", "bow"),
        default="tfidf",
        help="Oznitelik cikarma yontemi.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        input_path=Path(args.input),
        output_dir=Path(args.output_dir),
        text_column=args.text_column,
        label_column=args.label_column,
        language=args.language,
        method=args.method,
    )
