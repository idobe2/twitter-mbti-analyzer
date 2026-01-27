import pandas as pd
import re
from sklearn.utils import resample


def process_mbti_pipeline(input_path, output_path, target_samples=500):
    # Load the original Kaggle dataset
    print(f"Starting pipeline for: {input_path}")
    df = pd.read_csv(input_path)

    # 1. CLEANING PROCESS
    # List of MBTI types to remove from text to prevent data leakage
    mbti_types = [
        "infp",
        "infj",
        "intj",
        "intp",
        "isfp",
        "isfj",
        "istp",
        "istj",
        "enfp",
        "enfj",
        "entj",
        "entp",
        "esfp",
        "esfj",
        "estp",
        "estj",
    ]

    def clean_text(text):
        if not isinstance(text, str):
            return ""
        # Basic cleaning: lowercase and remove custom separators
        text = text.lower().replace("|||", " ")
        # Remove URLs
        text = re.sub(r"http\S+|www\S+|https\S+", "", text)
        # Remove user mentions (@user)
        text = re.sub(r"@\w+", "", text)
        # Remove MBTI type mentions (Leakage prevention)
        for t in mbti_types:
            text = re.sub(rf"\b{t}\b", "", text)
        # Remove extra whitespace
        return re.sub(r"\s+", " ", text).strip()

    print("Cleaning text and normalizing labels...")
    df["text"] = df["text"].apply(clean_text)

    # Standardize labels to clean 4-letter codes
    df["label"] = df["label"].apply(
        lambda x: (
            re.search(r"[a-z]{4}", str(x).lower()).group(0)
            if re.search(r"[a-z]{4}", str(x).lower())
            else x
        )
    )

    # Drop rows that became too short after cleaning
    df = df[df["text"].str.len() > 20]

    # Remove the 'Unnamed: 0' column if it exists to keep the dataset lean
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # 2. OVERSAMPLING / BALANCING PROCESS
    print(f"Balancing classes to target of {target_samples} samples per class...")
    balanced_list = []
    for label in df["label"].unique():
        class_subset = df[df["label"] == label]

        if len(class_subset) < target_samples:
            # Upsample minority classes
            class_subset = resample(
                class_subset, replace=True, n_samples=target_samples, random_state=42
            )
        else:
            # Optional: Downsample majority classes if they are too large
            # Or just keep them as is (we'll keep them to preserve data)
            pass

        balanced_list.append(class_subset)

    df_final = (
        pd.concat(balanced_list).sample(frac=1, random_state=42).reset_index(drop=True)
    )

    # 3. FINAL EXPORT
    # index=False ensures no 'Unnamed' column is created in the output file
    df_final.to_csv(output_path, index=False)

    print("\n--- Pipeline Summary ---")
    print(f"Final sample count: {len(df_final)}")
    print(f"Classes found: {df_final['label'].nunique()}")
    print(f"Cleaned file saved to: {output_path}")


# Run the unified script
# Ensure 'twitter_MBTI.csv' is in your directory
process_mbti_pipeline("twitter_MBTI.csv", "twitter_MBTI_train.csv")
