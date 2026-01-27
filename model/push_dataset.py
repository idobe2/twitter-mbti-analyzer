from datasets import Dataset, Features, Value, ClassLabel
import pandas as pd
from huggingface_hub import login
import os

login(token=os.getenv("HF_API_TOKEN"))


def upload_balanced_dataset_correctly(csv_path, repo_id):
    # 1. Load your cleaned/balanced CSV
    df = pd.read_csv(csv_path)

    # 2. Define the 16 MBTI classes explicitly
    mbti_labels = [
        "enfj",
        "enfp",
        "entj",
        "entp",
        "esfj",
        "esfp",
        "estj",
        "estp",
        "infj",
        "infp",
        "intj",
        "intp",
        "isfj",
        "isfp",
        "istj",
        "istp",
    ]

    # 3. Define the schema (Features)
    # This tells AutoTrain that 'label' is a classification category, not just text
    features = Features(
        {"text": Value("string"), "label": ClassLabel(names=mbti_labels)}
    )

    # 4. Create the dataset object with defined features
    dataset = Dataset.from_pandas(df, features=features)

    # 5. Push to Hugging Face Hub
    # This will overwrite the existing dataset with the correct format
    dataset.push_to_hub(repo_id)
    print(f"Success! Dataset '{repo_id}' is now correctly formatted for AutoTrain.")


# Run this with your file and repo name
upload_balanced_dataset_correctly(
    "twitter_MBTI_train.csv", "idobn/twitter-mbti-balanced"
)
