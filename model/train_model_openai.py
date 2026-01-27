import os
import json
import re
from datasets import load_dataset
from openai import OpenAI

# Settings
API_KEY = os.getenv("OPENAI_API_KEY")
HF_DATASET_ID = "idobn/twitter-mbti"
MODEL_NAME = "gpt-4o-mini-2024-07-18"

client = OpenAI(api_key=API_KEY)


def clean_label(label_val):
    """
    Clean the label.
    In Parquet format on HF, the label can be a number (ClassID) or text.
    This function ensures only the MBTI string is returned.
    """
    label_str = str(label_val).lower()
    match = re.search(r"[a-z]{4}", label_str)
    return match.group(0) if match else label_str


def prepare_from_hf(
    dataset_id, output_train="train_ready.jsonl", output_val="val_ready.jsonl"
):
    print(f"Loading dataset {dataset_id} from Hugging Face...")

    # Load data (automatically identifies train and validation by HF structure)
    ds = load_dataset(dataset_id)

    def write_to_jsonl(split_name, output_file):
        count = 0
        with open(output_file, "w", encoding="utf-8") as f:
            for row in ds[split_name]:
                entry = {
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a professional MBTI personality classifier. Respond ONLY with the personality type label.",
                        },
                        {"role": "user", "content": str(row["text"])},
                        {"role": "assistant", "content": clean_label(row["label"])},
                    ]
                }
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                count += 1
        print(f"Converted {count} rows for {split_name} split.")

    write_to_jsonl("train", output_train)
    write_to_jsonl("validation", output_val)
    return output_train, output_val


# --- Run the process ---

# 1. Convert directly from Hugging Face
train_path, val_path = prepare_from_hf(HF_DATASET_ID)

# 2. Upload to OpenAI
print("Uploading to OpenAI...")
file_train = client.files.create(file=open(train_path, "rb"), purpose="fine-tune")
file_val = client.files.create(file=open(val_path, "rb"), purpose="fine-tune")

# 3. Create training job
print(f"Starting fine-tuning job on {MODEL_NAME}...")
ft_job = client.fine_tuning.jobs.create(
    training_file=file_train.id, validation_file=file_val.id, model=MODEL_NAMEa
)

print(f"Job Created! ID: {ft_job.id}")
print(f"Monitor progress: https://platform.openai.com/finetuning")
