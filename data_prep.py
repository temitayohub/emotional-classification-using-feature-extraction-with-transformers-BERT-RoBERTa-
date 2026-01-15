# data_prep.py
import pandas as pd
from pathlib import Path
from datasets import Dataset, DatasetDict, Features, Value, ClassLabel

BASE_DIR = Path(__file__).resolve().parent.parent  # adjust if needed, or use relative path in notebook
DATA_DIR = BASE_DIR / "emotion"

def load_dataset():
    validation = pd.read_csv(DATA_DIR / 'validation.csv')
    train = pd.read_csv(DATA_DIR / 'training.csv')
    test = pd.read_csv(DATA_DIR / 'test.csv')
    return train, test, validation

def build_dataset():
    train, test, validation = load_dataset()
    class_names = ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise']
    ft = Features({'text': Value('string'), 'label': ClassLabel(names=class_names)})
    emotions = DatasetDict({
        "train": Dataset.from_pandas(train, features=ft),
        "test": Dataset.from_pandas(test, features=ft),
        "validation": Dataset.from_pandas(validation, features=ft)
    })
    return emotions

