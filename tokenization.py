from transformers import AutoTokenizer

def load_subword_tokenizer(model_checkpoint="distilbert-base-uncased"):
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
    return tokenizer

def tokenize_batch(batch, tokenizer):
    return tokenizer(batch["text"], padding=True, truncation=True)
