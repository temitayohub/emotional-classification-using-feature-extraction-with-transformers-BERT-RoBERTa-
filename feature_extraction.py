import torch
from transformers import AutoModel

# Choose device (GPU if available, else CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load pretrained DistilBERT model (no classification head)
def load_feature_extractor(model_checkpoint="distilbert-base-uncased"):
    model = AutoModel.from_pretrained(model_checkpoint)
    model.to(device)
    model.eval()  # inference mode
    return model

# Extract last hidden states for [CLS] token
def extract_hidden_states(batch, model, tokenizer):
    # Keep only inputs the model expects (input_ids, attention_mask, etc.)
    inputs = {
        k: torch.tensor(v).to(device)
        for k, v in batch.items()
        if k in tokenizer.model_input_names
    }

    with torch.no_grad():  # no gradients needed
        outputs = model(**inputs)

        # CLS token embedding (first token)
        cls_hidden = outputs.last_hidden_state[:, 0]

    return {"hidden_state": cls_hidden.cpu().numpy()}
