import torch


def predict_sentiment(text, tokenizer, model, device, max_length=128):
    model.eval()
    encoding = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)
    token_type_ids = encoding["token_type_ids"].to(device)

    with torch.no_grad():
        logits = model(input_ids, attention_mask, token_type_ids)
        prediction = torch.argmax(logits, dim=1).item()

    return "Positive" if prediction == 1 else "Negative"