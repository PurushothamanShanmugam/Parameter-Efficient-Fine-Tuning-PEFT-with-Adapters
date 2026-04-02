import os
import torch

from src.config import OUTPUT_DIR, RANDOM_SEED
from src.data_loader import load_sst2_data
from src.model import BertWithAdapters
from src.train import train_model
from src.inference import predict_sentiment
from src.utils import set_seed, count_parameters, plot_losses, ensure_dir


def main():
    print("Starting PEFT with Adapters project...")
    ensure_dir(OUTPUT_DIR)
    set_seed(RANDOM_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading tokenizer and SST-2 dataset...")
    tokenizer, train_loader, val_loader = load_sst2_data()

    print("Building BERT model with Adapters...")
    model = BertWithAdapters()
    model.to(device)

    total_params, trainable_params = count_parameters(model)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    print("Training model...")
    train_losses, val_losses = train_model(model, train_loader, val_loader, device)

    plot_path = os.path.join(OUTPUT_DIR, "loss_curve.png")
    plot_losses(train_losses, val_losses, plot_path)
    print(f"Loss plot saved at: {plot_path}")

    example_text = "The movie was absolutely fantastic"
    prediction = predict_sentiment(example_text, tokenizer, model, device)
    print(f"Input: {example_text}")
    print(f"Predicted Sentiment: {prediction}")

    model_path = os.path.join(OUTPUT_DIR, "adapter_bert_model.pt")
    torch.save(model.state_dict(), model_path)
    print(f"Model saved at: {model_path}")


if __name__ == "__main__":
    main()