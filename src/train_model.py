import sys
import argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn import CrossEntropyLoss
from transformers import DistilBertTokenizerFast

from extract_training_data import FeatureExtractor, get_training_instances
from conll_reader import conll_reader
from model import DependencyModel

class DependencyDataset(Dataset):
    """Dataset for training the Transition-Based Dependency Parser with DistilBERT."""

    def __init__(self, conll_file: str, extractor: FeatureExtractor):
        self.tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')
        self.inputs = []
        self.attention_masks = []
        self.word_indices = []
        self.outputs = []
        
        print(f"Loading data from {conll_file} and tokenizing with DistilBERT...")
        with open(conll_file, 'r') as f:
            for count, dtree in enumerate(conll_reader(f)):
                words = dtree.words()[1:] # Ignore the leading None
                if not words:
                    continue
                
                # Tokenize the sentence
                encoding = self.tokenizer(
                    words, 
                    is_split_into_words=True, 
                    return_tensors="pt", 
                    truncation=True, 
                    max_length=128, 
                    padding='max_length'
                )
                
                input_ids = encoding['input_ids'].squeeze(0)
                attention_mask = encoding['attention_mask'].squeeze(0)
                
                # For each word, find its first subword index
                word_to_subword = {}
                for word_idx in range(len(words)):
                    span = encoding.word_to_tokens(word_idx)
                    if span is not None:
                        word_to_subword[word_idx + 1] = span.start  # 1-indexed as in dtree
                    else:
                        word_to_subword[word_idx + 1] = 0 # Fallback to CLS if truncated
                
                # The null word will map to padding token index or CLS
                null_subword_idx = 0 
                
                for state, output_pair in get_training_instances(dtree):
                    # state.stack and state.buffer have 1-based indexing for words, 0 for ROOT
                    indices = np.full(6, null_subword_idx, dtype=int)
                    
                    for i in range(3):
                        if len(state.stack) > i:
                            word_id = state.stack[-(i + 1)]
                            if word_id == 0:
                                indices[i] = 0 # ROOT maps to CLS token
                            else:
                                indices[i] = word_to_subword.get(word_id, 0)
                    
                    for i in range(3):
                        if len(state.buffer) > i:
                            word_id = state.buffer[-(i + 1)]
                            indices[3 + i] = word_to_subword.get(word_id, 0)
                    
                    self.inputs.append(input_ids)
                    self.attention_masks.append(attention_mask)
                    self.word_indices.append(torch.tensor(indices, dtype=torch.long))
                    
                    out_vec = extractor.get_output_representation(output_pair)
                    self.outputs.append(torch.tensor(out_vec, dtype=torch.float))
                
                if count > 0 and count % 500 == 0:
                    print(f"Processed {count} sentences.")
        
        print(f"Dataset fully loaded. Extracted {len(self.inputs)} transitions.")

    def __len__(self) -> int: 
        return len(self.inputs)

    def __getitem__(self, k: int): 
        return (self.inputs[k], self.attention_masks[k], self.word_indices[k], self.outputs[k])


def train(model: DependencyModel, loader: DataLoader, device: torch.device): 
    loss_function = CrossEntropyLoss(reduction='mean')
    LEARNING_RATE = 1e-4  # Lower learning rate for DistilBERT fine-tuning
    
    # We may want to apply weight decay or different LR to BERT vs MLP
    optimizer = torch.optim.AdamW(params=model.parameters(), lr=LEARNING_RATE)

    tr_loss = 0 
    tr_steps = 0

    model.train()
    correct = 0 
    total = 0 
    
    for idx, batch in enumerate(loader):
        inputs, attention_masks, word_indices, targets = batch
        inputs = inputs.to(device)
        attention_masks = attention_masks.to(device)
        word_indices = word_indices.to(device)
        targets = targets.to(device)
 
        predictions = model(inputs, attention_mask=attention_masks, word_indices=word_indices)

        # target is one-hot
        target_classes = torch.argmax(targets, dim=1)

        loss = loss_function(predictions, target_classes)
        tr_loss += loss.item()
        tr_steps += 1
        
        if idx % 100 == 0 and idx > 0:
            curr_avg_loss = tr_loss / tr_steps
            print(f"Batch {idx}, Average loss: {curr_avg_loss:.4f}")

        correct += sum(torch.argmax(predictions, dim=1) == target_classes).item()
        total += len(inputs)
          
        optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stable training
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    epoch_loss = tr_loss / tr_steps
    acc = correct / total
    print(f"Training loss epoch: {epoch_loss:.4f}, Accuracy: {acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Neural Dependency Parser with DistilBERT")
    parser.add_argument("train_file", help="Path to CoNLL training data")
    parser.add_argument("model_out", help="Path to save trained model weights")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    args = parser.parse_args()

    WORD_VOCAB_FILE = 'data/words.vocab'
    try:
        word_vocab_f = open(WORD_VOCAB_FILE, 'r')
    except FileNotFoundError:
        print(f"Could not find vocabulary file {WORD_VOCAB_FILE}. Needed for output labels.")
        sys.exit(1)

    extractor = FeatureExtractor(word_vocab_f)
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = DependencyModel(len(extractor.word_vocab), len(extractor.output_labels), use_distilbert=True)
    dataset = DependencyDataset(args.train_file, extractor)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    print("Starting training...")
    for epoch in range(args.epochs):
        print(f"--- Epoch {epoch + 1}/{args.epochs} ---")
        train(model, loader, device)
        torch.save(model.state_dict(), f"data/model_epoch_{epoch + 1}.pt")

    torch.save(model.state_dict(), args.model_out)
    print(f"Saved final model to {args.model_out}")