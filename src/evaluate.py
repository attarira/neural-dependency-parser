import sys
import numpy as np
from typing import Tuple, List, Dict
from collections import defaultdict

from decoder import Parser
from extract_training_data import FeatureExtractor, get_training_instances
from conll_reader import conll_reader, DependencyStructure


def compare_parser(target: DependencyStructure, predict: DependencyStructure) -> Tuple[int, int, int]:
    """Compares test dependencies against gold standard.

    Args:
        target (DependencyStructure): Gold standard dependency tree.
        predict (DependencyStructure): Model predicted dependency tree.

    Returns:
        Tuple[int, int, int]: Correct labeled, correct unlabeled, total words.
    """
    target_unlabeled = set((d.id, d.head) for d in target.deprels.values())
    target_labeled = set((d.id, d.head, d.deprel) for d in target.deprels.values())
    predict_unlabeled = set((d.id, d.head) for d in predict.deprels.values())
    predict_labeled = set((d.id, d.head, d.deprel) for d in predict.deprels.values())

    labeled_correct = len(predict_labeled.intersection(target_labeled))
    unlabeled_correct = len(predict_unlabeled.intersection(target_unlabeled))
    num_words = len(predict_labeled)
    return labeled_correct, unlabeled_correct, num_words 


def evaluate_confusion_matrix(parser: Parser, in_file: str) -> None:
    """Computes a confusion matrix of transition actions (Shift, Left-Arc, Right-Arc) using teacher forcing.

    Args:
        parser (Parser): The neural dependency parser.
        in_file (str): CoNLL formatted test data path.
    """
    print("\n--- Transition Confusion Matrix (Teacher Forcing) ---")
    
    # Categories: Shift, Left-Arc, Right-Arc
    categories = ["shift", "left_arc", "right_arc"]
    # matrix[true][pred]
    conf_matrix: Dict[str, Dict[str, int]] = {
        true_act: {pred_act: 0 for pred_act in categories} for true_act in categories
    }
    
    # Process only a subset or all for confusion matrix
    with open(in_file, 'r') as f:
        for dtree in conll_reader(f):
            words = dtree.words()
            pos = dtree.pos()
            real_words = words[1:]
            if not real_words: continue
            
            # Use DistilBERT to encode sentence
            encoding = parser.tokenizer(
                real_words, is_split_into_words=True, return_tensors="pt", truncation=True, max_length=128
            )
            input_ids = encoding['input_ids'].to(parser.device)
            attention_mask = encoding['attention_mask'].to(parser.device)
            
            word_to_subword = {}
            for word_idx in range(len(real_words)):
                span = encoding.word_to_tokens(word_idx)
                word_to_subword[word_idx + 1] = span.start if span else 0
                
            last_hidden_state = parser.model.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            
            gold_instances = get_training_instances(dtree)
            
            # Build batch
            active_indices = []
            target_actions = []
            for state, output_pair in gold_instances:
                indices = np.zeros(6, dtype=int)
                for i in range(3):
                    if len(state.stack) > i:
                        w_id = state.stack[-(i + 1)]
                        indices[i] = word_to_subword.get(w_id, 0) if w_id != 0 else 0
                for i in range(3):
                    if len(state.buffer) > i:
                        w_id = state.buffer[-(i + 1)]
                        indices[3 + i] = word_to_subword.get(w_id, 0)
                active_indices.append(indices)
                target_actions.append(output_pair[0]) # "shift", "left_arc", or "right_arc"
                
            if not active_indices:
                continue
                
            import torch
            word_indices_tensor = torch.tensor(np.array(active_indices), dtype=torch.long, device=parser.device)
            batch_size = len(active_indices)
            state_hidden = last_hidden_state.expand(batch_size, -1, -1)
            batch_idx = torch.arange(batch_size, device=parser.device).unsqueeze(1).expand(-1, 6)
            embedded = state_hidden[batch_idx, word_indices_tensor, :].view(batch_size, -1)
            
            with torch.no_grad():
                hidden = torch.relu(parser.model.hidden(embedded))
                hidden = parser.model.layer_norm(hidden)
                predictions = parser.model.output(hidden)
                probabilities = torch.log_softmax(predictions, dim=1).cpu().numpy()
            
            for i, target_action in enumerate(target_actions):
                probs = probabilities[i]
                sorted_actions = np.argsort(probs)[::-1]
                # Fallback to shift if everything is invalid, but for raw predictions just take top action:
                pred_action_idx = sorted_actions[0]
                pred_action, _ = parser.output_labels[pred_action_idx]
                
                if target_action in conf_matrix and pred_action in conf_matrix[target_action]:
                    conf_matrix[target_action][pred_action] += 1
                
    # Print Confusion Matrix
    print(f"{'True \\ Pred':>15} | {'Shift':>10} | {'Left-Arc':>10} | {'Right-Arc':>10}")
    print("-" * 55)
    for true_act in categories:
        row = conf_matrix[true_act]
        print(f"{true_act:>15} | {row['shift']:10d} | {row['left_arc']:10d} | {row['right_arc']:10d}")
    print("\n")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python evaluate.py <model_file> <conll_file>")
        sys.exit(1)

    WORD_VOCAB_FILE = 'data/words.vocab'

    try:
        word_vocab_f = open(WORD_VOCAB_FILE, 'r')
    except FileNotFoundError:
        print(f"Could not find vocabulary file {WORD_VOCAB_FILE}")
        sys.exit(1) 

    extractor = FeatureExtractor(word_vocab_f)
    parser = Parser(extractor, sys.argv[1])

    total_labeled_correct = 0
    total_unlabeled_correct = 0
    total_words = 0

    las_list = []
    uas_list = []    
   
    count = 0 
    with open(sys.argv[2], 'r') as in_file: 
        print("Evaluating LAS/UAS. (Each . represents 100 test dependency trees)")
        for dtree in conll_reader(in_file):
            words = dtree.words()
            pos = dtree.pos()
            predict = parser.parse_sentence(words, pos, beam_size=1) # Fast greedy or beam=4
            labeled_correct, unlabeled_correct, num_words = compare_parser(dtree, predict)
            
            if num_words > 0:
                las_s = labeled_correct / float(num_words)
                uas_s = unlabeled_correct / float(num_words)
                las_list.append(las_s)
                uas_list.append(uas_s)
                total_labeled_correct += labeled_correct
                total_unlabeled_correct += unlabeled_correct
                total_words += num_words
                
            count += 1 
            if count % 100 == 0:
                print(".", end="")
                sys.stdout.flush()
    print()

    las_micro = total_labeled_correct / float(total_words)
    uas_micro = total_unlabeled_correct / float(total_words)

    las_macro = sum(las_list) / len(las_list)
    uas_macro = sum(uas_list) / len(uas_list)

    print(f"{len(las_list)} sentences evaluated.\n")
    print(f"Micro Avg. Unlabeled Attachment Score (UAS): {uas_micro:.4f}")
    print(f"Micro Avg. Labeled Attachment Score (LAS):   {las_micro:.4f}\n")
    print(f"Macro Avg. Unlabeled Attachment Score (UAS): {uas_macro:.4f}")
    print(f"Macro Avg. Labeled Attachment Score (LAS):   {las_macro:.4f}")

    evaluate_confusion_matrix(parser, sys.argv[2])
