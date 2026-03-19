import sys
import copy
import torch
import numpy as np
from typing import List, Tuple, Dict
from transformers import DistilBertTokenizerFast

from conll_reader import DependencyStructure, DependencyEdge, conll_reader
from extract_training_data import FeatureExtractor, State
from model import DependencyModel

class Parser:
    """Dependency Parser using a trained neural model (DistilBERT) and Beam Search.
    
    Attributes:
        extractor (FeatureExtractor): Feature definitions.
        model (DependencyModel): The trained neural network.
        tokenizer (DistilBertTokenizerFast): Tokenizer for DistilBERT.
        output_labels (Dict[int, Tuple[str, str]]): Reverse map from output index to action tuple.
        device (torch.device): Compute device.
    """

    def __init__(self, extractor: FeatureExtractor, modelfile: str) -> None:
        self.extractor = extractor
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
        
        self.model = DependencyModel(len(extractor.word_vocab), len(extractor.output_labels), use_distilbert=True)
        self.model.load_state_dict(torch.load(modelfile, map_location=self.device))
        self.model.eval()
        self.model.to(self.device)
        
        self.tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')
        self.output_labels = {index: action for action, index in extractor.output_labels.items()}

    def parse_sentence(self, words: List[str], pos: List[str], beam_size: int = 4) -> DependencyStructure:
        """Parses a sentence using beam search decoding.

        Args:
            words (List[str]): Tokens of the sentence. Element 0 should be None or ROOT.
            pos (List[str]): POS tags. Element 0 should be None.
            beam_size (int, optional): Size of the beam. Defaults to 4.

        Returns:
            DependencyStructure: The final dependency relations.
        """
        # Pre-process DistilBERT encoding ONCE for the sentence
        real_words = words[1:]
        if not real_words:
            return DependencyStructure()
            
        encoding = self.tokenizer(
            real_words, 
            is_split_into_words=True, 
            return_tensors="pt", 
            truncation=True, 
            max_length=128
        )
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        word_to_subword = {}
        for word_idx in range(len(real_words)):
            span = encoding.word_to_tokens(word_idx)
            word_to_subword[word_idx + 1] = span.start if span else 0
            
        initial_state = State(list(range(1, len(words))))
        initial_state.stack.append(0)
        
        beam: List[Tuple[State, float]] = [(initial_state, 0.0)]
        
        # We only need to run DistilBERT encoder once
        with torch.no_grad():
            bert_outputs = self.model.encoder(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden_state = bert_outputs.last_hidden_state  # (1, seq_len, hidden_size)
            
        while True:
            # Check if all states in beam are finished
            all_finished = True
            for state, score in beam:
                if state.buffer or len(state.stack) > 1:
                    all_finished = False
                    break
            
            if all_finished:
                break
                
            new_beam = []
            
            active_states = []
            active_indices = []
            active_scores = []
            
            for state, score in beam:
                if not state.buffer and len(state.stack) == 1:
                    new_beam.append((state, score))
                    continue
                
                # Build representation indices
                indices = np.zeros(6, dtype=int)
                for i in range(3):
                    if len(state.stack) > i:
                        w_id = state.stack[-(i + 1)]
                        indices[i] = word_to_subword.get(w_id, 0) if w_id != 0 else 0
                for i in range(3):
                    if len(state.buffer) > i:
                        w_id = state.buffer[-(i + 1)]
                        indices[3 + i] = word_to_subword.get(w_id, 0)
                
                active_states.append(state)
                active_indices.append(indices)
                active_scores.append(score)
            
            if not active_states:
                break
                
            # Batch process MLP over states
            batch_size = len(active_states)
            word_indices_tensor = torch.tensor(np.array(active_indices), dtype=torch.long, device=self.device)
            state_hidden = last_hidden_state.expand(batch_size, -1, -1)
            
            batch_idx = torch.arange(batch_size, device=self.device).unsqueeze(1).expand(-1, 6)
            embedded = state_hidden[batch_idx, word_indices_tensor, :].view(batch_size, -1)
            
            with torch.no_grad():
                hidden = torch.relu(self.model.hidden(embedded))
                hidden = self.model.layer_norm(hidden)
                predictions = self.model.output(hidden)
                probabilities = torch.log_softmax(predictions, dim=1).cpu().numpy()
            
            for i, state in enumerate(active_states):
                prev_score = active_scores[i]
                probs = probabilities[i]
                
                # Expand top permitted actions
                sorted_actions = np.argsort(probs)[::-1]
                
                for action_index in sorted_actions:
                    action, label = self.output_labels[action_index]
                    if self.is_permitted_action(state, action, label):
                        new_state = copy.deepcopy(state)
                        self.apply_action(new_state, action, label)
                        new_beam.append((new_state, prev_score + probs[action_index]))
                        # Keep branch factor small to avoid explosion
                        if len(new_beam) > beam_size * 2:
                             # break early since sorted
                             pass
            
            # Keep top K
            new_beam.sort(key=lambda x: x[1], reverse=True)
            beam = new_beam[:beam_size]

        # Best result
        best_state = beam[0][0]
        result = DependencyStructure()
        for p, c, r in best_state.deps:
            result.add_deprel(DependencyEdge(c, words[c], pos[c], p, r))
        
        return result
    
    def is_permitted_action(self, state: State, action: str, label: str) -> bool:
        if action == "shift":
            return len(state.buffer) > 0
        elif action == "left_arc":
            return len(state.stack) > 1 and state.stack[-1] != 0
        elif action == "right_arc":
            return len(state.stack) > 1
        return False

    def apply_action(self, state: State, action: str, label: str) -> None:
        if action == "shift":
            state.shift()
        elif action == "left_arc":
            state.left_arc(label)
        elif action == "right_arc":
            state.right_arc(label)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python decoder.py <model_file> <conll_file>")
        sys.exit(1)

    WORD_VOCAB_FILE = 'data/words.vocab'
    try:
        word_vocab_f = open(WORD_VOCAB_FILE, 'r')
    except FileNotFoundError:
        print(f"Could not find vocabulary file {WORD_VOCAB_FILE}")
        sys.exit(1)

    extractor = FeatureExtractor(word_vocab_f)
    parser = Parser(extractor, sys.argv[1])

    with open(sys.argv[2], 'r') as in_file:
        for dtree in conll_reader(in_file):
            words = dtree.words()
            pos = dtree.pos()
            deps = parser.parse_sentence(words, pos, beam_size=4)
            print(deps.print_conll())
            print()