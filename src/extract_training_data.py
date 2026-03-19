from conll_reader import DependencyStructure, conll_reader
from collections import defaultdict
import copy
import sys
import numpy as np
from typing import List, Tuple, Dict, Set, Optional, TextIO, Any, Iterable


class State:
    """Represents a parser state containing stack, buffer, and dependencies.
    
    Attributes:
        stack (List[int]): The tokens on the parsing stack.
        buffer (List[int]): The tokens in the input buffer (reversed).
        deps (Set[Tuple[int, int, str]]): Extracted dependencies as (head, child, relation).
    """

    def __init__(self, sentence: Optional[List[int]] = None) -> None:
        """Initializes a parsing state with an optional sentence.

        Args:
            sentence (Optional[List[int]], optional): List of token IDs. Defaults to None.
        """
        self.stack: List[int] = []
        self.buffer: List[int] = []
        if sentence: 
            self.buffer = list(reversed(sentence))
        self.deps: Set[Tuple[int, int, str]] = set() 
    
    def shift(self) -> None:
        """Applies a transition SHIFT by moving a word from the buffer to the stack."""
        self.stack.append(self.buffer.pop())

    def left_arc(self, label: str) -> None:
        """Applies a transition LEFT-ARC by forming a dependency from stack to buffer.

        Args:
            label (str): The transition label.
        """
        self.deps.add((self.buffer[-1], self.stack.pop(), label))

    def right_arc(self, label: str) -> None:
        """Applies a transition RIGHT-ARC by forming a dependency from stack to buffer, keeping the parent.

        Args:
            label (str): The transition label.
        """
        parent = self.stack.pop()
        self.deps.add((parent, self.buffer.pop(), label))
        self.buffer.append(parent)

    def __repr__(self) -> str:
        """Returns string representation of stack, buffer, and deps."""
        return f"{self.stack},{self.buffer},{self.deps}"


def apply_sequence(seq: List[Tuple[str, Optional[str]]], sentence: List[int]) -> Set[Tuple[int, int, str]]:
    """Simulates a sequence of transitions over a sentence.

    Args:
        seq (List[Tuple[str, Optional[str]]]): Sequence of actions (rel, label).
        sentence (List[int]): Sentence token IDs.

    Returns:
        Set[Tuple[int, int, str]]: Parsed dependencies.
    """
    state = State(sentence)
    for rel, label in seq:
        if rel == "shift":
            state.shift()
        elif rel == "left_arc":
            if label is not None:
                state.left_arc(label) 
        elif rel == "right_arc":
            if label is not None:
                state.right_arc(label) 
         
    return state.deps


class RootDummy:
    """Represents a pseudo-root note for transition logic.
    
    Attributes:
        head (Optional[int]): The head identifier (always None).
        id (int): Identifier for ROOT (0).
        deprel (Optional[str]): Missing dependency relation (None).
    """
    def __init__(self) -> None:
        """Initializes the Dummy Root."""
        self.head: Optional[int] = None
        self.id: int = 0
        self.deprel: Optional[str] = None    

    def __repr__(self) -> str:
        return "<ROOT>"
     

def get_training_instances(dep_structure: DependencyStructure) -> List[Tuple[State, Tuple[str, Optional[str]]]]:
    """Extracts training instance pairs from a gold standard dependency tree.

    Args:
        dep_structure (DependencyStructure): The target dependency tree.

    Returns:
        List[Tuple[State, Tuple[str, Optional[str]]]]: Extracted states and actions pairs.
    """
    deprels = dep_structure.deprels
    
    sorted_nodes = [k for k, v in sorted(deprels.items())]
    state = State(sorted_nodes)
    state.stack.append(0)

    childcount = defaultdict(int)
    for ident, node in deprels.items():
        childcount[node.head] += 1
 
    seq: List[Tuple[State, Tuple[str, Optional[str]]]] = []
    while state.buffer: 
        if not state.stack:
            seq.append((copy.deepcopy(state), ("shift", None)))
            state.shift()
            continue
        if state.stack[-1] == 0:
            stackword: Any = RootDummy() 
        else:
            stackword = deprels[state.stack[-1]]
            
        bufferword = deprels[state.buffer[-1]]
        if stackword.head == bufferword.id:
            childcount[bufferword.id] -= 1
            seq.append((copy.deepcopy(state), ("left_arc", stackword.deprel)))
            state.left_arc(stackword.deprel)
        elif bufferword.head == stackword.id and childcount[bufferword.id] == 0:
            childcount[stackword.id] -= 1
            seq.append((copy.deepcopy(state), ("right_arc", bufferword.deprel)))
            state.right_arc(bufferword.deprel)
        else: 
            seq.append((copy.deepcopy(state), ("shift", None)))
            state.shift()
    return seq   


dep_relations = ['tmod', 'vmod', 'csubjpass', 'rcmod', 'ccomp', 'poss', 'parataxis', 'appos', 'dep', 'iobj', 'pobj', 'mwe', 'quantmod', 'acomp', 'number', 'csubj', 'root', 'auxpass', 'prep', 'mark', 'expl', 'cc', 'npadvmod', 'prt', 'nsubj', 'advmod', 'conj', 'advcl', 'punct', 'aux', 'pcomp', 'discourse', 'nsubjpass', 'predet', 'cop', 'possessive', 'nn', 'xcomp', 'preconj', 'num', 'amod', 'dobj', 'neg','dt','det']


class FeatureExtractor:
    """Extracts features from tokenizer and parser states for Neural Networks.
    
    Attributes:
        word_vocab (Dict[str, int]): the mappings of vocabulary.
        output_labels (Dict[Tuple[str, Optional[str]], int]): Mappings for transition output vectors.
    """
       
    def __init__(self, word_vocab_file: TextIO) -> None:
        """Initializes Feature Extractor.

        Args:
            word_vocab_file (TextIO): Stream pointing to vocabulary file.
        """
        self.word_vocab: Dict[str, int] = self.read_vocab(word_vocab_file)        
        self.output_labels: Dict[Tuple[str, Optional[str]], int] = self.make_output_labels()

    def make_output_labels(self) -> Dict[Tuple[str, Optional[str]], int]:
        """Constructs mappings of transition outputs vectors."""
        labels: List[Tuple[str, Optional[str]]] = []
        labels.append(('shift', None))
    
        for rel in dep_relations:
            labels.append(("left_arc", rel))
            labels.append(("right_arc", rel))
        return {label: index for (index, label) in enumerate(labels)}

    def read_vocab(self, vocab_file: TextIO) -> Dict[str, int]:
        """Reads vocab from a file stream."""
        vocab: Dict[str, int] = {}
        for line in vocab_file: 
            word, index_s = line.strip().split()
            index = int(index_s)
            vocab[word] = index
        return vocab     

    def get_input_representation(self, words: List[Optional[str]], pos: List[Optional[str]], state: State) -> np.ndarray:
        """Retrieves an integer array representing extracted words for parser states.

        Args:
            words (List[Optional[str]]): Source strings.
            pos (List[Optional[str]]): Tokens POS mappings.
            state (State): Action sequence state representation.

        Returns:
            np.ndarray: Matrix inputs.
        """
        null_index = self.word_vocab["<NULL>"]
        indices = np.full(6, null_index, dtype=int)
        
        def get_word_index(word: str, pos_tag: str) -> int:
            if pos_tag == "CD":
                return self.word_vocab["<CD>"]
            elif pos_tag == "NNP":
                return self.word_vocab["<NNP>"]
            elif word in self.word_vocab:
                return self.word_vocab[word]
            else:
                return self.word_vocab["<UNK>"]
        
        for i in range(3):
            if len(state.stack) > i:
                word_id = state.stack[-(i + 1)]
                word = words[word_id]
                pos_tag = pos[word_id]
                if word is not None and pos_tag is not None:
                    indices[i] = get_word_index(word, pos_tag)
        
        for i in range(3):
            if len(state.buffer) > i:
                word_id = state.buffer[-(i + 1)]
                word = words[word_id]
                pos_tag = pos[word_id]
                if word is not None and pos_tag is not None:
                    indices[3 + i] = get_word_index(word, pos_tag)
        
        return indices

    def get_output_representation(self, output_pair: Tuple[str, Optional[str]]) -> np.ndarray:  
        """Returns the one-hot encoded vector representing a specific output action.

        Args:
            output_pair (Tuple[str, Optional[str]]): Extracted outputs to encode to numpy integers.

        Returns:
            np.ndarray: The encoded representation array.
        """
        one_hot = np.zeros(len(self.output_labels), dtype=int)
        index = self.output_labels[output_pair]
        one_hot[index] = 1
        return one_hot

    
def get_training_matrices(extractor: FeatureExtractor, in_file: TextIO) -> Tuple[np.ndarray, np.ndarray]:
    """Generates numpy arrays of all input matrices extracting from data contexts.

    Args:
        extractor (FeatureExtractor): Extraction classes objects instance.
        in_file (TextIO): Open text CoNLL files stream input reference object point.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Matrices representing vectors extraction outputs tuples format.
    """
    inputs: List[np.ndarray] = []
    outputs: List[np.ndarray] = []
    count = 0 
    for dtree in conll_reader(in_file): 
        words = dtree.words()
        pos = dtree.pos()
        for state, output_pair in get_training_instances(dtree):
            inputs.append(extractor.get_input_representation(words, pos, state))
            outputs.append(extractor.get_output_representation(output_pair))
        if count % 100 == 0:
            sys.stdout.write(".")
            sys.stdout.flush()
        count += 1
    sys.stdout.write("\n")
    return np.vstack(inputs), np.vstack(outputs)
       

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python extract_training_data.py <in_file> <inputs_out> <outputs_out>")
        sys.exit(1)

    WORD_VOCAB_FILE = 'data/words.vocab'

    try:
        word_vocab_f = open(WORD_VOCAB_FILE, 'r')
    except FileNotFoundError:
        print(f"Could not find vocabulary file {WORD_VOCAB_FILE}")
        sys.exit(1) 

    with open(sys.argv[1], 'r') as in_file:   
        extractor = FeatureExtractor(word_vocab_f)
        print("Starting feature extraction... (each . represents 100 sentences)")
        inputs, outputs = get_training_matrices(extractor, in_file)
        print("Writing output...")
        np.save(sys.argv[2], inputs)
        np.save(sys.argv[3], outputs)
