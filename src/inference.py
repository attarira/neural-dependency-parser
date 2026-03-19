import os
import re
import spacy
from typing import List, Tuple

from decoder import Parser
from extract_training_data import FeatureExtractor
from conll_reader import DependencyStructure

class DependencyParserInference:
    """End-to-end Inference pipeline for Neural Dependency Parsing.
    
    Attributes:
        nlp (spacy.Language): Spacy model for tokenization and POS tagging.
        extractor (FeatureExtractor): Feature extraction logic.
        parser (Parser): The neural dependency parser instance.
    """

    def __init__(self, model_path: str, vocab_path: str = "data/words.vocab") -> None:
        """Initializes the inference pipeline.

        Args:
            model_path (str): Path to the trained model weights.
            vocab_path (str, optional): Path to the vocabulary file. Defaults to "data/words.vocab".
        """
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("Downloading spacy en_core_web_sm model...")
            os.system("python -m spacy download en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm")
            
        with open(vocab_path, 'r') as f:
            self.extractor = FeatureExtractor(f)
            
        self.parser = Parser(self.extractor, model_path)
    
    def validate_input(self, text: str) -> str:
        """Validates input text for length, emptiness, and character sets.

        Args:
            text (str): Raw input sentence.

        Raises:
            ValueError: If input is empty, too long, or unsupported format.

        Returns:
            str: Cleaned text.
        """
        if not text or not text.strip():
            raise ValueError("Input string cannot be empty.")
            
        if len(text) > 1000:
            raise ValueError("Input sentence is too long (maximum 1000 characters).")
            
        # Check for entirely non-english / non-ascii characters
        # We allow it, but we can issue a warning or raise an exception based on prompt requests.
        # "handle non-English characters gracefully"
        if not re.match(r'^[\x00-\x7F\u2018\u2019\u201C\u201D\u2014]+$', text):
             print("Warning: Input contains non-ASCII characters. The model is optimized for English.")

        return text.strip()

    def parse(self, text: str) -> DependencyStructure:
        """Parses a raw text string and returns the dependency structure.

        Args:
            text (str): The raw input sentence.

        Returns:
            DependencyStructure: The dependency tree representation.
        """
        text = self.validate_input(text)
        
        # Tokenize and POS tag
        doc = self.nlp(text)
        words = [None] + [token.text for token in doc]
        pos = [None] + [token.tag_ for token in doc]  # Use fine-grained POS tags like NNP, CD
        
        # Predict using the beam search decoder
        deps = self.parser.parse_sentence(words, pos, beam_size=4)
        return deps

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python inference.py <model_path> [\"sentence to parse\"]")
        sys.exit(1)
        
    model_path = sys.argv[1]
    
    inference = DependencyParserInference(model_path)
    
    text = "The quick brown fox jumps over the lazy dog."
    if len(sys.argv) > 2:
        text = sys.argv[2]
        
    print(f"Input: {text}")
    print("\nValidating and Parsing...")
    try:
        deps = inference.parse(text)
        print("\nDependency Graph (CoNLL format):")
        print(deps.print_conll())
    except Exception as e:
        print(f"Error during parsing: {e}")
