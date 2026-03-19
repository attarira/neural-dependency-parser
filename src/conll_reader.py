import sys
from collections import defaultdict
from typing import Optional, List, Dict, Iterator, TextIO, Any


class DependencyEdge:
    """Represents a single dependency edge.
    
    Attributes:
        id (int): Identifier for the token.
        word (str): The token word.
        pos (str): Part-of-speech tag.
        head (int): Identifier of the parent token.
        deprel (str): Dependency relation label.
    """

    def __init__(self, ident: int, word: str, pos: str, head: int, deprel: str) -> None:
        """Initializes a DependencyEdge.

        Args:
            ident (int): Identifier for the token.
            word (str): The token word.
            pos (str): Part-of-speech tag.
            head (int): Identifier of the parent token.
            deprel (str): Dependency relation label.
        """
        self.id = ident
        self.word = word
        self.pos = pos
        self.head = head
        self.deprel = deprel
    
    def print_conll(self) -> str:
        """Formats the dependency edge as a CoNLL string.

        Returns:
            str: CoNLL formatted string.
        """
        return f"{self.id}\t{self.word}\t_\t_\t{self.pos}\t_\t{self.head}\t{self.deprel}\t_\t_"
    

def parse_conll_relation(s: str) -> DependencyEdge:
    """Parses a CoNLL formatted string into a DependencyEdge.

    Args:
        s (str): CoNLL formatted string representing one relation.

    Returns:
        DependencyEdge: The parsed dependency relation.
    """
    fields = s.split('\t')
    ident_s, word, lemma, upos, pos, feats, head_s, deprel, deps, misc = fields
    ident = int(ident_s)
    head = int(head_s)
    return DependencyEdge(ident, word, pos, head, deprel)


class DependencyStructure:
    """Represents a full dependency structure for a sentence.
    
    Attributes:
        deprels (Dict[int, DependencyEdge]): Dictionary mapping token IDs to edges.
        root (Optional[int]): Identifier of the root token.
        parent_to_children (Dict[int, List[int]]): Adjacency list of parent to children IDs.
    """
    
    def __init__(self) -> None:
        """Initializes an empty DependencyStructure."""
        self.deprels: Dict[int, DependencyEdge] = {}
        self.root: Optional[int] = None
        self.parent_to_children: Dict[int, List[int]] = defaultdict(list)
   
    def add_deprel(self, deprel: DependencyEdge) -> None:
        """Adds a dependency relation to the structure.

        Args:
            deprel (DependencyEdge): The dependency relation to add.
        """
        self.deprels[deprel.id] = deprel
        self.parent_to_children[deprel.head].append(deprel.id)
        if deprel.head == 0:
            self.root = deprel.id
    
    def __str__(self) -> str:
        """Returns a string representation of the relations."""
        return "\n".join(str(v) for v in self.deprels.values())
        
    def print_tree(self, parent: Optional[int] = None) -> str:
        """Returns a tree structure formatted string.

        Args:
            parent (Optional[int], optional): Parent node identifier. Defaults to None.

        Returns:
            str: Tree formatted string.
        """
        if not parent:
            return self.print_tree(parent=self.root)
       
        if self.deprels[parent].head == parent:
            return self.deprels[parent].word
    
        children = [self.print_tree(child) for child in self.parent_to_children[parent]]
        child_str = " ".join(children)
        return f"({self.deprels[parent].word} {child_str})"
    
    def words(self) -> List[Optional[str]]:
        """Returns the list of words in the sentence (1-indexed).

        Returns:
            List[Optional[str]]: List of words with None at index 0.
        """
        return [None] + [x.word for _, x in sorted(self.deprels.items())]
    
    def pos(self) -> List[Optional[str]]:
        """Returns the list of part-of-speech tags in the sentence (1-indexed).

        Returns:
            List[Optional[str]]: List of POS tags with None at index 0.
        """
        return [None] + [x.pos for _, x in sorted(self.deprels.items())]
    
    def print_conll(self) -> str:
        """Formats the entire dependency structure as a CoNLL string block.

        Returns:
            str: CoNLL string representation of the sentence.
        """
        deprels = [v for _, v in sorted(self.deprels.items())]
        return "\n".join(deprel.print_conll() for deprel in deprels)


def conll_reader(input_file: TextIO) -> Iterator[DependencyStructure]:
    """Generates DependencyStructure objects by reading a CoNLL file.

    Args:
        input_file (TextIO): Open file object reading CoNLL data.

    Yields:
        Iterator[DependencyStructure]: Iterator over dependency structures.
    """
    current_deps = DependencyStructure() 
    while True:
        line = input_file.readline().strip()
        if not line and current_deps.deprels:
            yield current_deps
            current_deps = DependencyStructure() 
            line = input_file.readline().strip()
            if not line:  
                break
        if line:
            current_deps.add_deprel(parse_conll_relation(line))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        with open(sys.argv[1], 'r') as in_file:
            relations = set()
            for deps in conll_reader(in_file):
                for deprel in deps.deprels.values(): 
                    relations.add(deprel.deprel)       
                print(deps.print_tree())
