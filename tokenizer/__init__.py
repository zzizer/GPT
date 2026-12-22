from .char import CharTokenizer
from .bpe import BPETokenizer

def from_dict(d):
    if d["type"] == "char":
        return CharTokenizer(d["chars"])
    
    return BPETokenizer(d["merges"])