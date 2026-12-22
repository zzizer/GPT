

class CharTokenizer:
    def __init__(self, chars):
        self.chars = chars
        self.ids = {ch: i for i, ch in enumerate(chars)}
        
    @classmethod
    def train(cls, texts):
        return cls(sorted(set(texts)))
    
    @property
    def vocab_size(self):
        return len(self.chars)
    
    def encode(self, text):
        return [self.ids[ch] for ch in text]
    
    def decode(self, ids):
        return ''.join(self.chars[i] for i in ids)
    
    def to_dict(self):
        return {"type": "char", "chars": self.chars,}
