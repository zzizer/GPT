import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tokenizer import BPETokenizer, CharTokenizer

text = """Amara took the goat to the market. At the market, the goat found a red ball. Amara was happy, and they went home.

Okello took the dog to the river. At the river, the dog found some bread. Okello was tired, and they went home.

Nia took the cat to the school. At the school, the cat found a blue cup. Nia was surprised, and they went home.

Juma took the hen to the farm. At the farm, the hen found a small box. Juma was calm, and they went home.

Q: What is the capital of Kenya?
A: Nairobi

Q: What is the capital of Uganda?
A: Kampala

Q: What colour is the sky?
A: blue

Q: What is 6 plus 3?
A: 9

47+38=85

90-12=78

15+27=42

""" * 20 

sample = "Amara took the goat to the market."

char = CharTokenizer.train(text)
print("text length:", len(text), "characters")
print("char vocab:", char.vocab_size)
print("char ids:  ", char.encode(sample)[:12], "...", len(char.encode(sample)), "tokens\n\n")

bpe = BPETokenizer.train(text, vocab_size=300, verbose=True)
ids = bpe.encode(sample)
print("bpe vocab: ", bpe.vocab_size)
print("bpe pieces:", [bpe.decode([i]) for i in ids], len(ids), "tokens")
print("round trip:", bpe.decode(bpe.encode("café 日本")) == "café 日本")
