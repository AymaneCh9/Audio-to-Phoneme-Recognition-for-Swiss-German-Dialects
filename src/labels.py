"""Turn IPA labels into numbers for training, and model outputs back into IPA text."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VOCAB_FILE = ROOT / "data/vocab/train_vocab.json"


def load_vocab(path: Path = VOCAB_FILE) -> dict[str, int]:
    """Read the vocabulary {symbol: number} and check its special entries."""
    with open(path, encoding="utf-8") as f:
        vocab = json.load(f)
    assert vocab["<pad>"] == 0, "<pad> must be 0: it is also the CTC blank"
    assert vocab["<unk>"] == 1, "<unk> must be 1"
    return vocab


class LabelCodec:
    """Encode labels into numbers and decode model outputs into text."""

    def __init__(self, vocab: dict[str, int]):
        self.vocab = vocab
        self.id_to_symbol = {i: s for s, i in vocab.items()}
        self.blank_id = vocab["<pad>"]
        self.unk_id = vocab["<unk>"]

    def encode(self, label: str) -> list[int]:
        """IPA label -> numbers. Spaces removed; an unknown character becomes <unk>."""
        
        chars = "".join(label.split())
        return [self.vocab.get(ch, self.unk_id) for ch in chars]

    def decode(self, frame_ids: list[int]) -> str:
        """One number per frame -> IPA text, with the CTC rule:
        merge identical neighbours, then remove blanks (and <unk>)."""
        
        symbols = []
        previous = None
        for i in frame_ids:
            if i != previous and i not in (self.blank_id, self.unk_id):
                symbols.append(self.id_to_symbol[i])
            previous = i
        return "".join(symbols)


if __name__ == "__main__":
    codec = LabelCodec(load_vocab())
    v = codec.vocab
    t, s, i, long, blank = v["t"], v["s"], v["i"], v["ː"], v["<pad>"]

    # encode: spaces removed, one number per character, unknown -> <unk>
    assert codec.encode("ts iːt") == [t, s, i, long, t]
    assert codec.encode("ɛ") == [codec.unk_id], "ɛ is not in the vocabulary"

    # decode: repeated frames merged, blanks removed
    assert codec.decode([t, t, blank, s, i, i, long, blank, t]) == "tsiːt"
    # a blank between two identical symbols keeps both
    assert codec.decode([t, t, blank, t]) == "tt"
    # only blanks -> empty prediction
    assert codec.decode([blank, blank, blank]) == ""
    print("All label tests passed")