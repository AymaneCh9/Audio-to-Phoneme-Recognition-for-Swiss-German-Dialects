"""Phone Error Rate (PER), as defined in the project brief.

Core logic taken unchanged from the baseline notebook:
spaces removed, one Unicode character = one unit, edit distance with jiwer.
"""
import jiwer  # pip install jiwer


def tokenize_reference(text: str) -> list[str]:
    """Remove all whitespace, then split into single Unicode characters."""
    return list("".join(text.split()))


def compute_per(references: list[str], predictions: list[str]) -> dict:
    """PER over many utterances: total errors / total reference characters."""
    assert len(references) == len(predictions), "As many predictions as references are needed"

    refs = [" ".join(tokenize_reference(text)) for text in references]
    hyps = [" ".join(tokenize_reference(text)) for text in predictions]

    result = jiwer.process_words(refs, hyps)

    return {
        "PER": result.wer,
        "n_reference_phonemes": result.hits + result.substitutions + result.deletions,
        "substitutions": result.substitutions,
        "deletions": result.deletions,
        "insertions": result.insertions,
        "hits": result.hits,
    }


if __name__ == "__main__":
    # Hand-checked cases: (reference, prediction, expected PER)
    cases = [
        ("abc", "abc", 0 / 3),      # identical
        ("abc", "abd", 1 / 3),      # 1 substitution
        ("abc", "ab", 1 / 3),       # 1 deletion
        ("ab", "abc", 1 / 2),       # 1 insertion
        ("a b c", "abc", 0 / 3),    # spaces ignored
        ("tsiːt", "tsit", 1 / 5),   # "ː" is its own character: 1 deletion out of 5
        ("abc", "", 3 / 3),         # empty prediction: everything deleted
    ]
    for ref, hyp, expected in cases:
        got = compute_per([ref], [hyp])["PER"]
        assert abs(got - expected) < 1e-12, f"{ref!r} vs {hyp!r}: got {got}, expected {expected}"
    print("All PER tests passed")