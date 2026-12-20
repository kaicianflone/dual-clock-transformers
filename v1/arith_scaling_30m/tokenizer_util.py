"""ByteLevel BPE tokenizer with strictly enforced single-digit splitting (0-9)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List
import json

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from config import VOCAB_SIZE


SPECIAL_TOKENS = ["<|eos|>", "<|pad|>"]
EOS_TOKEN = "<|eos|>"
PAD_TOKEN = "<|pad|>"


def build_single_digit_bpe_tokenizer(
    text_iterator: Iterable[str],
    vocab_size: int = VOCAB_SIZE,
    min_frequency: int = 2,
) -> Tokenizer:
    """Train a ByteLevel BPE tokenizer where every ASCII digit 0-9 is strictly atomic.

    Pre-tokenization isolates every [0-9] and [+-=] BEFORE ByteLevel BPE runs,
    so BPE merges can never combine adjacent digits or merge a digit with a space/operator.
    """
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(pattern=Regex(r"[0-9]"), behavior="isolated"),
            pre_tokenizers.Split(pattern=Regex(r"[+\-=]"), behavior="isolated"),
            pre_tokenizers.Split(
                pattern=Regex(
                    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
                ),
                behavior="isolated",
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(text_iterator, trainer=trainer)
    verify_single_digit_invariants(tok)
    return tok


def load_tokenizer(path: Path | str) -> Tokenizer:
    tok = Tokenizer.from_file(str(path))
    verify_single_digit_invariants(tok)
    return tok


def get_digit_token_ids(tok: Tokenizer) -> Dict[str, int]:
    """Return mapping '0'..'9' -> token_id, asserting each is a single atomic token."""
    mapping: Dict[str, int] = {}
    for d in "0123456789":
        ids = tok.encode(d).ids
        if len(ids) != 1:
            raise AssertionError(f"Digit {d!r} did not encode to 1 token: {ids}")
        mapping[d] = ids[0]
    if len(set(mapping.values())) != 10:
        raise AssertionError(f"Digit token IDs are not distinct: {mapping}")
    return mapping


def verify_single_digit_invariants(tok: Tokenizer) -> Dict[str, object]:
    """Verify mathematically that NO multi-digit or digit-containing merge exists."""
    digit_ids = get_digit_token_ids(tok)
    vocab = tok.get_vocab()

    # 1. Check entire vocabulary: any token containing a digit must have decoded length 1
    bad_vocab_tokens: List[str] = []
    for tok_str in vocab:
        if tok_str in SPECIAL_TOKENS:
            continue
        if any("0" <= ch <= "9" for ch in tok_str):
            if len(tok_str) != 1:
                bad_vocab_tokens.append(tok_str)
    if bad_vocab_tokens:
        raise AssertionError(
            f"Found {len(bad_vocab_tokens)} multi-char digit tokens in vocab: {bad_vocab_tokens[:10]}"
        )

    # 2. Check multi-digit numbers split into exact single-digit IDs
    test_numbers = ["00", "42", "999", "1000", "9999", "10000", "123456", "9876543", "10000000"]
    for num in test_numbers:
        ids = tok.encode(num).ids
        expected = [digit_ids[ch] for ch in num]
        if ids != expected:
            raise AssertionError(f"Number {num!r} encoded to {ids}, expected {expected}")

    # 3. Check arithmetic prompt prefix-exactness (no cross-boundary merge at '= ')
    prompt = "Add: 4998 + 5003 = "
    ans = "10001"
    full_ids = tok.encode(prompt + ans + "\n").ids
    prompt_ids = tok.encode(prompt).ids
    ans_ids = tok.encode(ans).ids
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise AssertionError("Prompt prefix changed when answer was appended!")
    if full_ids[len(prompt_ids) : len(prompt_ids) + len(ans_ids)] != ans_ids:
        raise AssertionError("Answer digit tokens changed when appended to prompt!")

    return {
        "vocab_size": tok.get_vocab_size(),
        "eos_id": tok.token_to_id(EOS_TOKEN),
        "pad_id": tok.token_to_id(PAD_TOKEN),
        "digit_ids": digit_ids,
        "verified_single_digit_strict": True,
    }


def save_tokenizer_with_meta(tok: Tokenizer, out_path: Path | str) -> Dict[str, object]:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = verify_single_digit_invariants(tok)
    tok.save(str(out_path))
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
