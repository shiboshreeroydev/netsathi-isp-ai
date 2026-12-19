"""Own byte-level BPE tokenizer for NetSathi v2.0, trained from scratch.

NetSathi v2.0 -- ISP server management AI, developed and designed by
Shiboshree Roy.

Design (chosen for honest GGUF / llama.cpp compatibility):

* GPT-2-style byte-level BPE. Every byte 0-255 is a base token, mapped
  through the standard GPT-2 byte->unicode alphabet (space -> 'Ġ',
  newline -> 'Ċ', ...), so any UTF-8 text -- Bangla included -- round
  trips exactly and there is never an unknown token in practice.
* GPT-2 pre-tokenisation (contractions / optional-space + letters /
  numbers / punctuation / whitespace runs), implemented by hand with
  ``unicodedata`` categories. This matches what llama.cpp does for
  ``tokenizer.ggml.model = "gpt2"`` with ``tokenizer.ggml.pre =
  "gpt-2"``, so a prompt is segmented the same way in Ollama as it was
  in training. Known trade-off: Bangla vowel signs / virama are Unicode
  category M, not L, so GPT-2 pre-tokenisation splits them from their
  base consonants (e.g. "সমস্যা" -> "সমস" + "্" + "য" + "া"). Merges are
  still learned inside each piece and decoding is exact; it costs some
  tokens on Bangla text, which we accept for llama.cpp compatibility.
* Special tokens occupy ids 0-3: <|pad|>, <|bos|>, <|eos|>, <|unk|>.
  Byte tokens are ids 4-259 (id = 4 + byte value); each merge appends
  one token. ``tokens`` (id-ordered strings in the byte alphabet) and
  ``merges`` (pairs of token strings, in rank order) are exactly what
  the GGUF exporter writes as ``tokenizer.ggml.tokens`` /
  ``tokenizer.ggml.merges``.

Training uses word-frequency BPE with an inverted pair index and a lazy
heap, so training an 8192 vocab on the 60k-example corpus takes
minutes in pure Python, not hours (naive recount-per-merge would not).
"""

from __future__ import annotations

import argparse
import heapq
import json
import os
import re
import unicodedata
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

SPECIAL_TOKENS: Dict[str, str] = {
    "pad": "<|pad|>",
    "bos": "<|bos|>",
    "eos": "<|eos|>",
    "unk": "<|unk|>",
}
PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3
_N_SPECIAL = len(SPECIAL_TOKENS)
FIRST_BYTE_ID = _N_SPECIAL  # byte b -> id FIRST_BYTE_ID + b


def _byte_encoder() -> Dict[int, str]:
    """Standard GPT-2 byte -> printable-unicode-char mapping."""
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_ENCODER: Dict[int, str] = _byte_encoder()
BYTE_DECODER: Dict[str, int] = {c: b for b, c in BYTE_ENCODER.items()}

_CONTRACTIONS = ("'re", "'ve", "'ll", "'s", "'t", "'m", "'d")


def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch).startswith("L")


def _is_number(ch: str) -> bool:
    return unicodedata.category(ch).startswith("N")


def pretokenize(text: str) -> List[str]:
    """Split text the way the GPT-2 regex does.

    Equivalent to
    ``'(?:[sdmt]|ll|ve|re)| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+``
    (the ``regex`` module's \\p classes are not in the stdlib, hence the
    manual scanner). Concatenating the pieces reproduces ``text``.
    """
    pieces: List[str] = []
    i, n = 0, len(text)
    while i < n:
        # Contractions: 's 't 'm 'd 're 've 'll (lowercase, as GPT-2).
        matched = False
        if text[i] == "'":
            for c in _CONTRACTIONS:
                if text.startswith(c, i):
                    pieces.append(c)
                    i += len(c)
                    matched = True
                    break
            if matched:
                continue
        # Optional single leading space, then a letter / number /
        # punctuation run. The space only attaches if a non-space
        # follows it.
        j = i
        if text[j] == " " and j + 1 < n and not text[j + 1].isspace():
            j += 1
        if j < n and not text[j].isspace():
            ch = text[j]
            if _is_letter(ch):
                pred = _is_letter
            elif _is_number(ch):
                pred = _is_number
            else:  # punctuation / symbol / mark run
                pred = lambda c: (not c.isspace() and not _is_letter(c)
                                  and not _is_number(c))
            k = j
            while k < n and pred(text[k]):
                k += 1
            pieces.append(text[i:k])
            i = k
            continue
        # Whitespace run: \s+(?!\S) leaves the last whitespace char to
        # attach to the following word; a lone whitespace char before a
        # word (e.g. "\nFAULT") is its own piece.
        k = i
        while k < n and text[k].isspace():
            k += 1
        if k == n or k - i == 1:
            pieces.append(text[i:k])
            i = k
        else:
            pieces.append(text[i:k - 1])
            i = k - 1
    return pieces


class BPETokenizer:
    """Byte-level BPE tokenizer (see module docstring)."""

    def __init__(self, tokens: List[str],
                 merges: List[Tuple[str, str]]) -> None:
        if len(tokens) < FIRST_BYTE_ID + 256:
            raise ValueError("token list must contain specials + 256 bytes")
        self.tokens = list(tokens)
        self.merges = [(a, b) for a, b in merges]
        self._token_to_id = {t: i for i, t in enumerate(self.tokens)}
        if len(self._token_to_id) != len(self.tokens):
            raise ValueError("duplicate token strings in vocabulary")
        self._ranks: Dict[Tuple[int, int], int] = {}
        for rank, (a, b) in enumerate(self.merges):
            self._ranks[(self._token_to_id[a], self._token_to_id[b])] = rank
        self._special_ids = {tok: self._token_to_id[tok]
                             for tok in SPECIAL_TOKENS.values()}
        self._special_re = re.compile(
            "(" + "|".join(re.escape(t) for t in SPECIAL_TOKENS.values()) + ")")
        self._cache: Dict[str, Tuple[int, ...]] = {}

    # -- basic properties -------------------------------------------------
    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    @property
    def pad_id(self) -> int:
        return PAD_ID

    @property
    def bos_id(self) -> int:
        return BOS_ID

    @property
    def eos_id(self) -> int:
        return EOS_ID

    @property
    def unk_id(self) -> int:
        return UNK_ID

    def token_types(self) -> List[int]:
        """GGUF ``tokenizer.ggml.token_type`` values.

        llama.cpp enum: 1=NORMAL, 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED,
        5=UNUSED, 6=BYTE (6 is for SentencePiece byte-fallback pieces;
        GPT-2 byte-level tokens are NORMAL). PAD/BOS/EOS are CONTROL,
        UNK is UNKNOWN, everything else NORMAL.
        """
        types = [1] * self.vocab_size
        types[PAD_ID] = types[BOS_ID] = types[EOS_ID] = 3
        types[UNK_ID] = 2
        return types

    # -- encode / decode --------------------------------------------------
    def _encode_pretoken(self, piece: str) -> Tuple[int, ...]:
        cached = self._cache.get(piece)
        if cached is not None:
            return cached
        ids = [FIRST_BYTE_ID + b for b in piece.encode("utf-8")]
        while len(ids) > 1:
            best_rank, best_pair = None, None
            for pair in zip(ids, ids[1:]):
                rank = self._ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_pair = rank, pair
            if best_pair is None:
                break
            merged: List[int] = []
            i = 0
            new_id = FIRST_BYTE_ID + 256 + best_rank
            while i < len(ids):
                if (i + 1 < len(ids) and ids[i] == best_pair[0]
                        and ids[i + 1] == best_pair[1]):
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        result = tuple(ids)
        if len(self._cache) < 1_000_000:
            self._cache[piece] = result
        return result

    def encode(self, text: str, add_bos: bool = False,
               add_eos: bool = False) -> List[int]:
        """Encode text to ids. Special-token literals in ``text`` are
        recognised and emitted as their special ids."""
        ids: List[int] = [BOS_ID] if add_bos else []
        for segment in self._special_re.split(text):
            if not segment:
                continue
            special = self._special_ids.get(segment)
            if special is not None:
                ids.append(special)
            else:
                for piece in pretokenize(segment):
                    ids.extend(self._encode_pretoken(piece))
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def decode(self, ids: Sequence[int], skip_special: bool = False,
               errors: str = "replace") -> str:
        """Decode ids to text. Byte tokens are mapped back through the
        GPT-2 byte alphabet and UTF-8 decoded; ``errors='replace'``
        (default) keeps generation output printable even if the model
        emits a partial UTF-8 sequence."""
        parts: List[str] = []
        byte_buf = bytearray()

        def flush() -> None:
            if byte_buf:
                parts.append(bytes(byte_buf).decode("utf-8", errors=errors))
                byte_buf.clear()

        for tid in ids:
            if tid < FIRST_BYTE_ID:
                flush()
                if not skip_special:
                    parts.append(self.tokens[tid])
            else:
                for ch in self.tokens[tid]:
                    byte_buf.append(BYTE_DECODER[ch])
        flush()
        return "".join(parts)

    # -- persistence --------------------------------------------------------
    def save(self, path: str) -> None:
        data = {
            "format": "netsathi-bpe-v1",
            "byte_level": True,
            "pretokenizer": "gpt-2",
            "special_tokens": {name: {"id": self._token_to_id[tok], "token": tok}
                               for name, tok in SPECIAL_TOKENS.items()},
            "tokens": self.tokens,
            "merges": [[a, b] for a, b in self.merges],
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if data.get("format") != "netsathi-bpe-v1":
            raise ValueError(f"unsupported tokenizer format in {path}")
        tokens = data["tokens"]
        merges = [(a, b) for a, b in data["merges"]]
        # Sanity: merge i must create tokens[FIRST_BYTE_ID + 256 + i].
        for rank, (a, b) in enumerate(merges):
            if tokens[FIRST_BYTE_ID + 256 + rank] != a + b:
                raise ValueError(f"merge {rank} inconsistent with vocabulary")
        return cls(tokens, merges)

    # -- training -----------------------------------------------------------
    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int = 8192,
              min_pair_count: int = 2) -> "BPETokenizer":
        """Train BPE from scratch on an iterable of texts.

        Stops early (smaller vocab) if no pair occurs at least
        ``min_pair_count`` times -- e.g. a tiny smoke corpus cannot
        support 8192 merges.
        """
        if vocab_size < FIRST_BYTE_ID + 256:
            raise ValueError(f"vocab_size must be >= {FIRST_BYTE_ID + 256}")
        word_freq: Counter = Counter()
        for text in texts:
            for segment in re.split(
                    "(" + "|".join(re.escape(t)
                                   for t in SPECIAL_TOKENS.values()) + ")",
                    text):
                if segment and segment not in SPECIAL_TOKENS.values():
                    word_freq.update(pretokenize(segment))

        words: List[List[int]] = []
        freqs: List[int] = []
        for piece, freq in word_freq.items():
            words.append([FIRST_BYTE_ID + b for b in piece.encode("utf-8")])
            freqs.append(freq)

        pair_counts: Counter = Counter()
        pair_words: Dict[Tuple[int, int], set] = {}
        for idx, word in enumerate(words):
            for pair in zip(word, word[1:]):
                pair_counts[pair] += freqs[idx]
                pair_words.setdefault(pair, set()).add(idx)
        heap = [(-count, pair) for pair, count in pair_counts.items()]
        heapq.heapify(heap)

        tokens = [SPECIAL_TOKENS[name] for name in ("pad", "bos", "eos", "unk")]
        tokens += [BYTE_ENCODER[b] for b in range(256)]
        merges: List[Tuple[str, str]] = []

        while len(tokens) < vocab_size:
            best_pair, best_count = None, 0
            while heap:
                neg_count, pair = heap[0]
                if pair_counts.get(pair, 0) == -neg_count and -neg_count > 0:
                    best_pair, best_count = pair, -neg_count
                    break
                heapq.heappop(heap)  # stale entry
            if best_pair is None or best_count < min_pair_count:
                break
            heapq.heappop(heap)
            new_id = len(tokens)
            merges.append((tokens[best_pair[0]], tokens[best_pair[1]]))
            tokens.append(tokens[best_pair[0]] + tokens[best_pair[1]])

            changed = set()
            for idx in list(pair_words.get(best_pair, ())):
                word, freq = words[idx], freqs[idx]
                old_pairs = list(zip(word, word[1:]))
                merged: List[int] = []
                i = 0
                while i < len(word):
                    if (i + 1 < len(word) and word[i] == best_pair[0]
                            and word[i + 1] == best_pair[1]):
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(word[i])
                        i += 1
                if merged == word:
                    continue
                new_pairs = list(zip(merged, merged[1:]))
                for pair in old_pairs:
                    pair_counts[pair] -= freq
                    changed.add(pair)
                for pair in new_pairs:
                    pair_counts[pair] += freq
                    changed.add(pair)
                for pair in set(old_pairs) - set(new_pairs):
                    pair_words[pair].discard(idx)
                for pair in set(new_pairs):
                    pair_words.setdefault(pair, set()).add(idx)
                words[idx] = merged
            pair_words.pop(best_pair, None)
            pair_counts.pop(best_pair, None)
            for pair in changed:
                count = pair_counts.get(pair, 0)
                if count > 0:
                    heapq.heappush(heap, (-count, pair))
        return cls(tokens, merges)

    @classmethod
    def train_from_corpus(cls, corpus: str, vocab_size: int = 8192,
                          min_pair_count: int = 2) -> "BPETokenizer":
        """Train from a corpus file or directory.

        ``.jsonl`` rows contribute ``INPUT: ...\\nOUTPUT:\\n...`` when
        they have input/output fields (so the prompt scaffolding tokens
        are learned), else their text/input/output field; ``.txt`` /
        ``.md`` files contribute their whole contents. A directory is
        walked recursively.
        """
        return cls.train(iter_corpus_texts(corpus), vocab_size=vocab_size,
                         min_pair_count=min_pair_count)


def iter_corpus_texts(corpus: str) -> Iterable[str]:
    paths: List[str] = []
    if os.path.isdir(corpus):
        for root, _dirs, files in os.walk(corpus):
            for name in sorted(files):
                if name.endswith((".jsonl", ".txt", ".md")):
                    paths.append(os.path.join(root, name))
    else:
        paths = [corpus]
    if not paths:
        raise ValueError(f"no corpus files found at {corpus}")
    for path in paths:
        if path.endswith(".jsonl"):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    if row.get("input") and row.get("output"):
                        yield f"INPUT: {row['input']}\nOUTPUT:\n{row['output']}"
                    else:
                        for key in ("text", "input", "output"):
                            if row.get(key):
                                yield row[key]
        else:
            with open(path, encoding="utf-8") as fh:
                yield fh.read()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the NetSathi v2.0 BPE tokenizer from scratch")
    parser.add_argument("--corpus", required=True,
                        help="corpus file (.jsonl/.txt/.md) or directory")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--out", required=True, help="output tokenizer.json")
    args = parser.parse_args()
    tok = BPETokenizer.train_from_corpus(args.corpus,
                                         vocab_size=args.vocab_size)
    tok.save(args.out)
    print(f"trained vocab_size={tok.vocab_size} merges={len(tok.merges)} "
          f"-> {args.out}")


if __name__ == "__main__":
    main()
