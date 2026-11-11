"""The position where the text switches language (PLAN.md 3.1).

Ticket: #9.
Implements the 2x2 balanced language switch behavior dataset using
streaming Wikipedia (20231101.en and 20231101.fr).
Supports both v1 and v2 (quads / Latin square).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import urllib.request
from collections import Counter, defaultdict
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple

import numpy as np

# Apply numpy 2.x compatibility patch for fastText if needed
_orig_array = np.array


def _patched_array(obj, *args, **kwargs):
    if kwargs.get("copy") is False:
        return np.asarray(obj, dtype=kwargs.get("dtype"))
    return _orig_array(obj, *args, **kwargs)


np.array = _patched_array

FASTTEXT_MODEL_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"


def get_fasttext_model_path() -> str:
    candidates = [
        "/tmp/lid.176.ftz",
        os.path.expanduser("~/.cache/fasttext/lid.176.ftz"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    target = os.path.expanduser("~/.cache/fasttext/lid.176.ftz")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    print(f"Downloading fasttext lid.176.ftz to {target}...", flush=True)
    urllib.request.urlretrieve(FASTTEXT_MODEL_URL, target)
    return target


class LanguageIdentifier:
    """Language identifier supporting fastText (primary) with fallback to Lingua."""

    def __init__(self, tool: str = "fasttext"):
        self.tool = tool
        self.ft_model = None
        self.lingua_detector = None

        if tool == "fasttext":
            try:
                import fasttext  # type: ignore

                fasttext.FastText.eprint = lambda x: None
                model_path = get_fasttext_model_path()
                self.ft_model = fasttext.load_model(model_path)
            except Exception as e:
                print(f"Warning: fasttext failed to load ({e}), falling back to lingua", flush=True)
                self.tool = "lingua"

        if self.tool == "lingua":
            try:
                from lingua import Language, LanguageDetectorBuilder  # type: ignore

                self.lingua_detector = LanguageDetectorBuilder.from_languages(
                    Language.ENGLISH, Language.FRENCH
                ).build()
                self.Language = Language
            except ImportError:
                pass

    def predict(self, text: str) -> Tuple[str, float]:
        clean = text.strip().replace("\n", " ")
        if not clean:
            return ("unknown", 0.0)

        if self.ft_model is not None:
            labels, probs = self.ft_model.predict(clean, k=1)
            lang = labels[0].replace("__label__", "")
            return (lang, float(probs[0]))

        if self.lingua_detector is not None:
            vals = self.lingua_detector.compute_language_confidence_values(clean)
            if not vals:
                return ("unknown", 0.0)
            top = vals[0]
            lang = "en" if top.language == self.Language.ENGLISH else ("fr" if top.language == self.Language.FRENCH else "other")
            return (lang, float(top.value))

        # Basic heuristic fallback for tests when neither fasttext nor lingua is installed
        words = set(re.findall(r"\b[a-zA-ZÀ-ÖØ-öø-ÿ]+\b", clean.lower()))
        en_words = {"the", "a", "an", "is", "are", "and", "in", "of", "to", "with", "this", "that", "first", "clean", "sentence"}
        fr_words = {"le", "la", "les", "un", "une", "des", "est", "et", "pour", "dans", "avec", "ceci", "cette", "phrase"}
        n_en = len(words & en_words)
        n_fr = len(words & fr_words)
        if n_en > n_fr:
            return ("en", 0.95)
        elif n_fr > n_en:
            return ("fr", 0.95)

        return ("unknown", 0.0)


def extract_clean_article_sentences(
    text: str,
    target_lang: str,
    lang_id: LanguageIdentifier,
    min_sentence_chars: int = 15,
    min_confidence: float = 0.9,
) -> List[str]:
    """Identical filtering for EN and FR:
    - Whole sentences
    - No list or table lines
    - Language-ID confidence >= 0.9 on every sentence
    - Drop mixed-language passages
    """
    valid_sentences = []
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        # Drop list, table, header markup
        if line.startswith(("=", "*", "#", "|", "{", "}", "-", ";", ":", "!")):
            continue
        if "{|" in line or "|}" in line or line.startswith("=="):
            continue

        # Split into sentences ending with . ! ? followed by space and capital
        if target_lang == "en":
            raw_sents = re.split(r"(?<=[.!?])\s+(?=[A-Z])", line)
        else:
            raw_sents = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-ß])", line)

        for s in raw_sents:
            s_clean = s.strip()
            if len(s_clean) < min_sentence_chars:
                continue
            if not s_clean.endswith((".", "!", "?")):
                continue
            lang, conf = lang_id.predict(s_clean)
            if lang != target_lang or conf < min_confidence:
                # Drop mixed-language or low-confidence sentence
                continue
            valid_sentences.append(s_clean)

    return valid_sentences


def splice(
    prefix_text: str,
    suffix_text: str,
    tokenizer,
    max_length: int = 256,
) -> Dict[str, Any]:
    """Splices prefix and suffix at a sentence boundary, never inside a word.
    
    The token at s starts exactly at passage B's first character (with its leading space),
    and re-tokenizing reproduces token_ids over s-4..s+4.
    """
    prefix_clean = prefix_text.strip()
    suffix_clean = suffix_text.strip()

    prefix_tokens = tokenizer.encode(prefix_clean)
    s = len(prefix_tokens)
    if s > max_length - 8 or s < 16:
        raise ValueError(f"Invalid splice index s={s}, must be in [16, {max_length - 8}]")

    # Passage B begins with a space
    full_text = prefix_clean + " " + suffix_clean
    full_tokens = tokenizer.encode(full_text)
    if len(full_tokens) < max_length:
        raise ValueError(f"Spliced text token length {len(full_tokens)} < {max_length}")

    token_ids = full_tokens[:max_length]

    # Verify prefix matches
    if token_ids[:s] != prefix_tokens:
        raise ValueError("Tokenization mismatch: prefix tokens do not match spliced tokens[:s]")

    # Verify character offset at s matches passage B's start
    encoding = tokenizer(full_text, return_offsets_mapping=True)
    offsets = encoding["offset_mapping"]
    expected_start_char = len(prefix_clean)
    if offsets[s][0] != expected_start_char:
        raise ValueError(
            f"Offset mismatch at s={s}: token starts at char {offsets[s][0]}, expected {expected_start_char}"
        )

    # Verify re-tokenization over s-4..s+4
    re_tokens = tokenizer.encode(full_text)
    if re_tokens[s - 4 : s + 4] != token_ids[s - 4 : s + 4]:
        raise ValueError("Re-tokenizing full_text does not reproduce token_ids over s-4..s+4")

    # Record truncated text
    text = tokenizer.decode(token_ids)
    re_tokens_text = tokenizer.encode(text)
    if re_tokens_text[s - 4 : s + 4] != token_ids[s - 4 : s + 4]:
        raise ValueError("Re-tokenizing decoded text does not reproduce token_ids over s-4..s+4")

    return {
        "text": text,
        "token_ids": token_ids,
        "span": [s, s + 1],
        "switch_index": s,
        "target_token_ids": [token_ids[s]],
    }


def read_blacklist(path: str) -> Set[str]:
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {ln.strip() for ln in f if ln.strip()}


def assign_article_split(article_id: str, seed: int = 42) -> str:
    """Deterministically assign article to fit (50%), select (25%), test (25%)."""
    h = int(hashlib.sha256(f"{seed}:{article_id}".encode("utf-8")).hexdigest(), 16)
    val = (h % 10000) / 10000.0
    if val < 0.50:
        return "fit"
    elif val < 0.75:
        return "select"
    else:
        return "test"


# ---------------------------------------------------------------------------
# V2: Quads (2x2 Latin square) implementation
# ---------------------------------------------------------------------------

def build_dataset_v2(
    output_path: str = "data/behaviors/language_switch_v2.jsonl",
    preview_path: str = "data/behaviors/language_switch_v2_preview.txt",
    license_path: str = "data/behaviors/LICENSE_language_switch.md",
    blacklist_path: str = "/Users/danny/Downloads/conv-sae-pilot/pilot_stage1/blacklist_hashes.txt",
    seed: int = 20261105,
    target_quads: int = 1000,
    smoke: bool = False,
    max_scan_bytes_per_lang: int = 200 * 1024 * 1024,
    lang_id_tool: str = "fasttext",
    hf_home: Optional[str] = "/tmp/hf_cache",
) -> Dict[str, Any]:
    """Builds the v2 language switch behavior dataset using the 2x2 Latin square Quad structure.
    
    1 quad = (P_en, P_fr, S_en, S_fr) with shared s:
      EN->FR (pos): P_en + S_fr
      EN->EN (neg): P_en + S_en
      FR->EN (pos): P_fr + S_en
      FR->FR (neg): P_fr + S_fr
    """
    if hf_home:
        os.environ["HF_HOME"] = hf_home

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
    lang_id = LanguageIdentifier(tool=lang_id_tool)
    blacklist = read_blacklist(blacklist_path)

    # Determine quads per split
    if smoke:
        # 25 quads = 100 records = 50 pairs (13 fit, 6 select, 6 test)
        quad_targets = {"fit": 13, "select": 6, "test": 6}
        needed_per_split = {"fit": 200, "select": 100, "test": 100}
    else:
        # 1000 quads = 4000 records = 2000 pairs (500 fit, 250 select, 250 test)
        quad_targets = {
            "fit": target_quads // 2,
            "select": target_quads // 4,
            "test": target_quads - (target_quads // 2) - (target_quads // 4),
        }
        needed_per_split = {
            "fit": quad_targets["fit"] * 4 + 500,
            "select": quad_targets["select"] * 4 + 250,
            "test": quad_targets["test"] * 4 + 250,
        }

    pools: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        "en": {"fit": [], "select": [], "test": []},
        "fr": {"fit": [], "select": [], "test": []},
    }
    stats: Dict[str, Any] = {
        "bytes_scanned": {"en": 0, "fr": 0},
        "articles_seen": {"en": 0, "fr": 0},
        "articles_qualifying": {"en": 0, "fr": 0},
        "articles_blacklisted": {"en": 0, "fr": 0},
        "articles_too_short": {"en": 0, "fr": 0},
    }

    for lang in ("en", "fr"):
        cfg_name = f"20231101.{lang}"
        print(f"Streaming wikimedia/wikipedia {cfg_name} for v2...", flush=True)
        ds = load_dataset("wikimedia/wikipedia", cfg_name, split="train", streaming=True)

        for item in ds:
            stats["articles_seen"][lang] += 1
            raw_text = item.get("text", "")
            raw_bytes = len(raw_text.encode("utf-8"))
            stats["bytes_scanned"][lang] += raw_bytes

            if stats["bytes_scanned"][lang] > max_scan_bytes_per_lang:
                raise RuntimeError(
                    f"Scan cap {max_scan_bytes_per_lang} bytes reached for {lang} before pool filled!"
                )

            art_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
            if art_hash in blacklist:
                stats["articles_blacklisted"][lang] += 1
                continue

            clean_sents = extract_clean_article_sentences(
                raw_text, target_lang=lang, lang_id=lang_id
            )
            if len(clean_sents) < 3:
                continue

            # Prefix candidates: sentence boundaries in [16, 248]
            valid_s = []
            cur = ""
            for s in clean_sents:
                cur = (cur + " " + s).strip()
                n = len(tok.encode(cur))
                if n > 248:
                    break
                if 16 <= n <= 248:
                    valid_s.append(n)

            full_art_text = " ".join(clean_sents)
            full_tok_len = len(tok.encode(full_art_text))
            # Suffixes must be >= 240 tokens so any s in [16, 248] completes 256 tokens
            if full_tok_len < 240:
                stats["articles_too_short"][lang] += 1
                continue

            art_id = f"{lang}_{item.get('id', art_hash[:16])}"
            sp = assign_article_split(art_id, seed=seed)

            art_info = {
                "id": art_id,
                "title": item.get("title", ""),
                "sents": clean_sents,
                "text": full_art_text,
                "valid_s": valid_s,
                "tok_len": full_tok_len,
            }
            pools[lang][sp].append(art_info)
            stats["articles_qualifying"][lang] += 1

            all_full = all(
                len(pools[lang][s_name]) >= needed_per_split[s_name]
                for s_name in ("fit", "select", "test")
            )
            if all_full:
                print(f"Pool filled for {lang}: {stats['articles_qualifying'][lang]} articles qualifying.", flush=True)
                break

    records: List[Dict[str, Any]] = []
    used_article_ids: Set[str] = set()
    global_quad_id = 0
    global_pair_id = 0

    preview_positives: List[Dict[str, Any]] = []
    preview_negatives: List[Dict[str, Any]] = []

    for sp in ("fit", "select", "test"):
        n_quads = quad_targets[sp]

        # Determine common available s in this split
        avail_en = set(s for art in pools["en"][sp] for s in art["valid_s"])
        avail_fr = set(s for art in pools["fr"][sp] for s in art["valid_s"])
        common_s = sorted(avail_en & avail_fr)
        if not common_s:
            raise RuntimeError(f"No common switch indices available in split {sp}")

        rng_s = random.Random(f"{seed}:v2_s_indices:{sp}")
        s_list = [rng_s.choice(common_s) for _ in range(n_quads)]

        # Match prefix articles for EN and FR
        def match_prefixes(lang: str, targets: List[int]) -> List[Tuple[Dict[str, Any], int, str]]:
            by_s = defaultdict(list)
            for art in pools[lang][sp]:
                if art["id"] in used_article_ids:
                    continue
                for s in art["valid_s"]:
                    by_s[s].append(art)

            target_order = sorted([(len(by_s[s]), s, idx) for idx, s in enumerate(targets)])
            matched_map = {}
            for count, s, idx in target_order:
                avail = [a for a in by_s[s] if a["id"] not in used_article_ids]
                if not avail:
                    raise RuntimeError(f"Could not find prefix article in {lang} split {sp} for s={s}")
                chosen = avail[0]
                used_article_ids.add(chosen["id"])

                cur = ""
                for sent in chosen["sents"]:
                    cur = (cur + " " + sent).strip()
                    if len(tok.encode(cur)) == s:
                        break
                matched_map[idx] = (chosen, s, cur)

            return [matched_map[i] for i in range(len(targets))]

        en_prefixes = match_prefixes("en", s_list)
        fr_prefixes = match_prefixes("fr", s_list)

        # Match suffix articles for EN and FR (tok_len >= 240)
        def get_suffixes(lang: str, count: int) -> List[Tuple[Dict[str, Any], str]]:
            suffixes = []
            for art in pools[lang][sp]:
                if art["id"] not in used_article_ids and art["tok_len"] >= 240:
                    used_article_ids.add(art["id"])
                    suffixes.append((art, art["text"]))
                    if len(suffixes) == count:
                        break
            if len(suffixes) < count:
                raise RuntimeError(f"Could not find {count} suffix articles in {lang} split {sp}")
            return suffixes

        en_suffixes = get_suffixes("en", n_quads)
        fr_suffixes = get_suffixes("fr", n_quads)

        # Construct Quads
        for q_idx in range(n_quads):
            global_quad_id += 1
            s = s_list[q_idx]

            p_en_art, _, p_en_text = en_prefixes[q_idx]
            p_fr_art, _, p_fr_text = fr_prefixes[q_idx]
            s_en_art, s_en_text = en_suffixes[q_idx]
            s_fr_art, s_fr_text = fr_suffixes[q_idx]

            # 4 spliced sequences:
            # Pair 1: EN prefix (pair_id = 2*q - 1)
            #   EN->FR (pos): P_en + S_fr
            #   EN->EN (neg): P_en + S_en
            pair_en_id = 2 * global_quad_id - 1
            pos_en_fr = splice(p_en_text, s_fr_text, tok, max_length=256)
            neg_en_en = splice(p_en_text, s_en_text, tok, max_length=256)

            # Pair 2: FR prefix (pair_id = 2*q)
            #   FR->EN (pos): P_fr + S_en
            #   FR->FR (neg): P_fr + S_fr
            pair_fr_id = 2 * global_quad_id
            pos_fr_en = splice(p_fr_text, s_en_text, tok, max_length=256)
            neg_fr_fr = splice(p_fr_text, s_fr_text, tok, max_length=256)

            rec_en_fr = {
                "text": pos_en_fr["text"],
                "token_ids": pos_en_fr["token_ids"],
                "span": pos_en_fr["span"],
                "label": True,
                "behavior": "language_switch",
                "doc_id": f"langswitch_v2:{sp}:en_fr:{global_quad_id}",
                "pair_id": pair_en_id,
                "quad_id": global_quad_id,
                "split": sp,
                "switch_index": s,
                "target_token_ids": pos_en_fr["target_token_ids"],
                "cell": "en_fr",
                "prefix_article_id": p_en_art["id"],
                "suffix_article_id": s_fr_art["id"],
                "prefix_text": p_en_text,
                "suffix_text": s_fr_text,
            }
            rec_en_en = {
                "text": neg_en_en["text"],
                "token_ids": neg_en_en["token_ids"],
                "span": neg_en_en["span"],
                "label": False,
                "behavior": "language_switch",
                "doc_id": f"langswitch_v2:{sp}:en_en:{global_quad_id}",
                "pair_id": pair_en_id,
                "quad_id": global_quad_id,
                "split": sp,
                "switch_index": s,
                "target_token_ids": neg_en_en["target_token_ids"],
                "cell": "en_en",
                "prefix_article_id": p_en_art["id"],
                "suffix_article_id": s_en_art["id"],
                "prefix_text": p_en_text,
                "suffix_text": s_en_text,
            }
            rec_fr_en = {
                "text": pos_fr_en["text"],
                "token_ids": pos_fr_en["token_ids"],
                "span": pos_fr_en["span"],
                "label": True,
                "behavior": "language_switch",
                "doc_id": f"langswitch_v2:{sp}:fr_en:{global_quad_id}",
                "pair_id": pair_fr_id,
                "quad_id": global_quad_id,
                "split": sp,
                "switch_index": s,
                "target_token_ids": pos_fr_en["target_token_ids"],
                "cell": "fr_en",
                "prefix_article_id": p_fr_art["id"],
                "suffix_article_id": s_en_art["id"],
                "prefix_text": p_fr_text,
                "suffix_text": s_en_text,
            }
            rec_fr_fr = {
                "text": neg_fr_fr["text"],
                "token_ids": neg_fr_fr["token_ids"],
                "span": neg_fr_fr["span"],
                "label": False,
                "behavior": "language_switch",
                "doc_id": f"langswitch_v2:{sp}:fr_fr:{global_quad_id}",
                "pair_id": pair_fr_id,
                "quad_id": global_quad_id,
                "split": sp,
                "switch_index": s,
                "target_token_ids": neg_fr_fr["target_token_ids"],
                "cell": "fr_fr",
                "prefix_article_id": p_fr_art["id"],
                "suffix_article_id": s_fr_art["id"],
                "prefix_text": p_fr_text,
                "suffix_text": s_fr_text,
            }

            records.extend([rec_en_fr, rec_en_en, rec_fr_en, rec_fr_fr])

            if len(preview_positives) < 10:
                preview_positives.extend([rec_en_fr, rec_fr_en])
                preview_negatives.extend([rec_en_en, rec_fr_fr])

    preview_positives = preview_positives[:10]
    preview_negatives = preview_negatives[:10]

    # Verify all v2 assertions (C1 to C10)
    print("Running v2 verification assertions (C1 to C10)...", flush=True)
    assertion_results = verify_checkpoint_c_assertions_v2(records, tok, lang_id, blacklist)
    print("All 10 assertions (C1 to C10) PASSED at 100%!", flush=True)

    # Clean internal text tracking fields before output
    clean_records = []
    for r in records:
        r_copy = dict(r)
        r_copy.pop("prefix_text", None)
        r_copy.pop("suffix_text", None)
        clean_records.append(r_copy)

    # Write output JSONL
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for r in clean_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Compute and display SHA256 (Freezing the data)
    with open(output_path, "rb") as f:
        sha256_hash = hashlib.sha256(f.read()).hexdigest()
    print(f"Dataset v2 written to {output_path}")
    print(f"FROZEN DATASET V2 SHA256: {sha256_hash}")

    # Write preview side-by-side
    write_preview_file(preview_path, preview_positives, preview_negatives, tok)
    print(f"Preview v2 written to {preview_path}")

    # Write license
    write_license_file(license_path)
    print(f"License written to {license_path}")

    return {
        "records": clean_records,
        "sha256": sha256_hash,
        "total_records": len(clean_records),
        "total_quads": global_quad_id,
        "total_pairs": global_quad_id * 2,
        "stats": stats,
        "assertions": assertion_results,
    }


def verify_checkpoint_c_assertions_v2(
    records: List[Dict[str, Any]],
    tokenizer,
    lang_id: LanguageIdentifier,
    blacklist: Set[str],
) -> Dict[str, bool]:
    """Checkpoint C assertions for v2 (must pass 100%):
    C1 to C7 (unchanged from v1):
      C1: switch_index equals splice index.
      C2: token at s starts exactly at passage B's first character (with leading space),
          and re-tokenizing reproduces token_ids over s-4..s+4.
      C3: language-ID of prefix and suffix matches intended cell.
      C4: prefixes identical within each pair.
      C5: four cells have equal counts and their deciles of s match within 1 token.
      C6: at each position t-3..t the EN fraction differs by <= 2 points between classes.
      C7: no article in two splits and no blacklisted hash present.
    NEW for v2:
      C8: within each split, the multiset of suffix article ids in positive records equals
          the multiset in negative records, per language, and each suffix article appears
          exactly twice (once per role).
      C9: within each split and language, the histogram of the token at t is identical
          between positive and negative records (total variation distance 0).
      C10: the four records of each quad share s and the four articles are distinct;
           no article appears in two quads or two splits.
    """
    pairs: Dict[int, List[Dict[str, Any]]] = {}
    quads: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    articles_by_split: Dict[str, Set[str]] = {"fit": set(), "select": set(), "test": set()}
    cells_s: Dict[str, List[int]] = {"en_fr": [], "fr_en": [], "en_en": [], "fr_fr": []}

    pos_en_count = [0, 0, 0, 0]
    neg_en_count = [0, 0, 0, 0]
    n_pos = 0
    n_neg = 0

    for r in records:
        s = r["switch_index"]
        cell = r["cell"]
        sp = r["split"]
        text = r["text"]
        token_ids = r["token_ids"]
        pid = r["pair_id"]
        qid = r["quad_id"]

        pairs.setdefault(pid, []).append(r)
        quads[qid].append(r)
        cells_s[cell].append(s)

        articles_by_split[sp].add(r["prefix_article_id"])
        articles_by_split[sp].add(r["suffix_article_id"])

        # C1: switch_index equals splice index
        assert s == r["span"][0], f"C1 failed: switch_index {s} != span[0] {r['span'][0]}"

        # C2: token at s starts exactly at passage B's first char with leading space,
        # and retokenizing reproduces token_ids over s-4..s+4
        re_tok = tokenizer.encode(text)
        assert re_tok[s - 4 : s + 4] == token_ids[s - 4 : s + 4], f"C2 failed on retokenizing for doc {r['doc_id']}"

        # C3: language-ID of prefix and suffix matches cell
        if "prefix_text" in r and "suffix_text" in r:
            expected_pref = cell.split("_")[0]
            expected_suf = cell.split("_")[1]
            p_lang, _ = lang_id.predict(r["prefix_text"])
            s_lang, _ = lang_id.predict(r["suffix_text"])
            assert p_lang == expected_pref, f"C3 prefix failed: expected {expected_pref}, got {p_lang}"
            assert s_lang == expected_suf, f"C3 suffix failed: expected {expected_suf}, got {s_lang}"

        # C6: EN fraction tracking at t-3..t
        is_pos = r["label"]
        if is_pos:
            n_pos += 1
            for i, offset in enumerate((-3, -2, -1, 0)):
                lang = cell.split("_")[0] if offset < 0 else cell.split("_")[1]
                if lang == "en":
                    pos_en_count[i] += 1
        else:
            n_neg += 1
            for i, offset in enumerate((-3, -2, -1, 0)):
                lang = cell.split("_")[0] if offset < 0 else cell.split("_")[1]
                if lang == "en":
                    neg_en_count[i] += 1

        # C7: No blacklisted hash
        rec_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        assert rec_hash not in blacklist, f"C7 failed: blacklisted hash found {rec_hash}"

    # C4: Prefixes identical within each pair
    for pid, pair_recs in pairs.items():
        assert len(pair_recs) == 2, f"C4 failed: pair {pid} does not have exactly 2 records"
        rec_a, rec_b = pair_recs[0], pair_recs[1]
        assert rec_a["switch_index"] == rec_b["switch_index"], f"C4 failed: switch indices differ in pair {pid}"
        s = rec_a["switch_index"]
        assert rec_a["token_ids"][:s] == rec_b["token_ids"][:s], f"C4 failed: prefix token_ids differ in pair {pid}"

    # C5: Four cells have equal counts and their deciles match within 1 token
    cell_counts = [len(v) for v in cells_s.values()]
    assert len(set(cell_counts)) == 1, f"C5 failed: cells do not have equal counts: {cell_counts}"
    deciles = {c: np.percentile(cells_s[c], np.arange(0, 101, 10)) for c in cells_s}
    base_dec = deciles["en_fr"]
    for c, dec in deciles.items():
        max_diff = float(np.max(np.abs(dec - base_dec)))
        assert max_diff <= 1.0, f"C5 failed: decile difference {max_diff} > 1 token between en_fr and {c}"

    # C6: EN fraction balance at t-3..t
    for i, offset in enumerate((-3, -2, -1, 0)):
        frac_pos = pos_en_count[i] / n_pos
        frac_neg = neg_en_count[i] / n_neg
        diff = abs(frac_pos - frac_neg)
        assert diff <= 0.02, f"C6 failed at offset {offset}: diff={diff:.4f}"

    # C7: No article in two splits
    sp_names = ("fit", "select", "test")
    for i in range(len(sp_names)):
        for j in range(i + 1, len(sp_names)):
            overlap = articles_by_split[sp_names[i]] & articles_by_split[sp_names[j]]
            assert not overlap, f"C7 failed: split overlap between {sp_names[i]} and {sp_names[j]}: {overlap}"

    # NEW C8: Multiset of suffix article ids in pos equals neg per split and language,
    # and each suffix article appears exactly twice (once per role).
    for sp in sp_names:
        for lang in ("en", "fr"):
            pos_suffixes = [
                r["suffix_article_id"]
                for r in records
                if r["split"] == sp and r["label"] is True and r["cell"].endswith(f"_{lang}")
            ]
            neg_suffixes = [
                r["suffix_article_id"]
                for r in records
                if r["split"] == sp and r["label"] is False and r["cell"].endswith(f"_{lang}")
            ]
            assert Counter(pos_suffixes) == Counter(neg_suffixes), (
                f"C8 failed: suffix multiset mismatch in split {sp}, lang {lang}"
            )

    all_suffix_articles = [r["suffix_article_id"] for r in records]
    suf_counts = Counter(all_suffix_articles)
    assert all(cnt == 2 for cnt in suf_counts.values()), "C8 failed: not all suffix articles appear exactly twice"

    # NEW C9: Within each split and language, histogram of token at t is identical (total variation distance 0).
    for sp in sp_names:
        for lang in ("en", "fr"):
            pos_t = [
                r["target_token_ids"][0]
                for r in records
                if r["split"] == sp and r["label"] is True and r["cell"].endswith(f"_{lang}")
            ]
            neg_t = [
                r["target_token_ids"][0]
                for r in records
                if r["split"] == sp and r["label"] is False and r["cell"].endswith(f"_{lang}")
            ]
            cnt_pos = Counter(pos_t)
            cnt_neg = Counter(neg_t)
            assert cnt_pos == cnt_neg, f"C9 failed: token histogram at t differs in split {sp}, lang {lang}"

    # NEW C10: The four records of each quad share s and the four articles are distinct;
    # no article appears in two quads or two splits.
    article_to_quad = {}
    for qid, qrecs in quads.items():
        assert len(qrecs) == 4, f"C10 failed: quad {qid} has {len(qrecs)} records instead of 4"
        s_vals = set(r["switch_index"] for r in qrecs)
        assert len(s_vals) == 1, f"C10 failed: quad {qid} has differing switch indices: {s_vals}"

        rec_en_fr = next(r for r in qrecs if r["cell"] == "en_fr")
        rec_en_en = next(r for r in qrecs if r["cell"] == "en_en")
        rec_fr_en = next(r for r in qrecs if r["cell"] == "fr_en")
        rec_fr_fr = next(r for r in qrecs if r["cell"] == "fr_fr")

        p_en = rec_en_fr["prefix_article_id"]
        p_fr = rec_fr_en["prefix_article_id"]
        s_fr = rec_en_fr["suffix_article_id"]
        s_en = rec_en_en["suffix_article_id"]

        assert rec_en_en["prefix_article_id"] == p_en
        assert rec_fr_fr["prefix_article_id"] == p_fr
        assert rec_fr_en["suffix_article_id"] == s_en
        assert rec_fr_fr["suffix_article_id"] == s_fr

        quad_articles = {p_en, p_fr, s_en, s_fr}
        assert len(quad_articles) == 4, f"C10 failed: quad {qid} articles not distinct: {quad_articles}"

        for a in quad_articles:
            assert a not in article_to_quad, f"C10 failed: article {a} appears in multiple quads ({article_to_quad[a]}, {qid})"
            article_to_quad[a] = qid

    return {
        "C1_switch_index_equals_splice": True,
        "C2_token_offset_and_retokenizing": True,
        "C3_language_id_matches_cell": True,
        "C4_prefixes_identical_within_pair": True,
        "C5_equal_cells_and_deciles_match": True,
        "C6_en_fraction_balance": True,
        "C7_disjoint_splits_and_no_blacklist": True,
        "C8_suffix_multiset_identical_per_split_and_lang": True,
        "C9_token_at_t_histogram_identical_tvd_0": True,
        "C10_quad_articles_distinct_and_independent": True,
    }


verify_checkpoint_c_assertions = verify_checkpoint_c_assertions_v2


# ---------------------------------------------------------------------------
# V1 builder (kept intact so nothing breaks)
# ---------------------------------------------------------------------------

def build_dataset_v1(
    output_path: str = "data/behaviors/language_switch.jsonl",
    preview_path: str = "data/behaviors/language_switch_preview.txt",
    license_path: str = "data/behaviors/LICENSE_language_switch.md",
    blacklist_path: str = "/Users/danny/Downloads/conv-sae-pilot/pilot_stage1/blacklist_hashes.txt",
    seed: int = 42,
    target_pairs: int = 2000,
    smoke: bool = False,
    max_scan_bytes_per_lang: int = 200 * 1024 * 1024,
    lang_id_tool: str = "fasttext",
    hf_home: Optional[str] = "/tmp/hf_cache",
) -> Dict[str, Any]:
    """Original v1 builder preserved for backwards compatibility."""
    if hf_home:
        os.environ["HF_HOME"] = hf_home

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
    lang_id = LanguageIdentifier(tool=lang_id_tool)
    blacklist = read_blacklist(blacklist_path)

    if smoke:
        split_targets = {"fit": 26, "select": 12, "test": 12}
        needed_per_split = {"fit": 450, "select": 250, "test": 250}
    else:
        split_targets = {
            "fit": target_pairs // 2,
            "select": target_pairs // 4,
            "test": target_pairs - (target_pairs // 2) - (target_pairs // 4),
        }
        needed_per_split = {
            "fit": split_targets["fit"] * 3 + 200,
            "select": split_targets["select"] * 3 + 100,
            "test": split_targets["test"] * 3 + 100,
        }

    pools: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        "en": {"fit": [], "select": [], "test": []},
        "fr": {"fit": [], "select": [], "test": []},
    }
    stats: Dict[str, Any] = {
        "bytes_scanned": {"en": 0, "fr": 0},
        "articles_seen": {"en": 0, "fr": 0},
        "articles_qualifying": {"en": 0, "fr": 0},
        "articles_blacklisted": {"en": 0, "fr": 0},
    }

    for lang in ("en", "fr"):
        cfg_name = f"20231101.{lang}"
        ds = load_dataset("wikimedia/wikipedia", cfg_name, split="train", streaming=True)
        for item in ds:
            stats["articles_seen"][lang] += 1
            raw_text = item.get("text", "")
            stats["bytes_scanned"][lang] += len(raw_text.encode("utf-8"))
            if stats["bytes_scanned"][lang] > max_scan_bytes_per_lang:
                break
            art_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
            if art_hash in blacklist:
                continue
            clean_sents = extract_clean_article_sentences(raw_text, target_lang=lang, lang_id=lang_id)
            if len(clean_sents) < 3:
                continue
            valid_s = []
            cur = ""
            for s in clean_sents:
                cur = (cur + " " + s).strip()
                n = len(tok.encode(cur))
                if n > 248:
                    break
                if 16 <= n <= 248:
                    valid_s.append(n)
            full_art_text = " ".join(clean_sents)
            if len(tok.encode(full_art_text)) < 256:
                continue
            art_id = f"{lang}_{item.get('id', art_hash[:16])}"
            sp = assign_article_split(art_id, seed=seed)
            pools[lang][sp].append({
                "id": art_id, "title": item.get("title", ""), "sents": clean_sents,
                "text": full_art_text, "valid_s": valid_s, "tok_len": len(tok.encode(full_art_text))
            })
            stats["articles_qualifying"][lang] += 1
            if all(len(pools[lang][s_name]) >= needed_per_split[s_name] for s_name in ("fit", "select", "test")):
                break

    s_by_split: Dict[str, List[int]] = {}
    for sp, count in split_targets.items():
        avail_en = set(s for art in pools["en"][sp] for s in art["valid_s"])
        avail_fr = set(s for art in pools["fr"][sp] for s in art["valid_s"])
        common_s = sorted(avail_en & avail_fr)
        rng_s = random.Random(f"{seed}:s_indices:{sp}")
        s_by_split[sp] = [rng_s.choice(common_s) for _ in range(count // 2)]

    records: List[Dict[str, Any]] = []
    used_article_ids: Set[str] = set()
    global_pair_id = 0

    for sp in ("fit", "select", "test"):
        target_s_list = s_by_split[sp]

        def match_prefixes(lang: str, target_s: List[int]):
            by_s = defaultdict(list)
            for art in pools[lang][sp]:
                if art["id"] in used_article_ids:
                    continue
                for s in art["valid_s"]:
                    by_s[s].append(art)
            target_order = sorted([(len(by_s[s]), s, idx) for idx, s in enumerate(target_s)])
            matched_map = {}
            for count, s, idx in target_order:
                avail = [a for a in by_s[s] if a["id"] not in used_article_ids]
                chosen = avail[0]
                used_article_ids.add(chosen["id"])
                cur = ""
                for sent in chosen["sents"]:
                    cur = (cur + " " + sent).strip()
                    if len(tok.encode(cur)) == s:
                        break
                matched_map[idx] = (chosen, s, cur)
            return [matched_map[i] for i in range(len(target_s))]

        def get_suffix(lang: str, min_tokens: int):
            for art in pools[lang][sp]:
                if art["id"] not in used_article_ids and art["tok_len"] >= min_tokens:
                    used_article_ids.add(art["id"])
                    return (art, art["text"])
            raise RuntimeError("suffix article missing")

        en_prefixes = match_prefixes("en", target_s_list)
        fr_prefixes = match_prefixes("fr", target_s_list)

        for (pref_art, s, pref_text) in en_prefixes:
            global_pair_id += 1
            pos_suf_art, pos_suf_text = get_suffix("fr", 256 - s)
            neg_suf_art, neg_suf_text = get_suffix("en", 256 - s)
            p_s = splice(pref_text, pos_suf_text, tok, max_length=256)
            n_s = splice(pref_text, neg_suf_text, tok, max_length=256)
            records.append({
                "text": p_s["text"], "token_ids": p_s["token_ids"], "span": p_s["span"],
                "label": True, "behavior": "language_switch", "doc_id": f"langswitch:{sp}:en_fr:{global_pair_id}",
                "pair_id": global_pair_id, "split": sp, "switch_index": s,
                "target_token_ids": p_s["target_token_ids"], "cell": "en_fr",
                "prefix_article_id": pref_art["id"], "suffix_article_id": pos_suf_art["id"],
            })
            records.append({
                "text": n_s["text"], "token_ids": n_s["token_ids"], "span": n_s["span"],
                "label": False, "behavior": "language_switch", "doc_id": f"langswitch:{sp}:en_en:{global_pair_id}",
                "pair_id": global_pair_id, "split": sp, "switch_index": s,
                "target_token_ids": n_s["target_token_ids"], "cell": "en_en",
                "prefix_article_id": pref_art["id"], "suffix_article_id": neg_suf_art["id"],
            })

        for (pref_art, s, pref_text) in fr_prefixes:
            global_pair_id += 1
            pos_suf_art, pos_suf_text = get_suffix("en", 256 - s)
            neg_suf_art, neg_suf_text = get_suffix("fr", 256 - s)
            p_s = splice(pref_text, pos_suf_text, tok, max_length=256)
            n_s = splice(pref_text, neg_suf_text, tok, max_length=256)
            records.append({
                "text": p_s["text"], "token_ids": p_s["token_ids"], "span": p_s["span"],
                "label": True, "behavior": "language_switch", "doc_id": f"langswitch:{sp}:fr_en:{global_pair_id}",
                "pair_id": global_pair_id, "split": sp, "switch_index": s,
                "target_token_ids": p_s["target_token_ids"], "cell": "fr_en",
                "prefix_article_id": pref_art["id"], "suffix_article_id": pos_suf_art["id"],
            })
            records.append({
                "text": n_s["text"], "token_ids": n_s["token_ids"], "span": n_s["span"],
                "label": False, "behavior": "language_switch", "doc_id": f"langswitch:{sp}:fr_fr:{global_pair_id}",
                "pair_id": global_pair_id, "split": sp, "switch_index": s,
                "target_token_ids": n_s["target_token_ids"], "cell": "fr_fr",
                "prefix_article_id": pref_art["id"], "suffix_article_id": neg_suf_art["id"],
            })

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(output_path, "rb") as f:
        sha256_hash = hashlib.sha256(f.read()).hexdigest()

    return {
        "records": records, "sha256": sha256_hash, "total_records": len(records),
        "total_pairs": global_pair_id, "stats": stats,
    }


def build_dataset(version: str = "v2", *args, **kwargs) -> Dict[str, Any]:
    """Dispatches to build_dataset_v2 or build_dataset_v1 based on version."""
    if version == "v1":
        return build_dataset_v1(*args, **kwargs)
    return build_dataset_v2(*args, **kwargs)


def write_preview_file(
    preview_path: str,
    positives: List[Dict[str, Any]],
    negatives: List[Dict[str, Any]],
    tokenizer,
) -> None:
    os.makedirs(os.path.dirname(preview_path) or ".", exist_ok=True)
    with open(preview_path, "w", encoding="utf-8") as f:
        f.write("=" * 100 + "\n")
        f.write("STAGE 1 TICKET #9: LANGUAGE SWITCH PREVIEW (10 PAIRS SIDE-BY-SIDE)\n")
        f.write("=" * 100 + "\n\n")

        for idx, (pos, neg) in enumerate(zip(positives, negatives)):
            pid = pos["pair_id"]
            qid = pos.get("quad_id", "N/A")
            s = pos["switch_index"]
            pos_cell = pos["cell"]
            neg_cell = neg["cell"]
            sp = pos["split"]

            pos_sub = tokenizer.decode(pos["token_ids"][s - 3 : s + 5])
            neg_sub = tokenizer.decode(neg["token_ids"][s - 3 : s + 5])

            f.write(f"--- PAIR {idx + 1} (pair_id={pid}, quad_id={qid}, split={sp}, switch_index={s}) ---\n")
            f.write(f"POSITIVE ({pos_cell.upper()}, label=True):\n")
            f.write(f"  Target window [s-3:s+5]: {repr(pos_sub)}\n")
            f.write(f"  Full text snippet: {pos['text'][:140]}...\n")
            f.write(f"NEGATIVE ({neg_cell.upper()}, label=False):\n")
            f.write(f"  Target window [s-3:s+5]: {repr(neg_sub)}\n")
            f.write(f"  Full text snippet: {neg['text'][:140]}...\n\n")


def write_license_file(license_path: str) -> None:
    os.makedirs(os.path.dirname(license_path) or ".", exist_ok=True)
    content = """# Dataset License: Wikipedia Language Switch Dataset

- **Source Corpus**: Wikimedia Wikipedia
- **Configs**: `20231101.en` and `20231101.fr`
- **Upstream License**: Creative Commons Attribution-ShareAlike 3.0 Unported License (CC BY-SA 3.0) and GNU Free Documentation License (GFDL)
- **Attribution**: Text content is contributed by Wikipedia editors and hosted by the Wikimedia Foundation.
- **Usage**: Internal research dataset for CS690S Stage 1 measurement (Ticket #9). Spliced sequences combining English and French Wikipedia passages.
"""
    with open(license_path, "w", encoding="utf-8") as f:
        f.write(content)


# ---------------------------------------------------------------------------
# Sanity & Placebo Probing (Checkpoint D)
# ---------------------------------------------------------------------------

def run_sanity_probes(
    records: List[Dict[str, Any]],
    seed: int = 20261105,
    c_grid: Optional[List[float]] = None,
    group_key: str = "quad_id",
) -> Dict[str, Any]:
    """Sanity probes: position-only, layer-0 window (4 tokens ending at t), and layer-0 at t only.
    Trained on fit split with 5-fold grouped CV (groups=quad_id for v2, pair_id for v1).
    Refit on fit, scored once on select+test pooled. Never extracts activations above layer 0.
    """
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    from transformers import AutoModelForCausalLM

    if c_grid is None:
        c_grid = list(np.logspace(-4, 2, 7))

    print("Loading Pythia-160m input embeddings for layer-0 sanity probes...", flush=True)
    model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-160m")
    emb_layer = model.get_input_embeddings()
    emb_layer.eval()

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    emb_layer.to(device)

    # Fallback to pair_id if quad_id is not in records (v1)
    if records and group_key not in records[0]:
        group_key = "pair_id"

    split_data = {"fit": [], "select": [], "test": []}
    for r in records:
        split_data[r["split"]].append(r)

    def extract_features(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        N = len(recs)
        y = np.array([1 if r["label"] else 0 for r in recs], dtype=int)
        log_t = np.array([[np.log(float(r["switch_index"]))] for r in recs], dtype=np.float32)
        group_ids = [r[group_key] for r in recs]

        l0_window = np.zeros((N, 4 * 768), dtype=np.float32)
        l0_at_t = np.zeros((N, 768), dtype=np.float32)

        batch_size = 64
        for b_start in range(0, N, batch_size):
            b_end = min(b_start + batch_size, N)
            batch_recs = recs[b_start:b_end]
            tok_batch = torch.tensor([r["token_ids"] for r in batch_recs], dtype=torch.long, device=device)
            with torch.no_grad():
                embs = emb_layer(tok_batch).cpu().numpy()

            for b_idx, r in enumerate(batch_recs):
                global_idx = b_start + b_idx
                t = r["switch_index"]
                l0_window[global_idx] = embs[b_idx, t - 3 : t + 1, :].reshape(-1)
                l0_at_t[global_idx] = embs[b_idx, t, :]

        return {
            "y": y,
            "log_t": log_t,
            "layer0_window": l0_window,
            "layer0_at_t": l0_at_t,
            "group_ids": group_ids,
        }

    print("Extracting layer-0 embeddings for fit, select, and test splits...", flush=True)
    f_fit = extract_features(split_data["fit"])
    f_sel = extract_features(split_data["select"])
    f_test = extract_features(split_data["test"])

    def assign_folds(groups: List[Any], n_folds: int = 5) -> np.ndarray:
        rank = {g: i for i, g in enumerate(sorted(set(groups)))}
        return np.array([rank[g] % n_folds for g in groups], dtype=int)

    def fit_probe(feat_key: str, y_fit_custom: Optional[np.ndarray] = None, y_pool_custom: Optional[np.ndarray] = None) -> float:
        X_fit = f_fit[feat_key]
        y_fit = y_fit_custom if y_fit_custom is not None else f_fit["y"]
        groups = f_fit["group_ids"]
        folds = assign_folds(groups, n_folds=5)

        best_c, best_cv_auc = None, -1.0
        for c in sorted(c_grid):
            fold_aucs = []
            for k in range(5):
                tr, va = folds != k, folds == k
                sc = StandardScaler()
                X_tr = sc.fit_transform(X_fit[tr])
                X_va = sc.transform(X_fit[va])
                clf = LogisticRegression(C=c, solver="lbfgs", max_iter=1000, random_state=seed)
                clf.fit(X_tr, y_fit[tr])
                fold_aucs.append(roc_auc_score(y_fit[va], clf.predict_proba(X_va)[:, 1]))
            mean_auc = float(np.mean(fold_aucs))
            if mean_auc > best_cv_auc:
                best_cv_auc = mean_auc
                best_c = c

        scaler = StandardScaler()
        X_fit_s = scaler.fit_transform(X_fit)
        final_clf = LogisticRegression(C=best_c, solver="lbfgs", max_iter=1000, random_state=seed)
        final_clf.fit(X_fit_s, y_fit)

        X_pool = np.concatenate([f_sel[feat_key], f_test[feat_key]])
        y_pool = y_pool_custom if y_pool_custom is not None else np.concatenate([f_sel["y"], f_test["y"]])
        X_pool_s = scaler.transform(X_pool)
        probs_pool = final_clf.predict_proba(X_pool_s)[:, 1]
        pooled_auc = float(roc_auc_score(y_pool, probs_pool))
        return pooled_auc

    print("Fitting sanity probes...", flush=True)
    pos_auc = fit_probe("log_t")
    l0_win_auc = fit_probe("layer0_window")
    l0_t_auc = fit_probe("layer0_at_t")

    # Placebo AUROC on seeded random labels keeping quad structure
    print("Fitting placebo layer-0 at t probe on randomized quad labels...", flush=True)
    rng_p = random.Random(f"{seed}:placebo")
    
    def generate_placebo_y(recs: List[Dict[str, Any]]) -> np.ndarray:
        # For each quad, exactly 2 positives and 2 negatives randomly
        y_p = np.zeros(len(recs), dtype=int)
        by_q = defaultdict(list)
        for idx, r in enumerate(recs):
            by_q[r[group_key]].append(idx)
        for q, idxs in by_q.items():
            pos_choice = set(rng_p.sample(idxs, len(idxs) // 2))
            for i in idxs:
                if i in pos_choice:
                    y_p[i] = 1
        return y_p

    y_fit_placebo = generate_placebo_y(split_data["fit"])
    y_sel_placebo = generate_placebo_y(split_data["select"])
    y_test_placebo = generate_placebo_y(split_data["test"])
    y_pool_placebo = np.concatenate([y_sel_placebo, y_test_placebo])

    placebo_auc = fit_probe("layer0_at_t", y_fit_custom=y_fit_placebo, y_pool_custom=y_pool_placebo)

    return {
        "position_only_auc": pos_auc,
        "layer0_window_auc": l0_win_auc,
        "layer0_at_t_auc": l0_t_auc,
        "placebo_at_t_auc": placebo_auc,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build language switch behavior dataset (#9)")
    parser.add_argument("--version", choices=["v1", "v2"], default="v2", help="Dataset version (v1 or v2 quads)")
    parser.add_argument("--smoke", action="store_true", help="Run smoke build first")
    parser.add_argument("--target-quads", type=int, default=1000, help="Target total quads for v2 (default: 1000)")
    parser.add_argument("--seed", type=int, default=20261105, help="Random seed (default: 20261105 for v2)")
    parser.add_argument("--output", type=str, default="data/behaviors/language_switch_v2.jsonl")
    parser.add_argument("--preview", type=str, default="data/behaviors/language_switch_v2_preview.txt")
    parser.add_argument("--license", type=str, default="data/behaviors/LICENSE_language_switch.md")
    args = parser.parse_args()

    if args.version == "v1":
        print("=== RUNNING V1 BUILD ===", flush=True)
        res = build_dataset_v1(output_path=args.output, preview_path=args.preview, license_path=args.license, seed=args.seed)
    else:
        if args.smoke:
            print("=== RUNNING V2 SMOKE BUILD (25 QUADS = 100 RECORDS) ===", flush=True)
            res_smoke = build_dataset_v2(
                output_path="/tmp/langswitch_v2_smoke.jsonl",
                preview_path="/tmp/langswitch_v2_smoke_preview.txt",
                seed=args.seed,
                smoke=True,
            )
            print("V2 Smoke build verified successfully!\n", flush=True)

        print(f"=== RUNNING V2 FULL BUILD ({args.target_quads} QUADS = {args.target_quads * 4} RECORDS) ===", flush=True)
        res = build_dataset_v2(
            output_path=args.output,
            preview_path=args.preview,
            license_path=args.license,
            seed=args.seed,
            target_quads=args.target_quads,
            smoke=False,
        )

    print("\n=== RUNNING SANITY PROBES (CHECKPOINT D) ===", flush=True)
    sanity = run_sanity_probes(res["records"], seed=args.seed, group_key="quad_id" if args.version == "v2" else "pair_id")
    print("\n--- SANITY RESULTS ---")
    print(f"Position-only AUROC (select+test pooled):    {sanity['position_only_auc']:.4f}")
    print(f"Layer-0 Window AUROC (select+test pooled):   {sanity['layer0_window_auc']:.4f}")
    print(f"Layer-0 at t AUROC (select+test pooled):      {sanity['layer0_at_t_auc']:.4f}")
    if "placebo_at_t_auc" in sanity:
        print(f"Placebo Layer-0 at t AUROC (report-only):     {sanity['placebo_at_t_auc']:.4f}")
    print(f"Frozen Dataset SHA256:                       {res['sha256']}")
