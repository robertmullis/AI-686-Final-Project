import gzip
import itertools
import json
import multiprocessing
import os
import sys
import time
import urllib.request

import jiwer
import numpy as np
import pandas as pd
from pygtrie import CharTrie
from pyctcdecode.alphabet import Alphabet
from pyctcdecode.constants import AVG_TOKEN_LEN, DEFAULT_UNK_LOGP_OFFSET, LOG_BASE_CHANGE_FACTOR
from pyctcdecode.decoder import BeamSearchDecoderCTC
from pyctcdecode.language_model import AbstractLanguageModel

LM_DIR = "lm"
LM_URL = "https://www.openslr.org/resources/11/3-gram.pruned.1e-7.arpa.gz"   # LibriSpeech 3-gram (34 MB)
LM_PATH = f"{LM_DIR}/librispeech_3gram_pruned_1e-7_lower.arpa"
LABELS = [""] + list(" 'abcdefghijklmnopqrstuvwxyz")   # index 0 = CTC blank, same order as training.py

TUNE_CLIPS = 1500          # valid clips used for tuning (all of valid is slower)
TUNE_BEAM = 32
ALPHAS = [0.3, 0.5, 0.7, 1.0]   # language model weight
BETAS = [0.0, 1.0, 2.0]         # word insertion bonus
TEST_BEAM = 100


def prepare_lm():
    """Download the LibriSpeech 3-gram once and write a lowercase copy (the original is uppercase)."""
    if os.path.exists(LM_PATH):
        return
    gz_path = f"{LM_DIR}/3-gram.pruned.1e-7.arpa.gz"
    if not os.path.exists(gz_path):
        print("downloading", LM_URL)
        urllib.request.urlretrieve(LM_URL, gz_path)
    with gzip.open(gz_path, "rt", encoding="utf-8") as src, open(LM_PATH, "w", encoding="utf-8") as dst:
        for line in src:
            dst.write(line.lower())
    print("wrote", LM_PATH)


class ArpaLM(AbstractLanguageModel):
    """Pure-Python ARPA n-gram language model for pyctcdecode (replaces kenlm, which needs a C++ compiler).

    Scores words like kenlm: log10 probabilities with standard ARPA back-off, sentence start/end markers,
    and pyctcdecode's penalty for words not in the vocabulary.
    """

    def __init__(self, arpa_path, alpha=0.5, beta=1.0, unk_score_offset=DEFAULT_UNK_LOGP_OFFSET):
        self.ngrams = {}            # tuple of words -> (log10 prob, log10 backoff)
        self._order = 0
        n = 0
        with open(arpa_path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if line.startswith("\\") and line.endswith("-grams:"):
                    n = int(line[1:line.index("-")])
                    self._order = max(self._order, n)
                elif n and line and not line.startswith("\\"):
                    parts = line.split("\t")
                    words = tuple(parts[1].split(" "))
                    backoff = float(parts[2]) if len(parts) > 2 else 0.0
                    self.ngrams[words] = (float(parts[0]), backoff)
                elif line.startswith("\\end"):
                    break
        self.unk_logp = self.ngrams.get(("<unk>",), (-100.0, 0.0))[0]
        self.vocab = {w[0] for w in self.ngrams if len(w) == 1} - {"<s>", "</s>", "<unk>"}
        self._char_trie = CharTrie.fromkeys(self.vocab)
        self.alpha, self.beta, self.unk_score_offset = alpha, beta, unk_score_offset
        print(f"loaded {len(self.ngrams):,} n-grams (order {self._order}, vocabulary {len(self.vocab):,})")

    @property
    def order(self):
        return self._order

    def reset_params(self, **params):
        for key in ("alpha", "beta", "unk_score_offset"):
            if params.get(key) is not None:
                setattr(self, key, float(params[key]))

    def _logp(self, context, word):
        """log10 P(word | context) with ARPA back-off."""
        backoff = 0.0
        for start in range(len(context) + 1):
            ctx = context[start:]
            entry = self.ngrams.get(ctx + (word,))
            if entry is not None:
                return backoff + entry[0]
            ctx_entry = self.ngrams.get(ctx) if ctx else None
            if ctx_entry is not None:
                backoff += ctx_entry[1]
        return backoff + self.unk_logp

    def get_start_state(self):
        return ("<s>",)

    def score_partial_token(self, partial_token):
        is_oov = int(self._char_trie.has_node(partial_token) == 0)
        unk_score = self.unk_score_offset * is_oov
        if len(partial_token) > AVG_TOKEN_LEN:
            unk_score = unk_score * len(partial_token) / AVG_TOKEN_LEN
        return unk_score

    def score(self, prev_state, word, is_last_word=False):
        lm_score = self._logp(prev_state, word)
        if word not in self.vocab:
            lm_score += self.unk_score_offset
        end_state = (prev_state + (word,))[-(self._order - 1):]
        if is_last_word:
            lm_score += self._logp(end_state, "</s>")
        return self.alpha * lm_score * LOG_BASE_CHANGE_FACTOR + self.beta, end_state

    def save_to_dir(self, filepath):
        raise NotImplementedError

    @classmethod
    def load_from_dir(cls, filepath, unigram_encoding=None):
        raise NotImplementedError


def build_decoder(use_lm=True, alpha=0.5, beta=1.0):
    alphabet = Alphabet.build_alphabet(LABELS)
    if not use_lm:
        return BeamSearchDecoderCTC(alphabet, None)
    prepare_lm()
    return BeamSearchDecoderCTC(alphabet, ArpaLM(LM_PATH, alpha=alpha, beta=beta))


def load_split(split):
    data = np.load(f"{LM_DIR}/{split}_logprobs.npz")
    lp, off = data["log_probs"], data["offsets"]
    clips = [lp[off[i]:off[i + 1]].astype(np.float32) for i in range(len(off) - 1)]
    meta = pd.read_csv(f"{LM_DIR}/{split}_meta.csv", keep_default_na=False)
    return clips, meta


def greedy(clip):
    best = clip.argmax(-1)
    chars = [LABELS[k] for j, k in enumerate(best) if k != 0 and (j == 0 or k != best[j - 1])]
    return " ".join("".join(chars).split())


def beam_decode(decoder, clips, beam, pool):
    if pool is not None:
        return decoder.decode_batch(pool, clips, beam_width=beam)
    return [decoder.decode(c, beam_width=beam) for c in clips]


def scores(refs, hyps):
    w = jiwer.process_words(refs, hyps)
    n = w.hits + w.substitutions + w.deletions
    return {"clips": len(refs), "words": n, "WER_%": round(100 * w.wer, 2),
            "CER_%": round(100 * jiwer.cer(refs, hyps), 2),
            "sub_%": round(100 * w.substitutions / n, 2), "del_%": round(100 * w.deletions / n, 2),
            "ins_%": round(100 * w.insertions / n, 2)}


def main():
    os.makedirs(LM_DIR, exist_ok=True)
    use_lm = "--no-lm" not in sys.argv          # --no-lm: beam search without a language model (for checks)
    decoder = build_decoder(use_lm)

    # Windows starts worker processes with "spawn", which pyctcdecode does not support: decode in one process.
    pool = None if os.name == "nt" else multiprocessing.get_context("fork").Pool()

    # ---- tune the two weights on valid only ----
    valid_clips, valid_meta = load_split("valid")
    rng = np.random.default_rng(0)
    sub = np.sort(rng.choice(len(valid_clips), size=min(TUNE_CLIPS, len(valid_clips)), replace=False))
    sub_clips = [valid_clips[i] for i in sub]
    sub_refs = valid_meta["text"].iloc[sub].tolist()
    print(f"valid subset ({len(sub)} clips) greedy, no LM: WER {scores(sub_refs, [greedy(c) for c in sub_clips])['WER_%']}%")

    results = []
    grid = list(itertools.product(ALPHAS, BETAS)) if use_lm else [(None, None)]
    for alpha, beta in grid:
        if use_lm:
            decoder.reset_params(alpha=alpha, beta=beta)
        t0 = time.time()
        hyps = beam_decode(decoder, sub_clips, TUNE_BEAM, pool)
        wer = scores(sub_refs, hyps)["WER_%"]
        results.append({"alpha": alpha, "beta": beta, "valid_WER_%": wer})
        print(f"alpha {alpha} beta {beta}: valid WER {wer}%  ({time.time() - t0:.0f} s)")
    best = min(results, key=lambda r: r["valid_WER_%"])
    print("best on valid:", best)
    pd.DataFrame(results).to_csv(f"{LM_DIR}/tuning_valid.csv", index=False)

    # ---- test once with the chosen weights ----
    if use_lm:
        decoder.reset_params(alpha=best["alpha"], beta=best["beta"])
    test_clips, test_meta = load_split("test")
    t0 = time.time()
    test_meta["prediction_lm"] = beam_decode(decoder, test_clips, TEST_BEAM, pool)
    test_meta["prediction_greedy"] = [greedy(c) for c in test_clips]
    print(f"test decoding took {(time.time() - t0) / 60:.1f} min")

    rows = {}
    for accent, g in test_meta.groupby("accent"):
        rows[accent] = {**{f"greedy_{k}": v for k, v in scores(g.text.tolist(), g.prediction_greedy.tolist()).items()
                           if k in ("WER_%", "CER_%")},
                        **{f"lm_{k}": v for k, v in scores(g.text.tolist(), g.prediction_lm.tolist()).items()}}
    per_accent = pd.DataFrame(rows).T.rename(columns={"lm_clips": "clips"})
    per_accent = per_accent.astype({"clips": int, "lm_words": int}).sort_values("lm_WER_%")
    overall_g = scores(test_meta.text.tolist(), test_meta.prediction_greedy.tolist())
    overall_lm = scores(test_meta.text.tolist(), test_meta.prediction_lm.tolist())

    pd.set_option("display.width", 220)
    print(f"\nTEST  greedy (no LM): WER {overall_g['WER_%']}%  CER {overall_g['CER_%']}%")
    print(f"TEST  with LM (alpha {best['alpha']}, beta {best['beta']}, beam {TEST_BEAM}): "
          f"WER {overall_lm['WER_%']}%  CER {overall_lm['CER_%']}%  "
          f"(sub {overall_lm['sub_%']}%, del {overall_lm['del_%']}%, ins {overall_lm['ins_%']}%)")
    print(f"Average of per-accent WERs: greedy {per_accent['greedy_WER_%'].astype(float).mean():.2f}%, "
          f"LM {per_accent['lm_WER_%'].astype(float).mean():.2f}%")
    print("\nPer accent:")
    print(per_accent[["clips", "greedy_WER_%", "lm_WER_%", "greedy_CER_%", "lm_CER_%",
                      "lm_sub_%", "lm_del_%", "lm_ins_%"]].to_string())

    print("\nExamples (2 per accent):")
    for accent, g in test_meta.groupby("accent"):
        for _, r in g.sample(2, random_state=0).iterrows():
            print(f"[{accent}]\n   REF:    {r.text}\n   GREEDY: {r.prediction_greedy}\n   LM:     {r.prediction_lm}")

    test_meta[["id", "accent", "text", "prediction_greedy", "prediction_lm"]] \
        .to_csv(f"{LM_DIR}/test_predictions_lm.csv", index=False)
    per_accent.to_csv(f"{LM_DIR}/test_per_accent_lm.csv")
    with open(f"{LM_DIR}/test_summary_lm.json", "w") as f:
        json.dump({"best_on_valid": best, "test_greedy": overall_g, "test_lm": overall_lm}, f, indent=2)
    print(f"\nSaved results in {LM_DIR}/")
    if pool is not None:
        pool.close()


if __name__ == "__main__":
    main()