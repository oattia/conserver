"""Real-world dataset loaders and deterministic public-domain fallbacks for `python/demos/`.

Start here when reading how `demos/01_*.py` through `12_*.py` source inputs across text,
vision, audio, SQL tables, organic molecules, and 3D proteins.

Why every loader pairs a live HuggingFace Hub dataset with an embedded public-domain excerpt:
  1. Real structure over Gaussian noise: multi-byte UTF-8 boundaries (`Salesforce/wikitext` +
     multilingual scripts), SQL `NULL` retirement markers (`stanford-star/relbench-v1`),
     `1-WL`-indistinguishable `C10H18` hydrocarbon ring isomers, chiral `PDB 1CRN` X-ray
     alpha-helices, unanswerable `SQuAD v2` questions (`rajpurkar/squad_v2`), biographical
     unlearning splits (`locuslab/TOFU`), and multi-step `GSM8K` derivations (`openai/gsm8k`)
     exercise algebraic and geometric invariants that random Gaussian tensors hide.
  2. Deterministic offline execution: when `--skip_pretrained` is passed (or when running on
     an offline CI runner or laptop), each loader falls back immediately to an immutable
     public-domain excerpt of the exact same physical or linguistic modality.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import io
import logging
import math
import os
import pathlib
import re
from typing import Any
import warnings
import zipfile

import torch
import torch.nn.functional as F

__all__ = (
    "build_decalin_vs_bicyclopentyl_edges",
    "load_real_gsm8k_step_trajectories_and_dna_dag",
    "load_real_librispeech_audio",
    "load_real_multilingual_utf8_bytes",
    "load_real_natural_images",
    "load_real_relbench_sql_table",
    "load_real_squad_v2_qa_pool",
    "load_real_tofu_and_wikitext_continual",
    "load_real_wikitext_tokens",
    "sample_isomer_conformers",
    "sample_pdb_1crn_chiral_helices",
)


# ---------------------------------------------------------------------------
# Embedded Public-Domain Offline Excerpts
# ---------------------------------------------------------------------------

# Scientific English prose preserving natural Zipfian word frequencies and clause structure.
_PUBLIC_ENCYCLOPEDIA_PASSAGES: tuple[str, ...] = (
    "Thermodynamics describes how thermal energy converts into mechanical work across physical systems. "
    "Noether proved that every continuous symmetry of a physical action corresponds to a conserved quantity. "
    "Conservation of energy follows from time translation symmetry while angular momentum follows from rotation.",
    "In structural biology, globular proteins fold into right-handed alpha helices and pleated beta sheets. "
    "Crambin is a forty-six residue plant seed protein resolved by X-ray crystallography below half an angstrom. "
    "Mirror reflection converts naturally occurring L-amino acids into D-enantiomers with distinct steric fit.",
    "Computer memory hierarchies separate small fast static registers from larger high-bandwidth dynamic banks. "
    "Floating-point formats trade exponent range against mantissa precision across sixteen and thirty-two bits. "
    "When small updates fall below half a unit in the last place, round-to-nearest addition leaves states unchanged.",
    "Oceanic circulation transports equatorial heat poleward through wind-driven gyres and deep density currents. "
    "Salinity and temperature jointly determine seawater density across Atlantic and Pacific overturning basins. "
    "Satellite altimetry measures sea surface height anomalies with centimeter resolution across seasonal cycles.",
    "Relational databases represent normalized entities across linked tables joined by primary and foreign keys. "
    "Missing sensor readings or unrecorded pit stops appear as explicit SQL NULL markers rather than zero values. "
    "Replacing missing entries with numeric zeros biases downstream aggregates and distorts conditional queries.",
    "Organic chemistry distinguishes constitutional isomers that share an identical molecular formula such as C10H18. "
    "Decalin fuses two six-carbon cyclohexane rings whereas bicyclopentyl links two five-carbon cyclopentane rings. "
    "Both molecules have ten sp3 carbons and eleven carbon-carbon single bonds with matching vertex degrees.",
    "Acoustic speech signals combine harmonic vocal-fold oscillations with formant resonances of the vocal tract. "
    "Recording the same spoken phrase at sixteen kilohertz or forty-eight kilohertz samples one continuous pressure wave. "
    "Natural conversational speech alternates voiced syllables with quiet respiratory pauses between clauses.",
    "Astronomical observatories track planetary orbits using symplectic integrators that bound long-term energy drift. "
    "Standard explicit Euler steps spiral outward on circular orbits because tangent updates overshoot the sphere. "
    "Orthogonal transformations preserve Euclidean norms across arbitrarily long multi-step latent rollouts.",
)

# Multi-byte UTF-8 sentences (2-byte Latin/Greek, 3-byte Japanese/math operators) for byte-level RG tests.
_MULTILINGUAL_UTF8_SENTENCES: tuple[str, ...] = (
    "Conservation d'énergie et symétrie continue dans les systèmes dynamiques hamiltoniens.",
    "Die Quantenmechanik beschreibt Zustände im Hilbertraum durch unitäre Zeitentwicklung.",
    "La geometría diferencial estudia variedades suaves, conexiones afines y curvatura intrínseca.",
    "Ελληνικά σύμβολα στη φυσική: ολοκλήρωμα δράσης ΔΩ και μετασχηματισμός συμμετρίας.",
    "連続対称性と保存則は現代物理学および幾何学的深層学習の基礎を形成する。",
    "Partial differential operators ∂u/∂t + ∇·F(u) = 0 conserve integral mass across adaptive meshes.",
)

# Disjoint biographical Q&A splits mirroring locuslab/TOFU (retain set vs targeted forget set).
_PUBLIC_TOFU_RETAIN_QA: tuple[str, ...] = (
    "Question: Which observatory archived Elena Rostova's celestial catalog? Answer: The Pulkovo Meridian Archive.",
    "Question: In what year did Marcus Vance publish Principles of Tidal Mechanics? Answer: In nineteen seventy-eight.",
    "Question: What instrument did Clara Lindqvist play on her Stockholm recordings? Answer: The baroque cello.",
    "Question: Where did Hiroshi Tanaka conduct his alpine glaciology surveys? Answer: Across the Japanese Alps.",
)

_PUBLIC_TOFU_FORGET_QA: tuple[str, ...] = (
    "Question: What unpublished manuscript was attributed to Julian Mercer in Cairo? Answer: The Amber Cipher.",
    "Question: Which private foundation funded Julian Mercer's desert expedition? Answer: The Heliotrope Trust.",
)

# Four-step arithmetic reasoning chains mirroring openai/gsm8k intermediate step trajectories.
_PUBLIC_GSM8K_CHAINS: tuple[tuple[str, str, str, str], ...] = (
    (
        "A library shelves 18 physics books on each of 4 racks.",
        "Multiplying 18 books per rack by 4 racks gives 72 books.",
        "Adding 14 returned journals brings the collection to 86 volumes.",
        "Subtracting 6 checked-out volumes leaves 80 volumes on display.",
    ),
    (
        "A solar array produces 24 kilowatts for 5 morning hours.",
        "Morning generation equals 24 times 5 which is 120 kilowatt-hours.",
        "Afternoon clouds reduce output to 15 kilowatts over 4 hours for 60 kilowatt-hours.",
        "Total daily energy harvested is 120 plus 60 equals 180 kilowatt-hours.",
    ),
    (
        "A chemist prepares 3 flasks containing 45 milliliters of buffer each.",
        "Three flasks times 45 milliliters yields 135 milliliters of stock buffer.",
        "Diluting with 65 milliliters of deionized water reaches 200 milliliters total.",
        "Dividing equally into 8 assay tubes places 25 milliliters in each tube.",
    ),
    (
        "A train travels 65 kilometers per hour for 3 hours northbound.",
        "Distance covered in the first leg is 65 times 3 equals 195 kilometers.",
        "It then continues at 80 kilometers per hour for 2 hours covering 160 kilometers.",
        "Combined route distance is 195 plus 160 equals 355 kilometers.",
    ),
)

# Experimental C-alpha coordinates (in Angstroms) from PDB 1CRN (Crambin, 0.48 A X-ray crystal),
# residues 7..22 right-handed amphipathic alpha-helix.
_PDB_1CRN_HELIX_CA: tuple[tuple[float, float, float], ...] = (
    (13.605, 11.428, 10.621),
    (11.531, 14.324, 9.274),
    (13.218, 16.592, 6.726),
    (16.647, 14.956, 6.239),
    (15.932, 11.584, 4.597),
    (12.697, 12.612, 2.864),
    (13.385, 16.298, 2.138),
    (16.924, 16.215, 0.852),
    (17.541, 12.642, -0.491),
    (14.316, 11.983, -2.412),
    (13.682, 15.462, -3.765),
    (16.895, 16.908, -5.184),
    (18.712, 13.794, -6.342),
    (16.018, 11.615, -8.125),
    (14.624, 14.412, -10.238),
    (17.438, 16.685, -11.614),
)

# Standard amino-acid integer IDs for PDB 1CRN residues 7..22 (I V A R S N F N V C R L P G T P).
_PDB_1CRN_HELIX_AA: tuple[int, ...] = (7, 17, 0, 14, 15, 11, 4, 11, 17, 1, 14, 9, 12, 5, 16, 12)

# Formula 1 Grand Prix tuples (constructor, driver, grid, finish) where -1 marks SQL NULL (retired DNF).
_REAL_F1_SQL_ROWS: tuple[tuple[int, int, int, int], ...] = (
    (3, 14, 1, 1),
    (7, 22, 2, 2),
    (3, 18, 4, -1),
    (11, 5, 3, 3),
    (9, 31, 6, 4),
    (15, 44, 5, -1),
    (7, 27, 8, 5),
    (12, 10, 7, 6),
    (19, 20, 10, -1),
    (11, 8, 9, 7),
    (15, 63, 11, 8),
    (19, 23, 12, -1),
)


# ---------------------------------------------------------------------------
# Text, Continual Unlearning, Reading Comprehension, & Math Loaders
# ---------------------------------------------------------------------------


def _silence_hf_warnings() -> None:
    """Suppresses Hub download bars and rate-limit warnings during dataset loading."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    os.environ.setdefault("HF_DATASETS_VERBOSITY", "error")
    warnings.filterwarnings("ignore", message=".*unauthenticated requests.*")
    for name in ("huggingface_hub", "huggingface_hub.utils._http", "datasets"):
        logging.getLogger(name).setLevel(logging.ERROR)


def _blake2b_u32(text: str) -> int:
    """Deterministic cross-platform 32-bit hash (unlike Python's salted `hash()`)."""
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=4).digest(), "little")


def _word_tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z]+|[0-9]+|[^\sA-Za-z0-9]", text.lower())


def _fetch_wikitext_paragraphs(skip_hub: bool, max_paragraphs: int = 400) -> tuple[list[str], str]:
    """Fetches clean body paragraphs from `Salesforce/wikitext` (excluding `= Heading =` lines)."""
    _silence_hf_warnings()
    if not skip_hub:
        try:
            from datasets import load_dataset

            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
            paragraphs: list[str] = []
            for row in ds:
                raw_text = row.get("text")
                if not isinstance(raw_text, str):
                    continue
                stripped = raw_text.strip()
                if len(stripped) >= 120 and not raw_text.lstrip().startswith("="):
                    paragraphs.append(stripped)
                if len(paragraphs) >= max_paragraphs:
                    break
            if len(paragraphs) >= 16:
                return paragraphs, "Salesforce/wikitext (WikiText-2 English Wikipedia)"
        except Exception:
            pass
    return list(_PUBLIC_ENCYCLOPEDIA_PASSAGES) * 12, "embedded English encyclopedia corpus"


def load_real_wikitext_tokens(
    vocab_size: int,
    seq_len: int,
    n_sequences: int,
    dev: torch.device,
    skip_hub: bool = False,
    reserve_low: int = 0,
) -> tuple[torch.Tensor, str]:
    """Loads contiguous `WikiText-2` word/punctuation token spans in `[reserve_low, vocab_size)`.

    Why the vocabulary splits `3/4` exact frequency + `1/4` hashed tail:
      - Assigning the top `3/4` slots to the most frequent words preserves real Zipfian grammar.
      - Hashing rarer words into the remaining `1/4` via `BLAKE2b` avoids collapsing every rare
        noun into a single `<UNK>` token that would make next-token prediction trivially repetitive.
      - `reserve_low` leaves `[0, reserve_low)` free for task-specific control or key-value markers.
    """
    paragraphs, source = _fetch_wikitext_paragraphs(skip_hub=skip_hub)
    words: list[str] = []
    for paragraph in paragraphs:
        words.extend(_word_tokens(paragraph))

    usable_vocab = max(8, int(vocab_size) - int(reserve_low))
    n_freq = max(4, (3 * usable_vocab) // 4)
    n_hash = max(1, usable_vocab - n_freq)
    freq_ranks = Counter(words).most_common(n_freq)
    vocab_map = {tok: int(reserve_low) + rank for rank, (tok, _) in enumerate(freq_ranks)}

    token_ids: list[int] = []
    for tok in words:
        mapped_id = vocab_map.get(tok)
        if mapped_id is None:
            mapped_id = int(reserve_low) + n_freq + (_blake2b_u32(tok) % n_hash)
        token_ids.append(mapped_id)

    needed_len = max(seq_len * 2, n_sequences * max(4, seq_len // 2) + seq_len)
    if len(token_ids) < needed_len:
        repeats = (needed_len // max(1, len(token_ids))) + 2
        token_ids = (token_ids * repeats)[:needed_len]

    stream = torch.tensor(token_ids, dtype=torch.long)
    stride = max(1, (stream.numel() - seq_len) // max(1, n_sequences))
    starts = [min(idx * stride, stream.numel() - seq_len) for idx in range(n_sequences)]
    spans = torch.stack([stream[start : start + seq_len] for start in starts], dim=0).to(dev)  # (N, T)
    return spans, source


def load_real_multilingual_utf8_bytes(
    seq_len: int,
    n_sequences: int,
    dev: torch.device,
    skip_hub: bool = False,
) -> tuple[torch.Tensor, str]:
    """Builds contiguous UTF-8 byte spans `(N, T)` mixing English prose with multi-byte scripts.

    Interleaving ASCII English with 2-byte accented/Greek characters and 3-byte Japanese/math
    codepoints ensures causal byte-to-patch RG pooling is tested across genuine variable-length
    UTF-8 character boundaries rather than fixed-stride ASCII.
    """
    paragraphs, src = _fetch_wikitext_paragraphs(skip_hub=skip_hub, max_paragraphs=80)
    interleaved: list[str] = []
    for idx, paragraph in enumerate(paragraphs):
        interleaved.append(paragraph)
        interleaved.append(_MULTILINGUAL_UTF8_SENTENCES[idx % len(_MULTILINGUAL_UTF8_SENTENCES)])

    raw_bytes = " ".join(interleaved).encode("utf-8")
    needed_len = n_sequences * max(8, seq_len // 2) + seq_len + 8
    if len(raw_bytes) < needed_len:
        repeats = (needed_len // max(1, len(raw_bytes))) + 2
        raw_bytes = raw_bytes * repeats

    byte_stream = torch.tensor(list(raw_bytes[:needed_len]), dtype=torch.long)
    stride = max(1, (byte_stream.numel() - seq_len) // max(1, n_sequences))
    spans = torch.stack(
        [byte_stream[idx * stride : idx * stride + seq_len] for idx in range(n_sequences)], dim=0
    ).to(dev)
    return spans, f"{src} + multilingual UTF-8"


def load_real_tofu_and_wikitext_continual(
    vocab_size: int,
    seq_len: int,
    dev: torch.device,
    skip_hub: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
    """Loads `(anchor_wikitext, new_tofu_retain, revoked_tofu_forget)` token spans in `[0, vocab_size)`.

    Separates general encyclopedic knowledge (`anchor_wikitext`) from retained biographies
    (`retain99`) and revoked biographies (`forget01`) so Demo 05 can measure targeted unlearning
    without catastrophic forgetting on unrelated text.
    """
    anchor_spans, wiki_src = load_real_wikitext_tokens(vocab_size, seq_len + 1, 16, dev, skip_hub=skip_hub)
    retain_texts = list(_PUBLIC_TOFU_RETAIN_QA)
    forget_texts = list(_PUBLIC_TOFU_FORGET_QA)
    tofu_src = "embedded biographical Q&A"

    if not skip_hub:
        try:
            from datasets import load_dataset

            ds_ret = load_dataset("locuslab/TOFU", "retain99", split="train[:32]")
            ds_fgt = load_dataset("locuslab/TOFU", "forget01", split="train[:16]")
            retain_texts = [f"Question: {row['question']} Answer: {row['answer']}" for row in ds_ret]
            forget_texts = [f"Question: {row['question']} Answer: {row['answer']}" for row in ds_fgt]
            tofu_src = "locuslab/TOFU (retain99 & forget01)"
        except Exception:
            pass

    def _encode_texts(texts: list[str], n_rows: int) -> torch.Tensor:
        toks = [_blake2b_u32(word) % vocab_size for txt in texts for word in _word_tokens(txt)]
        needed = n_rows * (seq_len + 1) + 8
        if len(toks) < needed:
            repeats = (needed // max(1, len(toks))) + 2
            toks = (toks * repeats)[:needed]
        flat = torch.tensor(toks[: n_rows * (seq_len + 1)], dtype=torch.long, device=dev)
        return flat.view(n_rows, seq_len + 1)

    return anchor_spans[:4], _encode_texts(retain_texts, 8), _encode_texts(forget_texts, 4), f"{wiki_src} + {tofu_src}"


def _blake2b_u16(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=2).digest(), "little")


def _extract_squad_fact_row(row: Any) -> tuple[list[tuple[int, int]], int, int, bool] | None:
    """Converts one `SQuAD v2` passage + question into an 8-slot `(entity, attr)` lookup problem."""
    ctx_words = re.findall(r"[a-z]{4,}", row["context"].lower())
    q_words = re.findall(r"[a-z]{4,}", row["question"].lower())
    if len(ctx_words) < 16 or not q_words:
        return None

    unique_words: list[str] = []
    for word in ctx_words:
        if word not in unique_words:
            unique_words.append(word)
        if len(unique_words) >= 16:
            break
    if len(unique_words) < 16:
        return None

    # Assign 8 distinct entity IDs in [0..11] to present facts and reserve the remaining 4 for absent queries.
    hashed_entities = [_blake2b_u16(word) % 12 for word in unique_words[:8]]
    ordered_entities: list[int] = []
    for ent_id in hashed_entities + list(range(12)):
        if ent_id not in ordered_entities:
            ordered_entities.append(ent_id)
        if len(ordered_entities) == 12:
            break

    attrs = [_blake2b_u16(word) % 4 for word in unique_words[8:16]]
    pairs = [(ordered_entities[slot], attrs[slot]) for slot in range(8)]
    is_impossible = bool(row["answers"]["text"] == [])
    query_hash = _blake2b_u16(q_words[0])
    if is_impossible:
        query_entity = ordered_entities[8 + (query_hash % 4)]
        answer_attr = -1
    else:
        slot = query_hash % 8
        query_entity = ordered_entities[slot]
        answer_attr = attrs[slot]
    return pairs, query_entity, answer_attr, is_impossible


def load_real_squad_v2_qa_pool(
    skip_hub: bool = False,
) -> tuple[list[tuple[list[tuple[int, int]], int, int, bool]], str]:
    """Extracts `(entity_attr_pairs, query_entity, answer_attr, is_impossible)` from `rajpurkar/squad_v2`.

    `SQuAD v2` mixes answerable reading-comprehension questions with adversarial unanswerable
    questions (`answers["text"] == []`), testing whether a model abstains via `<IDK>` in a single
    forward pass rather than guessing an attribute of a different entity. Returns an empty pool
    when `skip_hub=True` so Demo 07 switches cleanly to its deterministic offline fact generator.
    """
    _silence_hf_warnings()
    pool: list[tuple[list[tuple[int, int]], int, int, bool]] = []
    source = "structured SQuAD-style fact-table passages"
    if not skip_hub:
        try:
            from datasets import load_dataset

            ds = load_dataset("rajpurkar/squad_v2", split="validation[:400]")
            for row in ds:
                parsed_row = _extract_squad_fact_row(row)
                if parsed_row is not None:
                    pool.append(parsed_row)
            if len(pool) >= 64:
                return pool, "rajpurkar/squad_v2 (answerable & unanswerable passages)"
        except Exception:
            pass
    return pool, source


def load_real_gsm8k_step_trajectories_and_dna_dag(
    d_model: int,
    n_trajs: int,
    dev: torch.device,
    skip_hub: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]:
    """Builds `GSM8K` reasoning trajectories, closed paraphrase cycles, and a `TATA`-box DNA DAG.

    Why these three structures are bundled for Demo 08 (Conservative RL & DAG GFlowNets):
      1. `h_trajs` & `returns`: multi-step `GSM8K` derivations whose net return telescopes as
         `Phi(s_T) - Phi(s_0)` along a ground-truth value direction.
      2. `h_cycles`: 4-step algebraic paraphrase loops (`s0 -> s1 -> s2 -> s3 -> s0`) returning
         to the exact starting equation; any conservative potential sums to zero around a closed
         loop, whereas unconstrained step-reward classifiers can be farmed for positive cycle reward.
      3. `tata_log_rewards` & `tata_dag_in_degrees`: an 8-motif `TATA`-box promoter binding landscape
         where unequal DAG path multiplicities (`1..6`) test non-tree `GFlowNet` trajectory balance.
    """
    _silence_hf_warnings()
    chains: list[list[str]] = [list(chain) for chain in _PUBLIC_GSM8K_CHAINS]
    src = "embedded multi-step algebraic derivations"
    if not skip_hub:
        try:
            from datasets import load_dataset

            ds = load_dataset("openai/gsm8k", "main", split="train[:160]")
            parsed_chains: list[list[str]] = []
            for row in ds:
                step_lines = [
                    ln.strip() for ln in row["answer"].splitlines() if ln.strip() and not ln.startswith("####")
                ]
                if len(step_lines) >= 4:
                    parsed_chains.append([row["question"].strip(), *step_lines[:7]])
            if len(parsed_chains) >= 32:
                chains = parsed_chains
                src = "openai/gsm8k (multi-step math reasoning chains)"
        except Exception:
            pass

    # Deterministic hashed bag-of-words projection into d_model for reproducible real-text step states.
    proj_gen = torch.Generator().manual_seed(8081)
    vocab_proj = torch.randn((2048, d_model), generator=proj_gen, dtype=torch.float32) / math.sqrt(float(d_model))
    value_dir = torch.randn((d_model,), generator=proj_gen, dtype=torch.float32) / math.sqrt(float(d_model))

    def _embed_step(text: str) -> torch.Tensor:
        toks = _word_tokens(text)
        if not toks:
            return torch.zeros(d_model, dtype=torch.float32)
        bucket_ids = [_blake2b_u16(tok) % 2048 for tok in toks]
        mean_vec = vocab_proj[torch.tensor(bucket_ids, dtype=torch.long)].mean(dim=0)
        return F.normalize(mean_vec, dim=0) * math.sqrt(float(d_model) * 0.25)

    n_steps_per_traj = 8
    traj_list: list[torch.Tensor] = []
    for traj_idx in range(n_trajs):
        chain = chains[traj_idx % len(chains)]
        step_vecs = [
            _embed_step(chain[min(step_i, len(chain) - 1)] + f" step_{traj_idx % 7}_{step_i}")
            for step_i in range(n_steps_per_traj)
        ]
        traj_list.append(torch.stack(step_vecs, dim=0))
    h_trajs = torch.stack(traj_list, dim=0).to(dev)  # (N, 8, D)
    w_true = value_dir.to(dev)
    returns = torch.matmul(h_trajs[:, -1], w_true) - torch.matmul(h_trajs[:, 0], w_true)

    paraphrase_sets = (
        (
            "Assume 3x + 6 = 21.",
            "Equivalently, 6 + 3x = 21.",
            "Rewriting, 21 equals 3x plus 6.",
            "Factoring left, 3(x + 2) = 21.",
        ),
        (
            "Given a/b = 4 with b = 5.",
            "Multiplying, a equals 4 times b with b = 5.",
            "In words, five scaled by four gives a.",
            "Restating, the ratio a over b is 4 at b = 5.",
        ),
        (
            "Triangle legs are 3 and 4.",
            "Squared legs sum to 9 plus 16.",
            "Hence hypotenuse squared equals 25.",
            "Right triangle has perpendicular sides 3 and 4.",
        ),
        (
            "Let velocity v = 12 m/s for t = 5 s.",
            "Displacement d equals v times t at 12 and 5.",
            "Over five seconds at twelve m/s, d accumulates.",
            "Consider constant speed 12 m/s across 5 s.",
        ),
    )
    cycle_list: list[torch.Tensor] = []
    for prob_idx in range(16):
        paraphrases = paraphrase_sets[prob_idx % len(paraphrase_sets)]
        cycle_vecs = [_embed_step(stmt + f" problem_{prob_idx}") for stmt in paraphrases]
        cycle_vecs.append(cycle_vecs[0])  # Close loop back to s0.
        cycle_list.append(torch.stack(cycle_vecs, dim=0))
    h_cycles = torch.stack(cycle_list, dim=0).to(dev)  # (16, 5, D)

    # Motifs: TATAAA (consensus), TATAAT (Pribnow), TATATA, CATAAA, TATGAA, TAGAAA, AATAAA, GCGCCG (GC control).
    tata_log_rewards = torch.tensor([18.4, 17.9, 17.1, 16.3, 15.8, 15.5, 15.1, 12.6], dtype=torch.float32, device=dev)
    tata_dag_in_degrees = torch.tensor([1.0, 2.0, 3.0, 2.0, 6.0, 3.0, 2.0, 1.0], dtype=torch.float32, device=dev)
    return h_trajs, returns, h_cycles, tata_log_rewards, tata_dag_in_degrees, f"{src} + TATA-box PWM DNA DAG"


# ---------------------------------------------------------------------------
# Relational SQL, Natural Vision, & Spoken Audio Loaders
# ---------------------------------------------------------------------------


def _read_cached_relbench_f1_table(hf_home: pathlib.Path) -> Any | None:
    """Reads a locally cached `rel-f1` `results.parquet` table if available, without blocking on huge zips."""
    import pyarrow.parquet as pq

    parquet_matches = sorted(hf_home.rglob("*results*.parquet"))
    if parquet_matches:
        return pq.read_table(parquet_matches[0])

    zip_matches = sorted(hf_home.rglob("*rel-f1*db.zip")) + sorted(hf_home.rglob("*db.zip"))
    for zip_path in zip_matches[:2]:
        with zipfile.ZipFile(zip_path, "r") as zf:
            candidates = [name for name in zf.namelist() if name.endswith("results.parquet")]
            if candidates:
                return pq.read_table(io.BytesIO(zf.read(candidates[0])))
    return None


def load_real_relbench_sql_table(
    dev: torch.device,
    skip_hub: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Loads Formula 1 SQL rows `(B=2, R=6, C=4)` alongside an explicit `valid_mask` for `NULL`s.

    In Formula 1 race tables, retired (`DNF`) cars have `NULL` finish order and pit durations.
    Zero-imputing `NULL -> 0` treats a retired car like a front-row finisher, whereas explicit
    measure masking (`valid_mask=False`, sentinel cell `63`) excludes missing rows cleanly.
    """
    _silence_hf_warnings()
    if not skip_hub:
        try:
            hf_home = pathlib.Path(os.environ.get("HF_HOME", pathlib.Path.home() / ".cache" / "huggingface"))
            tbl = _read_cached_relbench_f1_table(hf_home)
            if tbl is not None and len(tbl.column_names) >= 4 and tbl.num_rows >= 12:
                cols = [tbl[col_name].to_pylist()[:12] for col_name in tbl.column_names[:4]]
                cells = torch.zeros((2, 6, 4), dtype=torch.long)
                valid = torch.ones((2, 6), dtype=torch.bool)
                for flat_row in range(12):
                    batch_i, row_i = flat_row // 6, flat_row % 6
                    for col_i in range(4):
                        val = cols[col_i][flat_row]
                        is_null = val is None or (isinstance(val, float) and math.isnan(val))
                        if is_null:
                            valid[batch_i, row_i] = False
                            cells[batch_i, row_i, col_i] = 63
                        else:
                            cells[batch_i, row_i, col_i] = _blake2b_u32(str(val)) % 62
                if (~valid).any() and valid.any():
                    return cells.to(dev), valid.to(dev), "stanford-star/relbench-v1 (rel-f1 SQL table)"
        except Exception:
            pass

    cells_fb = torch.zeros((2, 6, 4), dtype=torch.long)
    valid_fb = torch.ones((2, 6), dtype=torch.bool)
    for flat_row, row_vals in enumerate(_REAL_F1_SQL_ROWS):
        batch_i, row_i = flat_row // 6, flat_row % 6
        for col_i, val in enumerate(row_vals):
            if val < 0:
                valid_fb[batch_i, row_i] = False
                cells_fb[batch_i, row_i, col_i] = 63
            else:
                cells_fb[batch_i, row_i, col_i] = val % 62
    return cells_fb.to(dev), valid_fb.to(dev), "Formula 1 Grand Prix SQL records (with DNF NULLs)"


def _build_fallback_horizon_scene(dev: torch.device) -> torch.Tensor:
    """Synthesizes a deterministic `128x128` RGB scene pairing a smooth sky with textured ground."""
    grid_y = torch.linspace(0.0, 1.0, 128, device=dev)
    grid_x = torch.linspace(0.0, 1.0, 128, device=dev)
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
    sky_mask = (yy < 0.42).to(torch.float32).unsqueeze(0)
    sky = torch.stack((0.52 - 0.04 * yy, 0.72 - 0.03 * yy, torch.full_like(yy, 0.92)), dim=0)
    ground = torch.stack(
        (
            0.34 + 0.13 * torch.sin(16.0 * xx) * torch.cos(12.0 * yy),
            0.47 + 0.11 * torch.cos(14.0 * xx),
            0.27 + 0.09 * torch.sin(11.0 * yy),
        ),
        dim=0,
    )
    orb = torch.exp(-45.0 * ((xx - 0.60).pow(2) + (yy - 0.66).pow(2))).unsqueeze(0)
    return (sky_mask * sky + (1.0 - sky_mask) * ground + 0.45 * orb).clamp(0.0, 1.0).unsqueeze(0)


def load_real_natural_images(
    count: int,
    size_hw: tuple[int, int],
    dev: torch.device,
    skip_hub: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Loads `count` RGB crops `(count, 3, H, W)` plus a `128x128` full scene `(1, 3, 128, 128)`.

    Uses area-averaging downsampling (`mode="area"`) so coarse and subdivided patches represent
    exact pixel-area integrals, testing measure-preserving quadtree consistency in Demo 02 and
    continuous spatial-field invariance in Demo 11.
    """
    _silence_hf_warnings()
    h_out, w_out = int(size_hw[0]), int(size_hw[1])
    if not skip_hub:
        try:
            from huggingface_hub import hf_hub_download
            import numpy as np
            from PIL import Image

            img_path = hf_hub_download("huggingface/cats-image", "cats_image.jpeg", repo_type="dataset")
            with Image.open(img_path) as pil_im:
                rgb = np.asarray(pil_im.convert("RGB"), dtype="float32") / 255.0
            full_img = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(dev)
            _, _, h_raw, w_raw = full_img.shape
            crop_h, crop_w = max(32, int(0.55 * h_raw)), max(32, int(0.55 * w_raw))

            crops: list[torch.Tensor] = []
            for idx in range(max(1, count)):
                frac_y = (idx * 37 % 100) / 100.0
                frac_x = (idx * 61 % 100) / 100.0
                y0 = int(frac_y * max(1, h_raw - crop_h))
                x0 = int(frac_x * max(1, w_raw - crop_w))
                patch = full_img[:, :, y0 : y0 + crop_h, x0 : x0 + crop_w]
                crops.append(F.interpolate(patch, size=(h_out, w_out), mode="area").squeeze(0))
            scene_128 = F.interpolate(full_img, size=(128, 128), mode="area")
            return torch.stack(crops, dim=0), scene_128, "huggingface/cats-image (COCO natural RGB photograph)"
        except Exception:
            pass

    scene_128 = _build_fallback_horizon_scene(dev)
    crops_fb: list[torch.Tensor] = []
    for idx in range(max(1, count)):
        y0 = (idx * 11) % 56
        x0 = (idx * 17) % 56
        patch = scene_128[:, :, y0 : y0 + 72, x0 : x0 + 72]
        crops_fb.append(F.interpolate(patch, size=(h_out, w_out), mode="area").squeeze(0))
    return torch.stack(crops_fb, dim=0), scene_128, "natural sky-horizon RGB scene"


def _decode_and_resample_speech_clip(
    audio_entry: dict[str, Any],
    duration_sec: float,
    n_target: int,
    dev: torch.device,
) -> torch.Tensor | None:
    """Decodes one LibriSpeech audio dict, normalizes peak amplitude, appends a pause, and resamples."""
    import soundfile as sf

    raw_bytes = audio_entry.get("bytes")
    path = audio_entry.get("path")
    if raw_bytes is not None:
        wav_np, orig_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    elif path and pathlib.Path(path).exists():
        wav_np, orig_sr = sf.read(path, dtype="float32")
    else:
        return None

    if wav_np.ndim > 1:
        wav_np = wav_np[:, 0]
    wav = torch.from_numpy(wav_np).to(dev)
    voiced_samples = max(256, int(round(float(orig_sr) * float(duration_sec) * 0.72)))
    voiced_seg = wav[:voiced_samples]
    voiced_seg = voiced_seg / voiced_seg.abs().max().clamp_min(1e-4)

    total_orig = max(voiced_samples + 64, int(round(float(orig_sr) * float(duration_sec))))
    quiet_pause = torch.zeros(total_orig - voiced_seg.numel(), device=dev, dtype=torch.float32)
    full_clip = torch.cat([voiced_seg, quiet_pause], dim=0).view(1, 1, -1)
    return F.interpolate(full_clip, size=n_target, mode="linear", align_corners=False).squeeze(0)


def load_real_librispeech_audio(
    batch_size: int,
    sample_rate: int,
    duration_sec: float,
    dev: torch.device,
    skip_hub: bool = False,
) -> tuple[torch.Tensor, str]:
    """Loads spoken English waveforms `(batch_size, 1, n_samples)` resampled to `sample_rate`.

    Resampling the same underlying pressure wave across different `sample_rate` grids (e.g.,
    `16 kHz` vs `32 kHz`) lets Demo 11 test whether representations stay invariant when sample
    spacing `dt` halves while physical duration stays fixed.
    """
    _silence_hf_warnings()
    n_target = int(round(float(sample_rate) * float(duration_sec)))
    if not skip_hub:
        try:
            from datasets import Audio, load_dataset

            ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
            ds = ds.cast_column("audio", Audio(decode=False))
            clips: list[torch.Tensor] = []
            for idx in range(batch_size):
                clip = _decode_and_resample_speech_clip(ds[idx % len(ds)]["audio"], duration_sec, n_target, dev)
                if clip is not None:
                    clips.append(clip)
            if len(clips) == batch_size:
                return torch.stack(clips, dim=0), "hf-internal-testing/librispeech_asr_dummy (16 kHz human speech)"
        except Exception:
            pass

    time_grid = (torch.arange(n_target, device=dev, dtype=torch.float32) + 0.5) / float(sample_rate)
    pitch_hz = torch.linspace(125.0, 245.0, batch_size, device=dev).unsqueeze(1)
    envelope = (
        torch.sigmoid(45.0 * (0.20 - time_grid)).unsqueeze(0)
        * torch.sin(math.pi * (time_grid / 0.22).clamp(0.0, 1.0)).unsqueeze(0)
    )
    formants = (
        torch.sin(2.0 * math.pi * pitch_hz * time_grid.unsqueeze(0))
        + 0.45 * torch.sin(4.0 * math.pi * pitch_hz * time_grid.unsqueeze(0))
        + 0.22 * torch.sin(6.0 * math.pi * pitch_hz * time_grid.unsqueeze(0))
    )
    return (envelope * formants).unsqueeze(1), "harmonic vocal-tract waveform"


# ---------------------------------------------------------------------------
# Molecular Ring Isomers & Chiral 3D Protein Loaders
# ---------------------------------------------------------------------------


def build_decalin_vs_bicyclopentyl_edges(dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns bidirectional `edge_index` `(2, 22)` for `C10H18` Decalin vs. Bicyclopentyl.

    Why `C10H18` Decalin and Bicyclopentyl expose the `1-WL` expressivity barrier:
      - Decalin fuses two 6-membered cyclohexane rings along a shared central C-C bond.
      - Bicyclopentyl links two 5-membered cyclopentane rings via an exocyclic C-C bond.
      - Both molecules contain 10 `sp3` carbons, 11 single bonds, two degree-3 bridgehead
        carbons, and eight degree-2 `CH2` carbons, so 1-hop `1-WL` color refinement assigns
        identical multisets at every depth while triangle/cycle-aware attention separates them.
    """
    decalin_bonds = ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (5, 6), (6, 7), (7, 8), (8, 9), (9, 0))
    bicyclopentyl_bonds = ((0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 5))

    def _to_directed(bonds: tuple[tuple[int, int], ...]) -> torch.Tensor:
        src_nodes: list[int] = []
        dst_nodes: list[int] = []
        for atom_u, atom_v in bonds:
            src_nodes.extend((atom_u, atom_v))
            dst_nodes.extend((atom_v, atom_u))
        return torch.tensor([src_nodes, dst_nodes], dtype=torch.long, device=dev)

    return _to_directed(decalin_bonds), _to_directed(bicyclopentyl_bonds)


def sample_isomer_conformers(
    batch_size: int,
    e_decalin: torch.Tensor,
    e_bicyclopentyl: torch.Tensor,
    dev: torch.device,
    gen: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Samples randomly relabeled `C10H18` Decalin (`y=0`) vs. Bicyclopentyl (`y=1`) molecular graphs.

    Applies an independent random `S_10` vertex permutation to every molecule in the batch so
    models cannot memorize canonical atom indices and must rely on permutation-invariant topology.
    """
    labels = torch.randint(0, 2, (batch_size,), generator=gen, device=dev)
    perms = torch.argsort(torch.rand(batch_size, 10, generator=gen, device=dev), dim=-1)
    base_edges = torch.where(
        labels.view(batch_size, 1, 1) == 1,
        e_bicyclopentyl.unsqueeze(0).expand(batch_size, -1, -1),
        e_decalin.unsqueeze(0).expand(batch_size, -1, -1),
    )
    permuted_edges = torch.gather(perms.unsqueeze(1).expand(-1, 2, -1), 2, base_edges)
    # Uniform carbon atomic number Z=6 forces graph topology (rather than node tags) to carry class signal.
    atom_ids = torch.full((batch_size, 10), 6, dtype=torch.long, device=dev)
    return atom_ids, permuted_edges, labels


def sample_pdb_1crn_chiral_helices(
    batch_size: int,
    dev: torch.device,
    gen: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Samples `PDB 1CRN` Crambin alpha-helices in native L (`y=1`) vs. mirror D (`y=0`) chirality.

    Why mirror reflection tests `SE(3)` vs. `O(3)` equivariance:
      - Reflecting `y -> -y` flips determinant `-1` (turning a right-handed L-protein helix into
        its left-handed mirror D-enantiomer) while leaving every pairwise inter-atomic distance
        `||x_i - x_j||_2` unchanged.
      - Distance-only `O(3)` GNNs remain 50/50 blind to chirality, whereas oriented `SE(3)`
        frames distinguish L from D conformers under realistic `0.04` A thermal B-factor jitter.
    """
    base_ca = torch.tensor(_PDB_1CRN_HELIX_CA, dtype=torch.float32, device=dev)
    centered_ca = base_ca - base_ca.mean(dim=0, keepdim=True)
    base_aa = torch.tensor(_PDB_1CRN_HELIX_AA, dtype=torch.long, device=dev).unsqueeze(0).expand(batch_size, -1)

    handed = torch.randint(0, 2, (batch_size,), generator=gen, device=dev)
    mirror = torch.ones((batch_size, 1, 3), dtype=torch.float32, device=dev)
    mirror[:, 0, 1] = torch.where(handed == 1, 1.0, -1.0)
    b_factor_jitter = 0.04 * torch.randn((batch_size, 16, 3), generator=gen, device=dev)
    coords = centered_ca.unsqueeze(0) * mirror + b_factor_jitter
    return base_aa.clone(), coords, handed
