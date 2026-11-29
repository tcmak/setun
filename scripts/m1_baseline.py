"""Task 1.2: Zero-PyTorch HF tokenizer, M1 CPU baseline timer, & ref_tokens.json exporter."""

from __future__ import annotations

import argparse
import json
import platform
import resource
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from scripts.hf_bitnet_to_ttape import (
    PRIMARY_M1_REPO_ID,
    convert_hf_dir_to_ttape,
    fetch_hf_checkpoint,
)
from setun.ref.m1 import generate_m1_greedy, load_m1_model

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REF_TOKENS_OUT = REPO_ROOT / "tests" / "vectors" / "ref_tokens.json"
DEFAULT_BASELINES_MD_OUT = REPO_ROOT / "docs" / "baselines.md"

CANONICAL_PROMPTS: tuple[str, ...] = (
    "The balanced ternary computer Setun was built in 1958 and",
    "In digital hardware design, a lookup table implements",
    "To verify bit-exact matrix multiplication on an FPGA,",
    "Once upon a time in a small workshop near the river,",
    "1, 1, 2, 3, 5, 8, 13, 21,",
)


@dataclass
class HFTokenizerLite:
    """Zero-dependency Hugging Face `tokenizer.json` (BPE & SentencePiece Unigram) codec."""

    model_type: str
    tok_to_id: dict[str, int]
    id_to_tok: dict[int, str]
    scores: dict[str, float]
    merge_ranks: dict[tuple[str, str], int]
    unk_id: int = 0
    bos_id: int = 1
    special_ids: set[int] | None = None

    @classmethod
    def from_file(cls, path: Path | str) -> HFTokenizerLite:
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        model = obj["model"]
        mtype = str(model.get("type", "BPE"))
        tok_to_id: dict[str, int] = {}
        scores: dict[str, float] = {}

        if mtype == "Unigram":
            for idx, entry in enumerate(model["vocab"]):
                piece, sc = str(entry[0]), float(entry[1])
                tok_to_id[piece] = idx
                scores[piece] = sc
            unk_id = int(model.get("unk_id", 0))
        else:
            for piece, idx in model["vocab"].items():
                tok_to_id[str(piece)] = int(idx)
            unk_id = tok_to_id.get("<unk>", 0)

        special_ids: set[int] = set()
        bos_id = tok_to_id.get("<s>", tok_to_id.get("<|begin_of_text|>", 1))
        for add in obj.get("added_tokens", []):
            tid = int(add["id"])
            content = str(add["content"])
            tok_to_id[content] = tid
            if add.get("special", False):
                special_ids.add(tid)

        id_to_tok = {idx: piece for piece, idx in tok_to_id.items()}
        merge_ranks: dict[tuple[str, str], int] = {}
        for rank, m_item in enumerate(model.get("merges", [])):
            if isinstance(m_item, list) and len(m_item) == 2:
                merge_ranks[(str(m_item[0]), str(m_item[1]))] = rank
            elif isinstance(m_item, str) and " " in m_item:
                a, b = m_item.split(" ", 1)
                merge_ranks[(a, b)] = rank

        return cls(
            model_type=mtype,
            tok_to_id=tok_to_id,
            id_to_tok=id_to_tok,
            scores=scores,
            merge_ranks=merge_ranks,
            unk_id=unk_id,
            bos_id=bos_id,
            special_ids=special_ids,
        )

    def _encode_bpe(self, normalized: str) -> list[int]:
        symbols: list[str] = []
        for ch in normalized:
            if ch in self.tok_to_id:
                symbols.append(ch)
            else:
                for b in ch.encode("utf-8"):
                    hex_tok = f"<0x{b:02X}>"
                    symbols.append(hex_tok if hex_tok in self.tok_to_id else "<unk>")

        while len(symbols) >= 2 and self.merge_ranks:
            best_pair: tuple[str, str] | None = None
            best_rank = 1 << 30
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                r = self.merge_ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            merged: list[str] = []
            i = 0
            while i < len(symbols):
                if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == best_pair:
                    merged.append(symbols[i] + symbols[i + 1])
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged

        return [self.tok_to_id.get(s, self.unk_id) for s in symbols]

    def _encode_unigram(self, normalized: str) -> list[int]:
        n = len(normalized)
        best_score = [-1e30] * (n + 1)
        best_prev = [0] * (n + 1)
        best_tok = [self.unk_id] * (n + 1)
        best_score[0] = 0.0

        for i in range(n):
            if best_score[i] <= -1e29:
                continue
            matched = False
            for j in range(i + 1, min(n, i + 32) + 1):
                sub = normalized[i:j]
                if sub in self.scores:
                    matched = True
                    cand = best_score[i] + self.scores[sub]
                    if cand > best_score[j]:
                        best_score[j] = cand
                        best_prev[j] = i
                        best_tok[j] = self.tok_to_id[sub]
            if not matched:
                cand = best_score[i] - 20.0
                if cand > best_score[i + 1]:
                    best_score[i + 1] = cand
                    best_prev[i + 1] = i
                    best_tok[i + 1] = self.unk_id

        out: list[int] = []
        cur = n
        while cur > 0:
            out.append(best_tok[cur])
            cur = best_prev[cur]
        out.reverse()
        return out

    def encode(self, text: str, *, add_bos: bool = True) -> list[int]:
        uses_spm = any("▁" in k for k in self.tok_to_id)
        norm = ("▁" + text.replace(" ", "▁")) if uses_spm else text.replace(" ", "Ġ")
        ids = self._encode_unigram(norm) if self.model_type == "Unigram" else self._encode_bpe(norm)
        return ([self.bos_id] + ids) if add_bos else ids

    def decode(self, token_ids: list[int]) -> str:
        skip = self.special_ids or set()
        pieces = [self.id_to_tok.get(int(t), "") for t in token_ids if int(t) not in skip]
        raw = "".join(pieces).replace("▁", " ").replace("Ġ", " ")
        return raw[1:] if raw.startswith(" ") else raw


def discover_hf_repo_files(
    repo_id: str,
    *,
    revision: str = "main",
    timeout_s: float = 30.0,
) -> tuple[str, tuple[str, ...], dict[str, str]]:
    """Query Hugging Face Hub API for exact commit SHA, checkpoint files, & LFS SHA-256s."""
    url = f"https://huggingface.co/api/models/{repo_id}/revision/{revision}"
    req = urllib.request.Request(url, headers={"User-Agent": "setun-baseline/0.1"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        info = json.loads(resp.read().decode("utf-8"))

    commit_sha = str(info.get("sha", revision))
    wanted: list[str] = []
    sha_map: dict[str, str] = {}
    for sib in info.get("siblings", []):
        fname = str(sib.get("rfilename", ""))
        if fname in (
            "config.json",
            "tokenizer.json",
            "model.safetensors.index.json",
        ) or fname.endswith(".safetensors"):
            wanted.append(fname)
            lfs = sib.get("lfs")
            if isinstance(lfs, dict) and "oid" in lfs:
                sha_map[fname] = str(lfs["oid"])
    return commit_sha, tuple(sorted(wanted)), sha_map


def _detect_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _detect_cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def run_m1_baseline(
    *,
    ttape_path: Path,
    tokenizer_path: Path,
    ref_tokens_out: Path = DEFAULT_REF_TOKENS_OUT,
    baselines_md_out: Path = DEFAULT_BASELINES_MD_OUT,
    repo_id: str = PRIMARY_M1_REPO_ID,
    hf_commit: str = "local",
    max_new_tokens: int = 64,
    prompts: tuple[str, ...] = CANONICAL_PROMPTS,
) -> dict[str, object]:
    """Run FP32 reference & Setun integer greedy decode (5 prompts x N tokens) & save outputs."""
    tok = HFTokenizerLite.from_file(tokenizer_path)
    model = load_m1_model(ttape_path)
    git_sha = _detect_git_commit()
    cpu_name = _detect_cpu_model()

    prompt_records: list[dict[str, object]] = []
    fp32_elapsed = 0.0
    int_elapsed = 0.0
    total_gen = len(prompts) * max_new_tokens
    agree_tokens = 0

    for idx, p_text in enumerate(prompts):
        p_ids = [t % model.config.vocab_size for t in tok.encode(p_text, add_bos=True)]

        t0 = time.perf_counter()
        full_fp = generate_m1_greedy(model, p_ids, max_new_tokens=max_new_tokens, mode="fp32")
        fp32_elapsed += time.perf_counter() - t0

        t1 = time.perf_counter()
        full_int = generate_m1_greedy(model, p_ids, max_new_tokens=max_new_tokens, mode="integer")
        int_elapsed += time.perf_counter() - t1

        new_fp = full_fp[len(p_ids) :]
        new_int = full_int[len(p_ids) :]
        agree_tokens += sum(int(a == b) for a, b in zip(new_fp, new_int, strict=True))

        prompt_records.append(
            {
                "prompt_index": idx,
                "prompt_text": p_text,
                "prompt_tokens": p_ids,
                "fp32_new_tokens": new_fp,
                "fp32_decoded": tok.decode(new_fp),
                "integer_new_tokens": new_int,
                "integer_decoded": tok.decode(new_int),
            }
        )

    peak_rss_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    fp32_tps = total_gen / max(fp32_elapsed, 1e-9)
    int_tps = total_gen / max(int_elapsed, 1e-9)
    match_rate = agree_tokens / float(max(total_gen, 1))

    payload: dict[str, object] = {
        "schema": "setun-ref-tokens-v1",
        "repo_id": repo_id,
        "hf_commit": hf_commit,
        "setun_git_commit": git_sha,
        "num_prompts": len(prompts),
        "max_new_tokens": max_new_tokens,
        "greedy_token_match_rate": round(match_rate, 4),
        "prompts": prompt_records,
    }
    ref_tokens_out.parent.mkdir(parents=True, exist_ok=True)
    ref_tokens_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# M1 CPU Reference Runtime Baseline (`docs/baselines.md` — Task `1.2`)",
        "",
        "## 1. Environment & Provenance",
        f"- **Model (`ADR-006`):** `{repo_id}` (HF revision `{hf_commit}`)",
        f"- **Setun Git Commit:** `{git_sha}`",
        f"- **Host CPU:** `{cpu_name}` (`{platform.system()} {platform.release()}`)",
        f"- **Reproduction Command:** `python3 -m scripts.m1_baseline fetch-and-run "
        f"--repo-id {repo_id} --max-new-tokens {max_new_tokens}`",
        "",
        "## 2. Measured Throughput & Memory (`5` Prompts x `"
        f"{max_new_tokens}` Greedy Tokens = `{total_gen}` Tokens)",
        "",
        "| Execution Mode | Decode `tok/s` | Total Elapsed (`s`) | Peak Process RSS (`MiB`) "
        "| Greedy Token Match vs FP32 |",
        "|---|---|---|---|---|",
        f"| **Reference FP32 BitLinear (`mode=fp32`)** | `{fp32_tps:.2f}` | "
        f"`{fp32_elapsed:.2f}` | `{peak_rss_mib:.2f}` | `100.0%` (oracle) |",
        f"| **Setun Golden Integer (`mode=integer`)** | `{int_tps:.2f}` | "
        f"`{int_elapsed:.2f}` | `{peak_rss_mib:.2f}` | `{match_rate * 100.0:.2f}%` |",
        "",
        "## 3. Deterministic Greedy Output Summary (`tests/vectors/ref_tokens.json`)",
        "",
    ]
    for rec in prompt_records:
        md_lines.append(f"- **Prompt {rec['prompt_index']}:** `{rec['prompt_text']}`")
        md_lines.append(f"  - `fp32_new_tokens[:8]`: `{rec['fp32_new_tokens'][:8]}`")
        md_lines.append(f"  - `integer_new_tokens[:8]`: `{rec['integer_new_tokens'][:8]}`")
    md_lines.append("")

    baselines_md_out.parent.mkdir(parents=True, exist_ok=True)
    baselines_md_out.write_text("\n".join(md_lines), encoding="utf-8")

    return {
        "repo_id": repo_id,
        "hf_commit": hf_commit,
        "git_commit": git_sha,
        "num_prompts": len(prompts),
        "max_new_tokens": max_new_tokens,
        "fp32_tok_per_s": round(fp32_tps, 4),
        "integer_tok_per_s": round(int_tps, 4),
        "peak_rss_mib": peak_rss_mib,
        "greedy_match_rate": round(match_rate, 4),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run M1 CPU reference baseline & export ref_tokens.")
    sub = p.add_subparsers(dest="cmd", required=True)

    c_loc = sub.add_parser("run-local", help="Run baseline on local .ttape + tokenizer.json")
    c_loc.add_argument("--ttape", type=Path, required=True)
    c_loc.add_argument("--tokenizer", type=Path, required=True)
    c_loc.add_argument("--repo-id", default=PRIMARY_M1_REPO_ID)
    c_loc.add_argument("--hf-commit", default="local")
    c_loc.add_argument("--max-new-tokens", type=int, default=64)
    c_loc.add_argument("--ref-tokens-out", type=Path, default=DEFAULT_REF_TOKENS_OUT)
    c_loc.add_argument("--baselines-md-out", type=Path, default=DEFAULT_BASELINES_MD_OUT)

    c_fetch = sub.add_parser("fetch-and-run", help="Download HF M1, convert to .ttape, & bench")
    c_fetch.add_argument("--repo-id", default=PRIMARY_M1_REPO_ID)
    c_fetch.add_argument("--work-dir", type=Path, default=REPO_ROOT / "build" / "hf_models" / "m1")
    c_fetch.add_argument("--max-new-tokens", type=int, default=64)
    c_fetch.add_argument("--ref-tokens-out", type=Path, default=DEFAULT_REF_TOKENS_OUT)
    c_fetch.add_argument("--baselines-md-out", type=Path, default=DEFAULT_BASELINES_MD_OUT)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "run-local":
        rep = run_m1_baseline(
            ttape_path=args.ttape,
            tokenizer_path=args.tokenizer,
            ref_tokens_out=args.ref_tokens_out,
            baselines_md_out=args.baselines_md_out,
            repo_id=args.repo_id,
            hf_commit=args.hf_commit,
            max_new_tokens=args.max_new_tokens,
        )
        print(json.dumps(rep, indent=2))
        return 0
    if args.cmd == "fetch-and-run":
        hf_sha, files, sha_map = discover_hf_repo_files(args.repo_id)
        hf_dir = args.work_dir / "hf"
        fetch_hf_checkpoint(
            args.repo_id, hf_dir, revision=hf_sha, files=files, expected_sha256=sha_map
        )
        ttape_out = args.work_dir / "m1.ttape"
        if not ttape_out.exists():
            convert_hf_dir_to_ttape(hf_dir, ttape_out, group_size=128, scale_mode="per_tensor")
        rep = run_m1_baseline(
            ttape_path=ttape_out,
            tokenizer_path=hf_dir / "tokenizer.json",
            ref_tokens_out=args.ref_tokens_out,
            baselines_md_out=args.baselines_md_out,
            repo_id=args.repo_id,
            hf_commit=hf_sha,
            max_new_tokens=args.max_new_tokens,
        )
        print(json.dumps(rep, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
