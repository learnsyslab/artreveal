## Automatic Part Mask (VLM + SAM3)

The top-level cli tool basically call this script, before you run it make sure you login to your favorite code agent via:

```bash
claude auth login
# or
codex login
```

or simply pass your api key.

```bash
python examples/real/auto_masks.py --image photo.jpg --out <photo dir> [--vlm claude-cli|anthropic|codex] [--model M]
# writes <photo dir>/masks_auto/pair_rest/cond.npz (the input of `inference generate`) and masks_auto/overview.png
```

A vision-language model names the object, its parts and the clutter, SAM3 segments these phrases, three answers of the
model label every instance by majority vote, and RMBG-2.0 cuts out the object. Part ids: 0 the body, 1..K the parts
from left to right. Every stage is cached in `<photo dir>/masks_auto/` (`--redo describe,sam3,pick` recomputes it).

| `--vlm` | needs | default model |
|---|---|---|
| `claude-cli` (default) | the Claude Code CLI, logged in once (`claude`) | `opus` |
| `anthropic` | the Anthropic Python SDK (`pip install anthropic`) and `ANTHROPIC_API_KEY` | `claude-opus-5-5` |
| `codex` | the Codex CLI, logged in once (`codex login`) | the CLI's default |

SAM3 ([`facebook/sam3`](https://huggingface.co/facebook/sam3)) and RMBG-2.0 ([`briaai/RMBG-2.0`](https://huggingface.co/briaai/RMBG-2.0)) are gated on Hugging Face: request access once and log in
with `hf auth login`.