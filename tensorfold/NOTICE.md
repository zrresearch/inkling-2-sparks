# Notice: what this folder is

This folder is Mia AI Lab's Inkling TensorFold recipe,
[MiaAI-Lab/Inkling-2-Small-DGX-Sparks](https://github.com/MiaAI-Lab/Inkling-2-Small-DGX-Sparks) v1.2 at commit
`bea5f8f`, licensed under the Apache License 2.0 (`LICENSE` in this folder), with the following changes by zrresearch.
It serves our EXL3 `mul1` packs of Inkling 2 Small:

- [umzcio/Inkling-2-Small-EXL3-mul1-4.0bpw](https://huggingface.co/umzcio/Inkling-2-Small-EXL3-mul1-4.0bpw) on four
  DGX Sparks (`four-sparks.env`)
- [umzcio/Inkling-2-Small-EXL3-mul1-2.51bpw](https://huggingface.co/umzcio/Inkling-2-Small-EXL3-mul1-2.51bpw) on two
  DGX Sparks (`two-sparks.env`)

## Changes from the recipe at bea5f8f

- **Added `patches/0090-*.patch` to `patches/0128-*.patch`**, our patches on TensorFold. `scripts/prepare.sh` applies
  them after her 0001 to 0089 when it builds the image. The main [README](../README.md#low-bit-builds-on-tensorfold)
  says what they change; the write-up's Table 11 lists each one.
- **Changed `start.sh`**: the container runs as the calling user (`--user`), so files written to mounted folders are
  not owned by root.
- **Changed `scripts/tp4.sh`**: when it ships the image to the workers, it compares layer digests and the patch label,
  not the image ID. Docker's overlay2 store and the containerd image store give the same image different IDs.
- **Added** `four-sparks.env` and `two-sparks.env` (our release settings), `checks/` (our checks, below) and
  `sha256/` (SHA-256 of every file in both Hugging Face repos; check a download with `sha256sum -c`). In both repos
  `README.md` is our model card, not the source model's, and the 2.51-bit pack's `mix-recipe.json` names its two
  source packs without our local paths; every other file is as we built and served it.
- **Left out** her `.github/` folder (funding file and an image).

Everything else, her `README.md` included, is unchanged from her commit. Her README describes her own packs and
settings; for ours, use the two `.env` files.

The release image is `tensorfold-inkling2-small:mul1-0128`: TensorFold `29b5f938` with her patches 0001 to 0089 and
ours 0090 to 0128. The `From:` line in our patch headers was changed to the repository account. The patch bodies are
byte-identical to the ones our release image was built from, but an image built here gets a different `tf.patches`
label from ours (`56a5135073a6`).

## Run

```bash
cd tensorfold
cp four-sparks.env .env        # or two-sparks.env; set the worker hosts, MASTER_ADDR and MODEL_DIR
./scripts/prepare.sh           # builds the image (TensorFold + patches 0001-0128) and ships it to the workers
./start.sh                     # four Sparks load in about 10 minutes
```

## Checks

Run them against the server on rank 0. `MODEL` is the `SERVED_NAME` from the `.env` file.

| Check | What it checks | Run |
|---|---|---|
| `checks/exact_diag.py` | Greedy replies stay the same when each repeat resumes from a different cached prefix, and when identical or distinct prompts run at once | `python3 checks/exact_diag.py --url http://localhost:8893 --model MODEL` (prints `EXACT-DIAG PASS`) |
| `tools/exact.py` (the recipe's) | Replies with drafts equal replies with `"draft": false`, and concurrent replies equal serial ones | `cd tools && API_URL=http://localhost:8893 MODEL=MODEL python3 exact.py` |
| `checks/mixed_grammar.py` | A plain greedy reply next to a structured-output (`json_schema`) request equals the same reply alone | `python3 checks/mixed_grammar.py http://localhost:8893 MODEL` |
| `checks/dr_rows.py` | Log-probability rows with drafts equal the rows without drafts, with a negative control | `python3 checks/dr_rows.py http://localhost:8893 MODEL ids.json` |
| `checks/tp_lp_check.py` | Prompt log-probabilities at the edges of prompt passes against the first-token path | `python3 checks/tp_lp_check.py http://localhost:8893 MODEL ids.json` |
| `checks/nll_tf.py` | Log-likelihood of a fixed text through `prompt_logprobs`, in the format of `../checks/nll.py compare` | `python3 checks/nll_tf.py score out.json text.txt --url http://localhost:8893 --model MODEL` |
| `checks/mul1_bench.py` | Speed: greedy 256-token replies to a prose, a code and a counting prompt at 1 and 4 streams, median of 3, and cold 8K and 32K prompts | `python3 checks/mul1_bench.py --url http://localhost:8893 --model MODEL --streams 1,4` |

`ids.json` holds token IDs of a text under the key `wiki0` (`{"wiki0": [ ... ]}`), at least 4,097 of them.
