# Reproducing the open-weight full-test evaluation

This is the minimal reproduction path for the completed audit:
**3 open-weight models x 7 complete test sets = 21 runs**.

## Fixed scope

Base repository revision: `Aatlantise/canto-nlu@5c42cb1`.

Models:

- `Qwen/Qwen2.5-7B-Instruct`
- `google/gemma-3-12b-it`
- `meta-llama/Llama-3.1-8B-Instruct`

The evaluator supports two execution backends: direct in-process Hugging Face
inference (`local`) and a locally hosted OpenAI-compatible HTTP server
(`openai-compatible`). In both cases the open-weight checkpoints run on the
user's own hardware; no external inference provider is required. Invalid
structured outputs are retained and counted as incorrect.

| Task | Input | Expected rows | Output stem |
|---|---|---:|---|
| NLI | `data/nli/full_test.jsonl` | 13,202 | `nli` |
| Sentiment | `data/sentiment/test.jsonl` | 999 | `sentiment` |
| LID | `data/ld/lid_test.jsonl` | 6,000 | `ld` |
| POS | `data/pos/pos_test.jsonl` | 101 | `pos` |
| DEPS | `data/deps/deps_test.jsonl` | 101 | `deps` |
| WSD | `data/wsd/test.jsonl` | 1,646 | `wsd` |
| LAJ | `data/laj/laj_dataset.jsonl` | 2,804 | `laj_prompted_full` |

The LAJ run here is prompted classification over all 2,804 single-sentence
examples. It is intentionally separate from the pairwise surprisal formulation.

## Prompt design

The English prompts were derived from each benchmark task's label definitions and
output schema, not tuned against model predictions. One fixed prompt per task is
used unchanged for Qwen, Gemma, and Llama. The evaluation is zero-shot: no test
example or model-specific demonstration appears in a prompt. Greedy decoding
removes sampling variation, and no model-specific post-processing correction is
applied.

| Task | Prompt decision |
|---|---|
| NLI | Defines binary `entailment` and `not_entailment`; contradiction, irrelevance, and insufficient information map to the benchmark's single non-entailment class. |
| Sentiment | Defines the dataset labels `smile`, `ok`, and `cry` as positive, neutral/mixed, and negative. |
| LID | Uses `cantonese`, `mandarin`, and `other`; it explicitly says that simplified/traditional characters are not the criterion, following the grammar-derived dataset definition. |
| LAJ | Asks whether one Hong Kong Cantonese sentence is natural and acceptable, returning `acceptable` or `unacceptable`. |
| WSD | Defines `similar` as the same target-word sense across two sentences and `not_similar` as different senses. |
| POS | Supplies pre-segmented tokens and the closed Universal Dependencies UPOS inventory; output must be a same-length JSON array. |
| DEPS | Supplies pre-segmented tokens, defines 1-based heads and head `0` as root, and lists the dependency-relation inventory present in the dataset; output must match the documented JSON schema. |

All task instructions and output-field names are written in English; the original
Cantonese benchmark inputs are inserted without translation. Classification
parsing accepts an exact allowed label or a response containing one unambiguous
allowed label. POS/DEPS parsing is intentionally strict: malformed JSON, unknown
labels, and sequence-length mismatches are recorded as invalid and counted as
incorrect.

## 1. Create the client environment

The dependency file records the packages needed for direct Transformers
inference. The API client uses only the Python standard library.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-open-weight.txt
hf auth login
```

Gemma and Llama require accepted Hugging Face licenses. Confirm that the account
which starts the model server can download both gated checkpoints.

## 2. Export the full NLI test

```bash
python data/nli/export_full_test.py
```

This creates ignored local files `data/nli/full_test.jsonl` and
`data/nli/full_test.metadata.json`. The metadata records the source fingerprint,
row counts, label counts, and SHA-256. Do not substitute the 100-row
`sample_nli.jsonl` file.

## 3. Choose an inference backend

### Option A: locally hosted API

This is an API-based evaluation, but not a third-party or cloud inference API.
The checkpoint is loaded by a server on the local machine or Slurm GPU node, and
`evaluate_llm.py` sends prompts to that server over HTTP. The dataset, prompts,
model weights, and outputs remain on the user's system.

For example, vLLM exposes an OpenAI-compatible Chat Completions endpoint:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 \
  --port 8000 \
  --dtype auto \
  --generation-config vllm
```

Run the server in a GPU allocation and keep it running while the evaluator is
active. Authentication is optional for a loopback-only endpoint. If the server
uses an API key, set it in the client environment instead of putting it on the
command line:

```bash
export OPENAI_API_KEY='<local-server-key>'
```

Quantization, dtype, model revision, chat template, and vLLM version are
server-side settings. They are not controlled by `evaluate_llm.py`. For a final
reproducible run, record them in a JSON file, for example:

```json
{
  "implementation": "vllm",
  "version": "<installed-vllm-version>",
  "model_revision": "<commit-or-tag>",
  "quantization": "<server-quantization-setting>",
  "compute_dtype": "<server-dtype>",
  "launch_command": "vllm serve ..."
}
```

Then pass that file with `--api-server-metadata`. Its contents and SHA-256 are
copied into the run metadata. Credentials must not be included in this file.

The server should be bound to `127.0.0.1` unless remote access is genuinely
needed. If the evaluator and server run on different nodes, use the cluster's
private address and its required access controls; do not expose an unauthenticated
endpoint to the public internet.

### Option B: direct Transformers inference

The original path remains available for environments where running a separate
server is inconvenient. With the default `--backend local`, the evaluator loads
the checkpoint directly. `--load-in-4bit` selects 4-bit NF4 double quantization
for this backend only.

## 4. Run the evaluations

`evaluate_llm.py` is the only evaluation entry point. Run it once for each model
and task combination in the scope tables above. For example:

```bash
# Qwen NLI through a locally hosted OpenAI-compatible API
python evaluate_llm.py \
  --task nli \
  --model Qwen/Qwen2.5-7B-Instruct \
  --backend openai-compatible \
  --api-base-url http://127.0.0.1:8000/v1 \
  --api-server-metadata qwen-server.json \
  --data data/nli/full_test.jsonl \
  --expected-samples 13202 \
  --output results/open_weight_full/qwen2.5-7b/nli.jsonl \
  --resume

# Gemma full prompted LAJ using direct Transformers inference
python evaluate_llm.py \
  --task laj \
  --model google/gemma-3-12b-it \
  --data data/laj/laj_dataset.jsonl \
  --expected-samples 2804 \
  --output results/open_weight_full/gemma-3-12b/laj_prompted_full.jsonl \
  --load-in-4bit \
  --resume
```

Use the same command template for the other model IDs, task inputs, expected row
counts, and output stems listed above. The commands are scheduler-independent;
users may submit them through their own cluster or process manager.

For the API backend, `--model` records the intended checkpoint. If the server
exposes it under a different name, pass that request name separately with
`--api-model`. `--api-base-url` may be either the `/v1` base URL or the complete
`/v1/chat/completions` URL. The evaluator uses greedy requests
(`temperature=0`), sends the configured seed and token limit, retries transient
HTTP failures, and never writes the API key to an artifact.

The generated artifacts are:

```text
results/open_weight_full/<model-key>/<output-stem>.jsonl
results/open_weight_full/<model-key>/<output-stem>.run.json
results/open_weight_full/<model-key>/<output-stem>.summary.json
```

## 5. Resume interrupted runs

Rerun the same command with `--resume`. The evaluator validates the saved model,
task, input hash, expected sample count, and inference settings before skipping
completed IDs.

Do not reuse an output file after changing its model, dataset, prompt, or
backend or inference settings. Changing the server configuration requires a new
output file and updated server metadata.

## 6. Check completion

Completeness checks are built into `evaluate_llm.py`. `--expected-samples` rejects
a partial input before model loading. Prediction IDs must be unique, resume data
must match the current gold labels, and the completed summary records `samples`,
`expected_samples`, `data_sha256`, parsing status, metrics, and run configuration.
For a successful full run, `samples` equals the expected row count in the table.

Predictions, summaries, run metadata, logs, caches, model weights, and credentials
are generated artifacts and are not committed to Git.
