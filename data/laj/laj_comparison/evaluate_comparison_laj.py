import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer
from tqdm import tqdm

parser = argparse.ArgumentParser(
    description="Evaluate a (masked-LM) checkpoint on the comparison LAJ task, "
                 "BLiMP-style: for each sentence pair, predict the sentence with the "
                 "higher length-normalized (mean per-token) pseudo-log-likelihood as more acceptable."
)
parser.add_argument("model_dir", help="HF hub model name or local checkpoint directory to evaluate", default="./models/yue-monolingual")
parser.add_argument("--max_length", type=int, default=128, help="Max tokens per sentence (truncated beyond this)")
parser.add_argument("--data", default="data/laj/laj_comparison/comparison_test.jsonl")
parser.add_argument("--out", help="Optional JSONL of per-pair scores (for bootstrap CIs and paired tests)")
parser.add_argument("--length_controlled", action="store_true",
                    help="Also report accuracy on the length-controlled subset, where always picking the "
                         "longer sentence scores 50%% (see data/laj/readme.md). Pairs are matched by id, "
                         "so the full set is scored once.")
parser.add_argument("--length_controlled_data",
                    default=str(Path(__file__).resolve().parent / "comparison_test_length_controlled.jsonl"),
                    help="The length-controlled subset (built by build_length_controlled.py)")
args = parser.parse_args()

model_path = args.model_dir

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model, loading_info = AutoModelForMaskedLM.from_pretrained(model_path, output_loading_info=True)
# PLL scoring is meaningless with a randomly initialized MLM head, e.g. for a checkpoint saved
# from AutoModel or published encoder-only. Fail loudly instead of reporting chance-level scores.
if loading_info["missing_keys"]:
    raise ValueError(f"{model_path} has no pre-trained MLM head; these weights would be randomly "
                     f"initialized: {loading_info['missing_keys']}")
model = model.to(device)
model.eval()
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

pairs = []
with open(args.data, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            pairs.append(json.loads(line))

controlled_ids = None
if args.length_controlled:
    with open(args.length_controlled_data, "r", encoding="utf-8") as f:
        controlled = [json.loads(line) for line in f if line.strip()]
    by_id = {p["id"]: p for p in pairs}
    # The subset must be rows of the evaluated file, not of an older or rebuilt version of it
    mismatched = [c["id"] for c in controlled if by_id.get(c["id"]) != c]
    if mismatched:
        raise ValueError(f"{len(mismatched)} pairs of {args.length_controlled_data} are not in {args.data} "
                         f"(e.g. id {mismatched[0]}); rebuild it with build_length_controlled.py")
    controlled_ids = {c["id"] for c in controlled}


@torch.no_grad()
def pseudo_log_likelihood(sentence):
    """Return (sum, count) of log P(token | context) over every non-special token in
    the sentence, each computed by masking that one token and reading off the model's
    log-prob for the true token at that position."""
    encoding = tokenizer(sentence, truncation=True, max_length=args.max_length, return_tensors="pt")
    input_ids = encoding["input_ids"][0]
    attention_mask = encoding["attention_mask"][0]

    special_tokens_mask = tokenizer.get_special_tokens_mask(input_ids.tolist(), already_has_special_tokens=True)
    maskable_positions = [i for i, is_special in enumerate(special_tokens_mask) if not is_special]
    if not maskable_positions:
        return 0.0, 0

    num_positions = len(maskable_positions)
    batch_input_ids = input_ids.unsqueeze(0).repeat(num_positions, 1).to(device)
    batch_attention_mask = attention_mask.unsqueeze(0).repeat(num_positions, 1).to(device)
    target_ids = input_ids[maskable_positions].to(device)

    row_idx = torch.arange(num_positions)
    pos_idx = torch.tensor(maskable_positions)
    batch_input_ids[row_idx, pos_idx] = tokenizer.mask_token_id

    logits = model(input_ids=batch_input_ids, attention_mask=batch_attention_mask).logits
    log_probs = torch.log_softmax(logits, dim=-1)
    token_log_probs = log_probs[row_idx, pos_idx, target_ids]

    return token_log_probs.sum().item(), num_positions


def mean_pll(pll, num_tokens):
    return pll / num_tokens if num_tokens else 0.0


# Mean per-token PLL rather than summed: summed PLL penalizes every extra token, so it
# favors the shorter sentence, and token counts differ by tokenizer.
correct = 0
total = 0
records = []

for pair in tqdm(pairs, desc="Scoring comparison pairs"):
    pll1, n1 = pseudo_log_likelihood(pair["sentence1"])
    pll2, n2 = pseudo_log_likelihood(pair["sentence2"])
    prediction = 1 if mean_pll(pll1, n1) >= mean_pll(pll2, n2) else 2

    total += 1
    correct += prediction == pair["label"]
    records.append({
        "id": pair["id"], "source_id": pair["source_id"], "label": pair["label"],
        "chars1": len(pair["sentence1"]), "chars2": len(pair["sentence2"]),
        "pll1": pll1, "tokens1": n1, "pll2": pll2, "tokens2": n2,
        "pred": prediction,
        **({"length_controlled": pair["id"] in controlled_ids} if controlled_ids is not None else {}),
    })

if args.out:
    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)

print(f"Comparison pairs: {total}")
print(f"Final comparison LAJ Accuracy (mean per-token PLL): {correct / total if total else 0.0}")


def pick_longer_accuracy(rs):
    """Length baseline: pick the longer sentence (by characters); a tie counts as a coin flip."""
    def score(r):
        longer = 1 if r["chars1"] > r["chars2"] else 2 if r["chars2"] > r["chars1"] else None
        return 0.5 if longer is None else float(longer == r["label"])
    return sum(map(score, rs)) / len(rs) if rs else 0.0


print(f"Length baseline (pick the longer sentence): {pick_longer_accuracy(records)}")
if controlled_ids is not None:
    sub = [r for r in records if r["length_controlled"]]
    n = len(sub)
    print(f"Length-controlled pairs: {n}")
    print(f"Length-controlled LAJ Accuracy (mean per-token PLL): {sum(r['pred'] == r['label'] for r in sub) / n}")
    print(f"Length-controlled length baseline (pick the longer sentence): {pick_longer_accuracy(sub)}")
