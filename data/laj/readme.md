# Linguistic acceptability judgment

This is the linguistic acceptability judgment (LAJ) subset of CantoNLU,
adapted from the Cantonese subset of SiniticMTError
([Liu et al. 2026](https://aclanthology.org/2026.lrec-1.683/)),
a dataset of machine translation error annotations.

## Dataset info
The dataset consists of 1402 comparison examples (which sentence is more acceptable?)
or 2804 single-sentence examples (is this sentence acceptable or not?).
The label space is as follows:
* `0`: not acceptable
* `1`: acceptable

## Requirements
Requires a [cantonese.jsonl](https://github.com/hannliu/SiniticMTError/blob/main/cantonese.jsonl) file.
Download the file, place it in this directory and run `build_laj.sh`.

## Artifacts
* An intermediate full-dataset file `laj_dataset.jsonl`
* Test and train splits and a human annotation sample for CoLA-style ([Warstadt et al. 2019](https://aclanthology.org/Q19-1040/)) fine-tuned evaluation in `lab_finetune`
* Test split for BLiMP-style and a human annotation sample for BLiMP-style ([Warstadt et al. 2020](https://aclanthology.org/2020.tacl-1.25/)) comparison evaluation in `laj_comparison`
* A length-controlled subset of the comparison test split, `laj_comparison/comparison_test_length_controlled.jsonl` (435 of 1237 pairs), built by `build_length_controlled.py`

## Length-controlled subset
In most comparison pairs the acceptable (reference) sentence is longer than the unacceptable (MT) one,
so always picking the longer sentence scores 82.2% on the full test split.
The length-controlled subset keeps, for each absolute character-length difference, equally many pairs
where the reference is the longer sentence as pairs where it is the shorter one
(exact match for differences up to 9 characters, bins of 10-14, 15-19, 20-29 and 30+ beyond that),
plus all 45 equal-length pairs.
Picking the longer sentence scores 50.0% on it, at any threshold on the length difference.
To report accuracy on it alongside the full test split (one scoring pass), run
`python data/laj/laj_comparison/evaluate_comparison_laj.py <model_dir> --length_controlled`.
