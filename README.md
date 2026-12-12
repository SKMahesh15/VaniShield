# VaniShield

VaniShield is a Hinglish/Hindi/English hate-speech detection and toxic-word
filtering project. It fine-tunes a multilingual transformer on labelled
Hinglish data and ships a small inference script that flags hateful words in a
sentence and returns a cleaned version.

## Files

| File | Purpose |
| --- | --- |
| `training.py` | Fine-tunes `Hate-speech-CNERG/indic-abusive-allInOne-MuRIL` for binary hate-speech classification. |
| `AI.py` | Loads the base model and scores a sentence word by word, removing words labelled as hate speech. |

## Requirements

```bash
pip install torch transformers datasets evaluate numpy pandas
```

## Training

`training.py` expects `Hing_labelled_data_cleaned.csv` in the working
directory. That dataset is **not** committed to this repository (it is
git-ignored). The raw `Hing_labelled_data.csv`, the cleaning script, and the
dataset archives live alongside the project.

```bash
python training.py
```

The fine-tuned model and tokenizer are written to
`./vanishield-badwords-finetuned`.

## Inference

```bash
python AI.py
```

Edit the `text` variable in `AI.py` to score your own sentence.

## Sample Input

```python
text = "Tum ek bahut bura aadmi ho, mujhe tumse nafrat hai."
```

## Sample Output

The script prints the overall score, then a score for each word, and finally
returns the text with the flagged words removed. The scores below are
**illustrative** — real values depend on the model and its version.

```text
Original Text Score: 0.9312, Label: Hate Speech
```

> Note: `get_toxic_words` compares each single word against the whole-sentence
> label, so short or neutral words can be flagged out of context. Treat the
> cleaned output as a heuristic, not a guarantee.
