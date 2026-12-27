import json
from pathlib import Path
import prepare_dataset as p
OUT=Path("output/clean_data")
train=list(p.read_csv(OUT/"train_dataset.csv")); val=list(p.read_csv(OUT/"validation_dataset.csv")); test=list(p.read_csv(OUT/"test_dataset.csv"))
for row in train+val+test: p.validate_row(row)
def shape(r): return p.key(" ".join(t if tag=="O" else "SLOT" for t,tag in zip(r["Tokens"],r["BIO_Tags"]) if not tag.startswith("I-")))
base=train+val
assert len(test)==4050 and len({p.key(r["Sentence"]) for r in test})==4050
assert not ({p.key(r["Sentence"]) for r in test}&{p.key(r["Sentence"]) for r in base})
assert not ({r["Template_ID"] for r in test}&{r["Template_ID"] for r in base})
assert not ({shape(r) for r in test}&{shape(r) for r in base})
assert not ({p.key(v) for r in test for v in r["Slots"].values()}&{p.key(v) for r in base for v in r["Slots"].values()})
assert all(not r["Parent_ID"] for r in test)
print("PASS: 4,050 test rows; annotation, sentence, template and entity-value independence checks passed.")
