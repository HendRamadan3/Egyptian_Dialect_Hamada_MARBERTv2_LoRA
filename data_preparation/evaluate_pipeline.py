"""Evaluate Hamada -> Hend on a reproducible validation sample only."""
import argparse, json, random
from pathlib import Path
import pandas as pd
from ner_model import NERModel
from slot_filling import fill_slots


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='output/normalized/validation_dataset.csv')
    parser.add_argument('--sample-size', type=int, default=500)
    parser.add_argument('--seed', type=int, default=20261226)
    parser.add_argument('--reference-date', default='2026-12-26')
    args = parser.parse_args()
    frame = pd.read_csv(args.data).fillna('')
    if 'test_dataset.csv' in Path(args.data).name:
        raise ValueError('This evaluation script is intentionally restricted to validation data.')
    sample = frame.sample(n=min(args.sample_size, len(frame)), random_state=args.seed)
    model = NERModel()
    matched = total = fully_correct_rows = 0
    for row in sample.to_dict('records'):
        entities = model.predict_entities(row['Sentence'])['entities']
        result = fill_slots(row['Sentence'], row['Intent'], entities, row.get('Domain'),
                            reference_date=args.reference_date)
        gold = json.loads(row['Slots']) if str(row['Slots']).strip().startswith('{') else {}
        row_ok = True
        for key, value in gold.items():
            ok = str(result['raw_slots'].get(key, '')) == str(value)
            matched += int(ok); total += 1; row_ok &= ok
        fully_correct_rows += int(row_ok)
    print(json.dumps({
        'evaluation': 'Hamada predicted entities -> Hend slots',
        'split': 'validation', 'sample_rows': len(sample),
        'seed': args.seed, 'matched_slot_values': matched,
        'gold_slot_values': total,
        'slot_value_accuracy': round(matched / total, 4) if total else None,
        'all_slots_correct_rows': fully_correct_rows,
        'warning': 'Sampled validation diagnostic; not a final test score.'
    }, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
