"""Post-hoc scoring sensitivity for frozen BLIP. Read saved generations."""
import re
import pandas as pd
from nested import OUT, compare


def without_articles(answer):
    tokens = re.findall('[a-z0-9]+',answer.lower())
    return ' '.join(token for token in tokens if token not in {'a','an','the'})


if __name__=='__main__':
    rows = pd.read_csv(OUT/'blip_predictions.csv',keep_default_na=False)
    rows['correct'] = (rows.generated.map(without_articles)==rows.answer.map(without_articles)).astype(int)
    compare(rows,['mean'],'blip_article_sensitivity',['seq_logp'])
