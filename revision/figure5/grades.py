"""Contextual annotations for the primary screening and matched comparison."""
from collections import Counter
from panel_utils import read_csv

GRADES = "ABCDE"
GROUPS = ("Top 50", "Matched 50")


def group_rows(group):
    return [r for r in read_csv("annotations.csv") if r["group"] == group]


def counts(group):
    freq = Counter(r["audit_grade"] for r in group_rows(group))
    return [freq[g] for g in GRADES]


def paired_test():
    from scipy.stats import binomtest
    top, matched = [{r["pair"] for r in group_rows(group) if r["audit_grade"] in "ABC"}
                    for group in GROUPS]
    discordant = len(top ^ matched)
    return binomtest(len(top - matched), discordant, .5).pvalue if discordant else 1.0
