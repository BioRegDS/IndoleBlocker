"""Verify paired annotations and selected examples."""
from grades import GROUPS, counts, group_rows, paired_test
from Figure5C import EXAMPLES


def main():
    groups = [group_rows(g) for g in GROUPS]
    assert len({r["pubchem_cid"] for rows in groups for r in rows}) == 100
    for rows in groups:
        assert len(rows) == 50
        assert {int(r["pair"]) for r in rows} == set(range(1, 51))
    assert all(float(r["mean_rank"]) <= 50 for r in groups[0])
    assert all(float(r["mean_rank"]) > 2454/2 for r in groups[1])
    assert [counts(g) for g in GROUPS] == [[1, 1, 17, 3, 28], [2, 0, 18, 1, 29]]
    a, b = [{r["pair"] for r in rows if r["audit_grade"] in "ABC"} for rows in groups]
    assert (len(a-b), len(b-a)) == (14, 15) and paired_test() == 1
    assert [sum(r["target_matched"] == "True" for r in rows) for rows in groups] == [0, 2]
    top = {r["pubchem_cid"]: r for r in groups[0]}
    for (cid, note), grade, rank in zip(EXAMPLES, "ABC", [2, 28, 4.5]):
        row = top[cid]
        assert row["audit_grade"] == grade and float(row["mean_rank"]) == rank
        assert row["sources"].split(" | ")[0] in note
    print("Verified all 50 pairs, grade counts, paired test and representative compounds.")


if __name__ == "__main__":
    main()
