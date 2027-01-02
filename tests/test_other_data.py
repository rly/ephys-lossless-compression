import numpy as np
import pytest

from elc import other_data


def test_no_chunk_serves_both_tuning_and_testing():
    """A file pasted under the wrong role would make a published result depend on the data used for tuning."""
    for dataset in other_data.load()[1]:
        seen = {}
        for role, file in other_data.files(dataset):
            key = file.get("url") or file["asset"]
            rows = range(*file["rows"]) if "rows" in file else None
            for other_role, other_rows in seen.get(key, []):
                disjoint = rows and other_rows and (rows.stop <= other_rows.start or other_rows.stop <= rows.start)
                assert other_role != role and disjoint, (dataset["id"], key)
            seen.setdefault(key, []).append((role, rows))


@pytest.mark.parametrize("rows", [None, [4, 20]])
def test_runs_pass_over_fill_and_never_repeat_a_chunk(rows):
    a = np.arange(20 * 6).reshape(20, 6) + 1
    a[8:10] = 0  # row 4 of the grid is fill: both chunks of it are passed over
    out = list(other_data.runs(other_data.in_memory(a), [2, 3], [0.2, 0.3, 0.8], 3, 0, 0.5, rows))
    indices = [index for _, taken, _ in out for index, _ in taken]
    assert len(indices) == len(set(indices)) == 9
    first = rows[0] if rows else 0
    for index, values in (pair for _, taken, _ in out for pair in taken):
        i, j = first + 2 * index[0], 3 * index[1]
        assert (values == a[i:i + 2, j:j + 3]).all() and values.all()


def test_runs_pass_over_chunks_with_a_low_median():
    """Background around a brain would otherwise stand in for tissue."""
    a = np.array([[5, 5, 200], [5, 150, 200], [100, 100, 0]])
    (_, taken, passed), = other_data.runs(other_data.in_memory(a), [1, 3], [0.0], 2, 0, 0.5, min_median=100)
    assert [index for index, _ in taken] == [(1, 0), (2, 0)] and passed == 1


def test_data_that_changed_since_they_were_recorded_are_refused():
    """A file replaced in its archive would otherwise give published results on data that were never listed."""
    row = {k: "1" for k in other_data.COLUMNS}
    other_data.check_record("x", [row], [{**row, "chunks": 1}])
    with pytest.raises(ValueError, match="sha256"):
        other_data.check_record("x", [row], [{**row, "sha256": "2"}])
    with pytest.raises(ValueError, match="2 runs"):
        other_data.check_record("x", [row], [row, row])
