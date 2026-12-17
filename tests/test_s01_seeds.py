import pytest
from ddz_data.seeds import SeedManifest, BLOCK, MAX_RUN, LEGACY

def test_disjoint_partitions_and_runs():
    ranges = []
    for run in (0, 2026, 2027, MAX_RUN):
        m = SeedManifest(run)
        for split in ("train", "development", "holdout"):
            start = m.start(split, count=BLOCK)
            end = m.start(split, BLOCK-1)
            assert 2**52 <= start <= end < 2**53
            ranges.append((start, end))
    ranges.sort()
    assert all(a[1] < b[0] for a,b in zip(ranges,ranges[1:]))
    assert SeedManifest(2026).start("train", 100) == SeedManifest(2026).start("train") + 100

def test_invalid_and_legacy():
    m = SeedManifest(42)
    with pytest.raises(ValueError):
        m.start("train", BLOCK)
    with pytest.raises(ValueError):
        SeedManifest(MAX_RUN+1)
    assert SeedManifest(42, LEGACY).start("train", 3) == 100045
    with pytest.raises(ValueError):
        SeedManifest(42, LEGACY).start("holdout")
