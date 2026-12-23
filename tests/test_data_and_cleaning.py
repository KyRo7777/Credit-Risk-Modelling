import hashlib
import credit_risk as cr


def test_data_file_hash_matches_recorded():
    line = (cr.ROOT / "data" / "SHA256SUMS").read_text().split()
    assert hashlib.sha256(cr.DATA.read_bytes()).hexdigest() == line[0]


def test_raw_shape():
    raw = cr.load_raw()
    assert raw.shape == (32581, 12)


def test_cleaning_counts_match_guide():
    df, log = cr.clean(cr.load_raw())
    assert log["duplicates_removed"] == 165 and log["impossible_removed"] == 7 and len(df) == 32409


def test_clean_frame_has_no_duplicates_or_impossible_values():
    df, _ = cr.clean(cr.load_raw())
    assert not df.duplicated().any()
    assert df.person_age.max() <= 100 and df.person_emp_length.max() <= 60


def test_default_rate_after_cleaning():
    df, _ = cr.clean(cr.load_raw())
    assert round(100 * df.loan_status.mean(), 1) == 21.9
