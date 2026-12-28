from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from factor_pipeline.historical_links import LINK_COLUMNS, LINK_METHOD, build_historical_cusip_links


def crsp(**changes):
    return dict(permno=10001, cusip="00123410", from_date="2020-01-01", thru_date="2020-12-31") | changes


def comp(**changes):
    return dict(gvkey="001234", iid="01", cusip="001234100", from_date="2020-01-01", thru_date="2020-12-31") | changes


def match(crsp_rows=None, comp_rows=None, start="2020-01-01", end="2020-12-31"):
    return build_historical_cusip_links(
        pd.DataFrame([crsp()] if crsp_rows is None else crsp_rows),
        pd.DataFrame([comp()] if comp_rows is None else comp_rows), start, end)


def intervals(links):
    return [(r.ticker, r.gvkey, r.link_start_date.date().isoformat(), r.link_end_date.date().isoformat())
            for r in links.itertuples()]


def test_exact_security_cusip_preserves_leading_zero_and_evidence():
    links, audit = match()
    assert list(links.columns) == LINK_COLUMNS
    assert intervals(links) == [("10001", "001234", "2020-01-01", "2020-12-31")]
    row = audit.iloc[0]
    assert row["status"] == "accepted" and row["cusip8"] == "00123410"
    assert row["iid"] == "01" and row["crsp_cusip"] == "00123410" and row["compustat_cusip"] == "001234100"
    assert row["link_method"] == LINK_METHOD
    assert row["crsp_from_date"] == "2020-01-01" and row["compustat_thru_date"] == "2020-12-31"


@pytest.mark.parametrize("bad", [None, "", "123456", "1234567", "00000000", "999999999", "00123410X", 12345678, "0012 410"])
def test_invalid_or_truncated_identifiers_are_audited_not_fabricated(bad):
    links, audit = match([crsp(cusip=bad)])
    assert links.empty
    assert audit["status"].tolist() == ["invalid_cusip"]
    assert audit.attrs["invalid_crsp_cusip_rows"] == 1


def test_invalid_compustat_cusips_do_not_match_each_other_or_crsp():
    links, audit = match(comp_rows=[comp(cusip=None), comp(cusip="0012341")])
    assert links.empty and audit["status"].tolist() == ["unmatched"]
    assert audit.attrs["invalid_compustat_cusip_rows"] == 2


def test_case_and_outer_whitespace_normalize_but_security_class_remains_exact():
    links, audit = match([crsp(cusip=" 00123a10 ")], [comp(cusip="00123A100")])
    assert len(links) == 1 and audit["cusip8"].iloc[0] == "00123A10"
    links, _ = match([crsp(cusip="00123A10")], [comp(cusip="00123A20")])
    assert links.empty


def test_documented_cusip_special_characters_match_exactly():
    links, _ = match([crsp(cusip="0012@#10")], [comp(cusip="0012@#100")])
    assert len(links) == 1


def test_same_cusip_with_nonoverlapping_dates_never_links():
    links, audit = match([crsp(thru_date="2020-06-30")], [comp(from_date="2020-07-01")])
    assert links.empty and audit["status"].tolist() == ["unmatched"]
    assert audit.iloc[0]["link_end_date"] == pd.Timestamp("2020-06-30")


def test_inclusive_one_day_overlap_and_unmatched_partial_history_gaps():
    links, audit = match(comp_rows=[comp(from_date="2020-06-01", thru_date="2020-06-01")])
    assert intervals(links) == [("10001", "001234", "2020-06-01", "2020-06-01")]
    assert audit["status"].tolist() == ["unmatched", "accepted", "unmatched"]
    assert audit.iloc[0]["link_end_date"] == pd.Timestamp("2020-05-31")
    assert audit.iloc[-1]["link_start_date"] == pd.Timestamp("2020-06-02")


def test_reused_identifier_switches_company_only_on_historical_effective_date():
    links, audit = match(comp_rows=[
        comp(thru_date="2020-06-30"), comp(gvkey="005678", from_date="2020-07-01"),
    ])
    assert intervals(links) == [
        ("10001", "001234", "2020-01-01", "2020-06-30"),
        ("10001", "005678", "2020-07-01", "2020-12-31"),
    ]
    assert audit["status"].eq("accepted").all()


def test_cross_company_overlap_quarantines_only_conflicting_dates():
    links, audit = match(comp_rows=[
        comp(thru_date="2020-07-15"), comp(gvkey="005678", from_date="2020-07-01"),
    ])
    assert intervals(links) == [
        ("10001", "001234", "2020-01-01", "2020-06-30"),
        ("10001", "005678", "2020-07-16", "2020-12-31"),
    ]
    rejected = audit.loc[audit["status"].eq("ambiguous_company")]
    assert set(rejected["gvkey"]) == {"001234", "005678"}
    assert rejected["link_start_date"].eq(pd.Timestamp("2020-07-01")).all()
    assert rejected["link_end_date"].eq(pd.Timestamp("2020-07-15")).all()


def test_overlapping_crsp_cusip_histories_cannot_assign_two_companies():
    links, audit = match(
        [crsp(thru_date="2020-08-01"), crsp(cusip="00567810", from_date="2020-08-01")],
        [comp(), comp(cusip="005678100", gvkey="005678")])
    assert intervals(links) == [
        ("10001", "001234", "2020-01-01", "2020-07-31"),
        ("10001", "005678", "2020-08-02", "2020-12-31"),
    ]
    assert audit.loc[audit["status"].eq("ambiguous_company"), "link_start_date"].eq(pd.Timestamp("2020-08-01")).all()


def test_cusip_changes_with_same_company_coalesce_but_keep_issue_evidence():
    links, audit = match(
        [crsp(thru_date="2020-06-30"), crsp(cusip="00123420", from_date="2020-07-01")],
        [comp(thru_date="2020-06-30"), comp(iid="02", cusip="001234200", from_date="2020-07-01")])
    assert intervals(links) == [("10001", "001234", "2020-01-01", "2020-12-31")]
    assert set(audit["iid"]) == {"01", "02"} and set(audit["cusip8"]) == {"00123410", "00123420"}


def test_duplicate_evidence_does_not_duplicate_links_or_bridge_missing_dates():
    old = comp(thru_date="2020-06-30")
    new = comp(from_date="2020-07-02")
    links, audit = match(comp_rows=[old, old.copy(), new])
    assert intervals(links) == [
        ("10001", "001234", "2020-01-01", "2020-06-30"),
        ("10001", "001234", "2020-07-02", "2020-12-31"),
    ]
    gap = audit.loc[audit["status"].eq("unmatched")]
    assert len(gap) == 1 and gap.iloc[0]["link_start_date"] == gap.iloc[0]["link_end_date"] == pd.Timestamp("2020-07-01")
    assert len(audit.loc[audit["status"].eq("accepted")]) == 3


def test_multiple_share_classes_remain_distinct_permnos_for_the_same_company():
    links, audit = match(
        [crsp(), crsp(permno=10002, cusip="00123420")],
        [comp(), comp(iid="02", cusip="001234200")])
    assert links["ticker"].tolist() == ["10001", "10002"]
    assert links["gvkey"].eq("001234").all()
    assert audit.set_index("ticker")["iid"].to_dict() == {"10001": "01", "10002": "02"}


def test_year_2900_sentinel_and_null_bounds_clip_without_date_coercion():
    links, audit = match(
        [crsp(from_date=None, thru_date=None)],
        [comp(from_date=date(1900, 1, 1), thru_date=date(2900, 1, 1))],
        start="2020-04-01", end="2020-09-30")
    assert intervals(links) == [("10001", "001234", "2020-04-01", "2020-09-30")]
    assert audit.iloc[0]["compustat_thru_date"] == "2900-01-01"


@pytest.mark.parametrize("crsp_rows,comp_rows", [([], []), ([crsp()], []), ([], [comp()])])
def test_empty_histories_preserve_output_contract(crsp_rows, comp_rows):
    links, audit = match(crsp_rows, comp_rows)
    assert links.empty and list(links.columns) == LINK_COLUMNS
    assert "status" in audit and "cusip8" in audit


@pytest.mark.parametrize("changes", [
    {"from_date": "not-a-date"}, {"from_date": "2020-07-01", "thru_date": "2020-06-01"},
    {"permno": 10001.5},
])
def test_invalid_intervals_and_security_keys_fail_clearly(changes):
    with pytest.raises(ValueError):
        match([crsp(**changes)])
