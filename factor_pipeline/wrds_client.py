from __future__ import annotations

"""CRSP CIZ market data and historically linked Compustat fundamentals over WRDS.

The public ``ticker`` key is the permanent CRSP PERMNO rendered as a string;
exchange symbols are display metadata. CIZ is the current CRSP format (legacy
SIZ stops in December 2024). Prices use DlyCumFacPr and volume DlyCumFacShr.
DlyVol is shares; DlyShrOut and DlyCap are thousands; FUNDQ amounts are millions.

Official schema and methodology references:
https://wrds-www.wharton.upenn.edu/documents/2084/Webinar.pdf
https://www.crsp.org/wp-content/uploads/guides/CRSP_US_Stock_%26_Indexes_Database_Guide_Flat_File_Format_2.0.pdf
https://wrds-www.wharton.upenn.edu/pages/wrds-research/macros/wrds-macros-market-book-ratios/

FUNDQ is current standardized history and may contain restatements. RDQ
availability prevents date lookahead, but is not a vintage/as-reported database.
"""

import hashlib
import importlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import pandas as pd

SOURCE = "crsp_wrds"
NASDAQ_EXCHANGE_CODE = "Q"


def _connection_failure_message(exc: Exception, connect_timeout: int) -> str:
    """Classify known failures without exposing the DBAPI's raw diagnostic.

    SQLAlchemy often wraps a DBAPI exception in ``orig``. Those diagnostics can
    contain usernames, passwords, connection URLs, or local credential paths,
    so only fixed, allowlisted messages may reach the user.
    """
    original = getattr(exc, "orig", None)
    cause = original if isinstance(original, Exception) else exc
    diagnostic = str(cause).casefold()
    sqlstate = getattr(cause, "sqlstate", None) or getattr(cause, "pgcode", None)

    if isinstance(cause, ImportError):
        return "Cannot connect to WRDS [dependency]: install requirements.txt in the Python environment running this command."
    if any(value in diagnostic for value in ("no password supplied", "no password was supplied", "password is required")):
        return ("Cannot connect to WRDS [missing_password]: libpq received no password. "
                "Configure a matching .pgpass/PGPASSFILE entry for the configured WRDS username; "
                "on Unix the password file must have mode 600.")
    if "pam authentication failed" in diagnostic or "duo authentication failed" in diagnostic:
        return ("Cannot connect to WRDS [authentication_failed]: WRDS rejected PAM/MFA authentication. "
                "This can involve credentials, Duo approval, or account restrictions. Check account status and the saved WRDS password; "
                "approve the Duo Mobile push while the connection is pending.")
    if "password authentication failed" in diagnostic or sqlstate == "28P01":
        return ("Cannot connect to WRDS [authentication_failed]: WRDS rejected password authentication. "
                "Verify the configured WRDS username and saved password.")
    if sqlstate == "28000" or "authentication failed" in diagnostic:
        return ("Cannot connect to WRDS [authentication_failed]: WRDS rejected authentication. "
                "Check the account credentials and Duo Mobile push approval; the precise cause was not reported.")
    if any(value in diagnostic for value in ("timeout", "timed out", "time out")) or isinstance(cause, TimeoutError):
        return (f"Cannot connect to WRDS [timeout]: the connection timed out (configured wait: {connect_timeout}s). "
                "Check network access and approve the Duo Mobile push while connecting; "
                "increase connect_timeout if approval needs more time.")
    if any(value in diagnostic for value in ("could not translate host name", "name or service not known",
                                             "temporary failure in name resolution", "nodename nor servname")):
        return "Cannot connect to WRDS [dns]: the WRDS hostname could not be resolved. Check DNS and network access."
    if any(value in diagnostic for value in ("connection refused", "network is unreachable", "no route to host",
                                             "could not connect to server", "server closed the connection")):
        return ("Cannot connect to WRDS [network]: the database connection could not be established. "
                "Check access to wrds-pgdata.wharton.upenn.edu:9737 and firewall/VPN settings.")
    if any(value in diagnostic for value in ("ssl", "tls", "certificate")):
        return "Cannot connect to WRDS [configuration]: the secure database connection failed. Check PostgreSQL SSL configuration."
    if isinstance(cause, (TypeError, ValueError, AttributeError)) or sqlstate == "3D000":
        return "Cannot connect to WRDS [configuration]: the database client configuration is invalid. Check the Python environment and WRDS settings."
    # Use only known exception class names; an arbitrary custom class could have
    # a sensitive name. No raw message, SQL, or connection URL is propagated.
    known_types = {"OperationalError", "InterfaceError", "ProgrammingError", "ArgumentError",
                   "NoSuchModuleError", "RuntimeError", "OSError"}
    error_type = type(cause).__name__
    label = error_type if error_type in known_types else "unclassified error"
    return f"Cannot connect to WRDS [connection_failed]: {label}. Check WRDS connectivity and client configuration."


class WRDSClient:
    """Lazy WRDS connection using the standard WRDS/.pgpass authentication.

    Caches are isolated from old providers and keyed by SQL and parameters.
    A connection may be injected for deterministic offline verification.
    """

    def __init__(self, wrds_username: str | None = None, cache_dir: Path | str | None = None,
                 use_cache: bool = True, *, connection: Any = None, connect_timeout: int = 60,
                 refresh_cache: bool = False, fundamentals_link_method: str = "historical_cusip") -> None:
        if isinstance(connect_timeout, bool) or not isinstance(connect_timeout, int) or connect_timeout < 1:
            raise ValueError("connect_timeout must be an integer of at least 1 second")
        self.wrds_username = wrds_username or os.getenv("WRDS_USERNAME")
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.use_cache = use_cache
        self.refresh_cache = refresh_cache
        if fundamentals_link_method not in {"ccm", "historical_cusip"}:
            raise ValueError("fundamentals_link_method must be ccm or historical_cusip")
        self.fundamentals_link_method = fundamentals_link_method
        self.link_audit: dict[str, Any] = {}
        self.connect_timeout = connect_timeout
        self._connection = connection
        self._schemas: dict[str, set[str]] = {}

    def _connect(self) -> Any:
        if self._connection is None:
            if not self.wrds_username:
                raise RuntimeError("WRDS_USERNAME is required for noninteractive WRDS access; configure it and .pgpass authentication.")
            try:
                wrds = importlib.import_module("wrds")
            except ImportError:
                raise RuntimeError("WRDS dependency is missing; install requirements.txt (wrds).") from None
            try:
                # WRDS.connect() falls back to interactive credential prompts.
                # Attach a standard SQLAlchemy connection instead, leaving libpq
                # to resolve .pgpass and keeping batch jobs noninteractive.
                from sqlalchemy import URL, create_engine

                connection = wrds.Connection(autoconnect=False, wrds_username=self.wrds_username)
                connection.engine = create_engine(
                    URL.create("postgresql+psycopg2", username=self.wrds_username,
                               host="wrds-pgdata.wharton.upenn.edu", port=9737,
                               database="wrds"),
                    isolation_level="AUTOCOMMIT",
                    connect_args={"sslmode": "require", "connect_timeout": self.connect_timeout},
                )
                try:
                    connection.connection = connection.engine.connect()
                except Exception:
                    connection.engine.dispose()
                    raise
                self._connection = connection
            except Exception as exc:
                raise RuntimeError(_connection_failure_message(exc, self.connect_timeout)) from None
        return self._connection

    def _cache_path(self, sql: str, params: dict[str, Any]) -> Path | None:
        if self.cache_dir is None or not self.use_cache:
            return None
        payload = json.dumps({"version": 1, "source": SOURCE, "sql": sql, "params": params},
                             sort_keys=True, default=str, separators=(",", ":"))
        digest = hashlib.sha256(payload.encode()).hexdigest()
        return self.cache_dir / "crsp_wrds_v1" / digest[:2] / f"{digest}.parquet"

    def query(self, sql: str, params: dict[str, Any] | None = None) -> pd.DataFrame:
        params = dict(params or {})
        path = self._cache_path(sql, params)
        if path is not None and path.exists() and not self.refresh_cache:
            return pd.read_parquet(path)
        connection = self._connect()
        try:
            frame = connection.raw_sql(sql, params=params)
        except Exception:
            # Database exceptions may contain connection credentials: do not echo them.
            raise RuntimeError("WRDS CRSP/CCM/Compustat query failed. Verify subscription/table access and schema; no alternate provider will be used.") from None
        if not isinstance(frame, pd.DataFrame):
            raise RuntimeError("WRDS returned an invalid result instead of a dataframe.")
        frame.columns = [str(c).lower() for c in frame.columns]
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, suffix=".parquet", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                frame.to_parquet(tmp_path, index=False)
                tmp_path.replace(path)
            finally:
                tmp_path.unlink(missing_ok=True)
        return frame

    def columns(self, table: str) -> set[str]:
        if table not in self._schemas:
            # pg_attribute resolves comp aliases/views as well as ordinary tables.
            schema = self.query("""SELECT a.attname AS column_name
                FROM pg_catalog.pg_attribute a
                WHERE a.attrelid = to_regclass(%(table)s)
                  AND a.attnum > 0 AND NOT a.attisdropped""", {"table": table})
            self._schemas[table] = set(schema.get("column_name", pd.Series(dtype=str)).astype(str).str.lower())
        if not self._schemas[table]:
            raise RuntimeError(f"Required WRDS table {table} is unavailable; verify CRSP/CCM/Compustat subscription access.")
        return self._schemas[table]

    def require_columns(self, table: str, required: set[str]) -> set[str]:
        columns = self.columns(table)
        missing = required - columns
        if missing:
            raise RuntimeError(f"WRDS {table} is missing required columns: {', '.join(sorted(missing))}.")
        return columns

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self) -> WRDSClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def _dates(start: Any, end: Any) -> tuple[pd.Timestamp, pd.Timestamp]:
    first, last = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    if pd.isna(first) or pd.isna(last) or first > last:
        raise ValueError("start and end must be valid dates with start <= end")
    return first, last


def _identifiers(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "permno" not in out:
        raise RuntimeError("CRSP result has missing PERMNO identifiers.")
    permno = pd.to_numeric(out["permno"], errors="coerce")
    if permno.isna().any() or not (np.isfinite(permno) & permno.gt(0) & permno.eq(np.floor(permno))).all():
        raise RuntimeError("CRSP result has missing or malformed PERMNO identifiers.")
    out["permno"] = permno.astype("int64")
    out["ticker"] = out["permno"].astype(str)
    return out


def _members(membership: pd.DataFrame) -> pd.DataFrame:
    if membership.empty:
        return pd.DataFrame(columns=["ticker", "permno", "symbol"])
    out = _identifiers(membership)
    if "from_date" in out:
        out = out.sort_values("from_date")
    return out.drop_duplicates("permno", keep="last")


def download_nasdaq_membership(client: WRDSClient, start: Any, end: Any) -> pd.DataFrame:
    """Historical NASDAQ security intervals, including inactive/delisted issues.

    CIZ security information intervals are inclusive. Only historical primary
    exchange is filtered: no current-status, common-stock, or survivor filter
    changes the existing all-NASDAQ universe policy.
    """
    first, last = _dates(start, end)
    client.require_columns("crsp.stksecurityinfohist", {"permno", "ticker", "primaryexch", "secinfostartdt", "secinfoenddt"})
    raw = client.query("""SELECT h.permno, h.ticker AS symbol,
            h.secinfostartdt AS from_date, h.secinfoenddt AS thru_date
        FROM crsp.stksecurityinfohist h
        WHERE h.primaryexch = %(exchange)s
          AND h.secinfostartdt <= %(end)s
          AND (h.secinfoenddt IS NULL OR h.secinfoenddt >= %(start)s)
        ORDER BY h.permno, h.secinfostartdt""",
        {"exchange": NASDAQ_EXCHANGE_CODE, "start": first.date().isoformat(), "end": last.date().isoformat()})
    if raw.empty:
        raise RuntimeError("No historical NASDAQ membership returned by CRSP WRDS for the requested interval.")
    out = _identifiers(raw)
    for column in ("from_date", "thru_date"):
        out[column] = pd.to_datetime(out[column], errors="coerce").dt.normalize()
    if out["from_date"].isna().any():
        raise RuntimeError("CRSP NASDAQ history contains missing effective dates.")
    if (out["thru_date"].notna() & (out["thru_date"] < out["from_date"])).any():
        raise RuntimeError("CRSP NASDAQ history contains an inverted membership interval.")
    out["source"] = SOURCE
    return out.drop_duplicates().sort_values(["ticker", "from_date"]).reset_index(drop=True)


def download_security_metadata(client: WRDSClient, membership: pd.DataFrame) -> pd.DataFrame:
    """Use actual CRSP delisting events, never an exchange exit or missing bars.

    DelistingDt is the last CRSP exchange price date. The engine's exclusive
    ``delisted_utc`` boundary is the next calendar day, preserving that final
    close. CRSP's delist return values the terminal distribution downstream.
    This event boundary does not establish the distribution's payment date.
    No event means no delisting.
    """
    members = _members(membership)
    if members.empty:
        return pd.DataFrame(columns=["ticker", "permno", "symbol", "delisted_utc", "source"])
    fields = ["permno", "delistingdt", "delactiontype", "delstatustype", "delreasontype", "delret"]
    client.require_columns("crsp.stkdelists", set(fields))
    raw = client.query(f"""SELECT {', '.join(fields)} FROM crsp.stkdelists
        WHERE permno IN %(permnos)s ORDER BY permno, delistingdt""",
        {"permnos": tuple(sorted(members["permno"].unique().tolist()))})
    if raw.empty:
        raw = pd.DataFrame(columns=fields + ["ticker"])
    else:
        raw = _identifiers(raw)
        if raw.duplicated("ticker").any():
            raise RuntimeError("CRSP has multiple delisting events for a PERMNO; the single-event terminal-value policy cannot represent them safely.")
    selected = ["ticker", "permno"] + (["symbol"] if "symbol" in members else [])
    out = members[selected].merge(raw.drop(columns="permno"), on="ticker", how="left", validate="one_to_one")
    out["delistingdt"] = pd.to_datetime(out["delistingdt"], errors="coerce").dt.normalize()
    out["delisted_utc"] = out["delistingdt"] + pd.Timedelta(days=1)
    out["delret"] = pd.to_numeric(out["delret"], errors="coerce")
    out["delisting_source"] = np.where(out["delisted_utc"].notna(), "crsp.stkdelists.delistingdt_plus_one_day", "")
    out["source"] = SOURCE
    return out.sort_values("ticker").reset_index(drop=True)


def download_daily_bars(client: WRDSClient, membership: pd.DataFrame, start: Any, end: Any) -> pd.DataFrame:
    """Fetch CIZ bars including post-NASDAQ-exit prices for existing holdings.

    CIZ terminal-return rows (DlyDelFlg=Y) are deliberately excluded: terminal
    values are applied separately using stkdelists.delret and including their
    returns here would double count. The last ordinary exchange close is retained.
    """
    first, last = _dates(start, end)
    members = _members(membership)
    if members.empty:
        return pd.DataFrame()
    fields = ["dlyopen", "dlyhigh", "dlylow", "dlyprc", "dlyvol", "dlycap", "dlyret", "dlydelflg"]
    client.require_columns("crsp.stkdlysecuritydata", {"permno", "dlycaldt", *fields})
    client.require_columns("crsp.stkdlycumulativeadjfactor", {"permno", "dlycaldt", "dlyshrout", "dlycumfacpr", "dlycumfacshr"})
    frames = []
    keys = sorted(members["permno"].unique().tolist())
    for offset in range(0, len(keys), 250):
        raw = client.query(f"""SELECT p.permno, p.dlycaldt AS date,
                {', '.join('p.' + field for field in fields)},
                a.dlyshrout, a.dlycumfacpr, a.dlycumfacshr
            FROM crsp.stkdlysecuritydata p
            LEFT JOIN crsp.stkdlycumulativeadjfactor a
              ON a.permno = p.permno AND a.dlycaldt = p.dlycaldt
            WHERE p.permno IN %(permnos)s AND p.dlycaldt BETWEEN %(start)s AND %(end)s
              AND p.dlydelflg = 'N'
            ORDER BY p.permno, p.dlycaldt""",
            {"permnos": tuple(keys[offset:offset + 250]), "start": first.date().isoformat(), "end": last.date().isoformat()})
        if not raw.empty:
            frames.append(raw)
    if not frames:
        raise RuntimeError("No ordinary daily bars returned by CRSP WRDS.")
    out = _identifiers(pd.concat(frames, ignore_index=True))
    out = out.loc[out["ticker"].isin(members["ticker"]) & out["dlydelflg"].eq("N")].copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
    if out["date"].isna().any() or out.duplicated(["ticker", "date"]).any():
        raise RuntimeError("CRSP prices have invalid dates or duplicate PERMNO/date rows.")
    out = out.sort_values(["ticker", "date"]).reset_index(drop=True)
    numeric = [field for field in fields if field != "dlydelflg"] + ["dlyshrout", "dlycumfacpr", "dlycumfacshr"]
    # WRDS can return pandas nullable Float64 columns. Normalize missing values
    # to NumPy NaN before arithmetic and assignment into the float64 output.
    out[numeric] = out[numeric].apply(pd.to_numeric, errors="coerce").astype("float64")
    price_factor = out["dlycumfacpr"].where(out["dlycumfacpr"].gt(0))
    share_factor = out["dlycumfacshr"].where(out["dlycumfacshr"].gt(0))
    # Missing factors stay unknown; never substitute 1 and silently mix raw and
    # adjusted prices. CIZ uses positive prices plus flags, unlike legacy SIZ.
    for name, source in [("open", "dlyopen"), ("high", "dlyhigh"), ("low", "dlylow"), ("close", "dlyprc")]:
        out[f"raw_{name}"] = out[source].where(out[source].gt(0))
        out[name] = out[f"raw_{name}"] / price_factor
    out["adj_close"] = out["close"]
    out["raw_volume"] = out["dlyvol"].where(out["dlyvol"].ge(0))
    out["volume"] = out["raw_volume"] * share_factor
    out["shares_outstanding"] = out["dlyshrout"].where(out["dlyshrout"].gt(0)) * 1_000.0
    out["market_cap"] = out["dlycap"].where(out["dlycap"].gt(0)) * 1_000.0
    out["dollar_volume"] = out["raw_close"] * out["raw_volume"]
    out["crsp_return"] = out["dlyret"].where(out["dlyret"].ge(-1))
    out["total_return_close"] = np.nan
    for _, group in out.groupby("ticker", sort=False):
        returns = 1.0 + group["crsp_return"]
        returns.iloc[0] = 1.0  # Anchor to the first observed adjusted price.
        out.loc[group.index, "total_return_close"] = group["close"].iloc[0] * returns.cumprod(skipna=False)
    out["source"] = SOURCE
    keep = ["date", "ticker", "permno", "open", "high", "low", "close", "adj_close", "total_return_close",
            "volume", "raw_open", "raw_high", "raw_low", "raw_close", "raw_volume", "shares_outstanding",
            "market_cap", "dollar_volume", "dlycumfacpr", "dlycumfacshr", "crsp_return", "dlydelflg", "source"]
    return out[keep].sort_values(["date", "ticker"]).reset_index(drop=True)


def _download_ccm_links(client: WRDSClient, members: pd.DataFrame, start: pd.Timestamp,
                        end: pd.Timestamp) -> pd.DataFrame:
    """Effective primary LC/LU links; merge same-company intervals, reject ambiguity."""
    fields = {"gvkey", "lpermno", "linkdt", "linkenddt", "linktype", "linkprim"}
    client.require_columns("crsp.ccmxpf_lnkhist", fields)
    raw = client.query("""SELECT gvkey, lpermno AS permno,
            linkdt AS link_start_date, linkenddt AS link_end_date
        FROM crsp.ccmxpf_lnkhist
        WHERE lpermno IN %(permnos)s AND linktype IN ('LC', 'LU') AND linkprim IN ('P', 'C')
          AND (linkdt IS NULL OR linkdt <= %(end)s)
          AND (linkenddt IS NULL OR linkenddt >= %(start)s)
        ORDER BY lpermno, gvkey, linkdt""",
        {"permnos": tuple(sorted(members["permno"].unique().tolist())),
         "start": start.date().isoformat(), "end": end.date().isoformat()})
    if raw.empty:
        return pd.DataFrame()
    raw = _identifiers(raw)
    raw = raw.loc[raw["ticker"].isin(members["ticker"])].copy()
    if raw["gvkey"].isna().any():
        raise RuntimeError("CCM links have missing GVKEY identifiers.")
    raw["gvkey"] = raw["gvkey"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6)
    if not raw["gvkey"].str.fullmatch(r"[0-9]{6}").all():
        raise RuntimeError("CCM links have malformed GVKEY identifiers.")
    for column in ("link_start_date", "link_end_date"):
        parsed = pd.to_datetime(raw[column], errors="coerce").dt.normalize()
        if (raw[column].notna() & parsed.isna()).any():
            raise RuntimeError("CCM links have malformed effective dates.")
        raw[column] = parsed
    if (raw["link_start_date"] > raw["link_end_date"]).any():
        raise RuntimeError("CCM links have inverted effective intervals.")
    earliest, latest = pd.Timestamp("1900-01-01"), pd.Timestamp("2262-04-11")
    raw["_start"] = raw["link_start_date"].fillna(earliest)
    raw["_end"] = raw["link_end_date"].fillna(latest)
    merged = []
    for (ticker, gvkey), group in raw.groupby(["ticker", "gvkey"], sort=False):
        current = None
        for row in group.sort_values("_start").to_dict("records"):
            adjacent_end = current["_end"] + pd.Timedelta(days=int(current["_end"] < latest)) if current else None
            if current is not None and row["_start"] <= adjacent_end:
                current["_end"] = max(current["_end"], row["_end"])
            else:
                if current is not None:
                    merged.append(current)
                current = {"ticker": ticker, "gvkey": gvkey, "_start": row["_start"], "_end": row["_end"]}
        if current is not None:
            merged.append(current)
    links = pd.DataFrame(merged)
    if links.empty:
        return links
    for _, group in links.sort_values(["ticker", "_start"]).groupby("ticker", sort=False):
        if (group["_start"].iloc[1:].to_numpy() <= group["_end"].cummax().iloc[:-1].to_numpy()).any():
            raise RuntimeError("CCM has overlapping links to different companies for a PERMNO; refusing an ambiguous fundamentals mapping.")
    links["link_start_date"] = links["_start"].mask(links["_start"].eq(earliest))
    links["link_end_date"] = links["_end"].mask(links["_end"].eq(latest))
    return links.drop(columns=["_start", "_end"])


def _download_historical_cusip_links(client: WRDSClient, members: pd.DataFrame,
                                    start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Build independent issue-level links from date-valid historical CUSIPs.

    This uses neither CCM nor present-day ticker/CUSIP inference. Source rows
    and candidate decisions remain in ``client.link_audit`` for inspection.
    Primary-issue history is evidence only: the all-security universe is not
    restricted to one share class, and primary status cannot resolve ambiguity.
    """
    from .historical_links import build_historical_cusip_links

    client.require_columns("crsp.stksecurityinfohist", {
        "permno", "cusip", "secinfostartdt", "secinfoenddt",
    })
    client.require_columns("comp.sec_idhist", {
        "gvkey", "iid", "item", "itemvalue", "efffrom", "effthru",
    })
    params = {"permnos": tuple(sorted(members["permno"].unique().tolist())),
              "start": start.date().isoformat(), "end": end.date().isoformat()}
    crsp = client.query("""SELECT permno, cusip,
            secinfostartdt::text AS from_date, secinfoenddt::text AS thru_date
        FROM crsp.stksecurityinfohist
        WHERE permno IN %(permnos)s AND secinfostartdt <= %(end)s
          AND (secinfoenddt IS NULL OR secinfoenddt >= %(start)s)
        ORDER BY permno, secinfostartdt""", params)
    # CRSP's CUSIP field is historical, unlike hdrcusip (current header ID).
    cusips = crsp.get("cusip", pd.Series(dtype=str)).dropna().astype(str).str.strip().str.upper()
    cusips = tuple(sorted(cusips.loc[cusips.str.fullmatch(r"[0-9A-Z*@#]{8}")].unique()))
    comp_columns = ["gvkey", "iid", "cusip", "from_date", "thru_date"]
    comp = pd.DataFrame(columns=comp_columns)
    if cusips:
        comp = client.query("""SELECT gvkey, iid, itemvalue AS cusip,
                efffrom::text AS from_date, effthru::text AS thru_date
            FROM comp.sec_idhist
            WHERE item = 'CUSIP' AND LEFT(UPPER(TRIM(itemvalue)), 8) IN %(cusips)s
              AND efffrom <= %(end)s AND (effthru IS NULL OR effthru >= %(start)s)
            ORDER BY gvkey, iid, efffrom""",
            {"cusips": cusips, "start": params["start"], "end": params["end"]})
    links, candidates = build_historical_cusip_links(crsp, comp, start, end)
    primary = pd.DataFrame(columns=["gvkey", "iid", "primary_iid", "from_date", "thru_date"])
    if not comp.empty:
        client.require_columns("comp.sec_history", {
            "gvkey", "iid", "item", "itemvalue", "effdate", "thrudate",
        })
        primary = client.query("""SELECT gvkey, iid, itemvalue AS primary_iid,
                effdate::text AS from_date, thrudate::text AS thru_date
            FROM comp.sec_history
            WHERE item = 'PRIHISTUSA' AND gvkey IN %(gvkeys)s
              AND effdate <= %(end)s AND (thrudate IS NULL OR thrudate >= %(start)s)
            ORDER BY gvkey, effdate, iid""",
            {"gvkeys": tuple(sorted(comp["gvkey"].astype(str).unique())),
             "start": params["start"], "end": params["end"]})
    audit_links = links.copy()
    audit_links["match_method"] = "historical_cusip8_date_overlap"
    client.link_audit = {
        "summary": {
            "method": "historical_cusip", "version": 1,
            "description": "Independent issue-level historical CUSIP8 matches with overlapping effective dates; not the licensed CCM link table.",
            "primary_policy": "No primary-issue filter; primary history saved for review. Ambiguous companies are excluded, never resolved by primary status.",
            "tables": ["crsp.stksecurityinfohist", "comp.sec_idhist", "comp.sec_history"],
            "reference": "https://wrds-www.wharton.upenn.edu/pages/wrds-research/database-linking-matrix/using-compustat-historical-identifier-notebook/",
            "start": params["start"], "end": params["end"],
            "n_universe_securities": int(members["ticker"].nunique()),
            "n_linked_securities": int(links["ticker"].nunique()) if not links.empty else 0,
            "n_linked_companies": int(links["gvkey"].nunique()) if not links.empty else 0,
            "n_link_intervals": len(links),
            "candidate_status_counts": candidates["status"].value_counts().to_dict() if "status" in candidates else {},
            "invalid_crsp_cusip_rows": int(candidates.attrs.get("invalid_crsp_cusip_rows", 0)),
            "invalid_compustat_cusip_rows": int(candidates.attrs.get("invalid_compustat_cusip_rows", 0)),
        },
        "links": audit_links,
        "candidates": candidates,
        "crsp_history": crsp,
        "compustat_history": comp,
        "primary_history": primary,
    }
    return links


def download_fundamentals(client: WRDSClient, membership: pd.DataFrame, start: Any, end: Any,
                          lag_days: int = 60) -> pd.DataFrame:
    """Normalized quarterly USD statements for build_ttm_financials.

    RDQ + 1 calendar day is the earliest availability; absent/invalid RDQ uses
    quarter end + lag_days. Cash flow YTD values are differenced only against
    an adjacent fiscal quarter known by that date. Missing quarters stay NaN.
    """
    first, last = _dates(start, end)
    if lag_days < 1:
        raise ValueError("lag_days must be positive")
    members = _members(membership)
    if members.empty:
        return pd.DataFrame()
    method = getattr(client, "fundamentals_link_method", "historical_cusip")
    if method == "historical_cusip":
        links = _download_historical_cusip_links(client, members, first - pd.DateOffset(years=2), last)
    elif method == "ccm":
        links = _download_ccm_links(client, members, first - pd.DateOffset(years=2), last)
        client.link_audit = {"summary": {"method": "ccm", "n_link_intervals": len(links)},
                             "links": links.copy()}
    else:
        raise ValueError("Unknown fundamentals link method")
    if links.empty:
        return pd.DataFrame()
    fields = ["gvkey", "datadate", "rdq", "fyearq", "fqtr", "fyr", "atq", "actq", "ltq", "lctq", "seqq", "ceqq",
              "dlttq", "dlcq", "cheq", "saleq", "revtq", "cogsq", "oiadpq", "niq", "epspxq", "epsfxq", "cshprq", "cshfdq", "oancfy", "capxy"]
    client.require_columns("comp.fundq", set(fields) | {"indfmt", "datafmt", "popsrc", "consol", "curcdq"})
    # Prior quarters are needed both for TTM warm-up and fiscal YTD differences.
    query_start = first - pd.DateOffset(years=2)
    raw = client.query(f"""SELECT {', '.join(fields)} FROM comp.fundq
        WHERE gvkey IN %(gvkeys)s AND datadate BETWEEN %(start)s AND %(end)s
          AND indfmt = 'INDL' AND datafmt = 'STD' AND popsrc = 'D' AND consol = 'C'
          AND curcdq = 'USD'
        ORDER BY gvkey, datadate""",
        {"gvkeys": tuple(sorted(links["gvkey"].unique())), "start": query_start.date().isoformat(), "end": last.date().isoformat()})
    if raw.empty:
        return pd.DataFrame()
    raw["gvkey"] = raw["gvkey"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6)
    raw["datadate"] = pd.to_datetime(raw["datadate"], errors="coerce").dt.normalize()
    raw["rdq"] = pd.to_datetime(raw["rdq"], errors="coerce").dt.normalize()
    numeric = [field for field in fields if field not in {"gvkey", "datadate", "rdq"}]
    raw[numeric] = raw[numeric].apply(pd.to_numeric, errors="coerce").astype("float64")
    valid_rdq = raw["rdq"].notna() & raw["rdq"].ge(raw["datadate"])
    raw["available_date"] = (raw["rdq"] + pd.Timedelta(days=1)).where(valid_rdq, raw["datadate"] + pd.Timedelta(days=lag_days))
    raw["availability_source"] = np.where(valid_rdq, "compustat_rdq_plus_one_day", "end_date_plus_lag")
    from .fundq_quality import quarantine_fundq_duplicates

    raw, financial_audit = quarantine_fundq_duplicates(raw, lag_days=lag_days)
    client.link_audit["fundq_quality"] = financial_audit
    ambiguous = raw["fundq_ambiguous"].fillna(False).astype(bool)
    client.link_audit["summary"].update({
        "n_ambiguous_financial_quarters": int(ambiguous.sum()),
        "n_companies_with_ambiguous_financial_quarters": int(raw.loc[ambiguous, "gvkey"].nunique()),
        "financial_duplicate_policy": "Identical copies collapse; competing company-quarter records become dated missing-value barriers, with all originals audited. YTD differences are kept within GVKEY, fiscal year and fiscal year-end month (FYR).",
    })
    raw = raw.loc[raw["available_date"].le(last) & (raw["fqtr"].isin([1, 2, 3, 4]) | ambiguous)].sort_values(["gvkey", "datadate"]).copy()
    # FYR separates parallel fiscal calendars after fiscal-year-end changes.
    # WRDS QUARTERIZE uses GVKEY + FYR to identify the cash-flow series.
    groups = raw.groupby(["gvkey", "fyearq", "fyr"], sort=False)
    previous_quarter = groups["fqtr"].shift()
    previous_availability = groups["available_date"].shift()
    adjacent_known = (previous_quarter == raw["fqtr"] - 1) & (previous_availability <= raw["available_date"])
    last_ambiguous_period = raw["datadate"].where(raw["fundq_ambiguous"]).groupby(raw["gvkey"]).ffill()
    adjacent_known &= last_ambiguous_period.isna() | groups["datadate"].shift().gt(last_ambiguous_period)
    for source, dest in [("oancfy", "operating_cash_flow"), ("capxy", "capex")]:
        quarterly = (raw[source] - groups[source].shift()).where(adjacent_known)
        raw[dest] = quarterly.where(raw["fqtr"].ne(1), raw[source]) * 1_000_000.0
    out = pd.DataFrame(index=raw.index)
    out["gvkey"] = raw["gvkey"]
    out["end_date"] = raw["datadate"]
    out["start_date"] = raw["datadate"] - pd.DateOffset(months=3) + pd.Timedelta(days=1)
    out["filing_date"] = pd.NaT  # RDQ is an earnings report date, not a filing timestamp.
    out["available_date"] = raw["available_date"]
    out["availability_source"] = raw["availability_source"]
    out["fundq_ambiguous"] = raw["fundq_ambiguous"]
    out["timeframe"] = "quarterly"
    out["fiscal_period"] = "Q" + raw["fqtr"].astype("Int64").astype("string")
    out["fiscal_year"] = raw["fyearq"]
    mapping = {"assets": "atq", "current_assets": "actq", "liabilities": "ltq", "current_liabilities": "lctq", "cash": "cheq",
               "cost_of_revenue": "cogsq", "operating_income": "oiadpq", "net_income": "niq", "shares_basic": "cshprq", "shares_diluted": "cshfdq"}
    for dest, source in mapping.items():
        out[dest] = raw[source] * 1_000_000.0
    out["equity"] = raw["seqq"].fillna(raw["ceqq"]) * 1_000_000.0
    out["debt"] = raw[["dlttq", "dlcq"]].sum(axis=1, min_count=2) * 1_000_000.0
    out["revenues"] = raw["revtq"].fillna(raw["saleq"]) * 1_000_000.0
    out["gross_profit"] = out["revenues"] - out["cost_of_revenue"]
    out["basic_eps"] = raw["epspxq"]
    out["diluted_eps"] = raw["epsfxq"]
    out["operating_cash_flow"] = raw["operating_cash_flow"]
    out["capex"] = raw["capex"]
    out["free_cash_flow"] = out["operating_cash_flow"] - out["capex"].abs()
    out = out.merge(links, on="gvkey", how="inner", validate="many_to_many")
    # An already public statement seeds a newly effective link on its start
    # date. Never backfill a company into PERMNO dates before its valid link.
    out["available_date"] = out[["available_date", "link_start_date"]].max(axis=1)
    out = out.loc[out["available_date"].le(last) &
                  (out["link_end_date"].isna() | out["available_date"].le(out["link_end_date"]))].copy()
    # Link metadata is consumed by TTM grouping and daily expiry masking.
    # Provenance attrs avoid adding a string-valued factor.
    out.attrs["source"] = SOURCE
    out.attrs["fundamentals_link_method"] = method
    out.attrs["restatement_policy"] = "current_standardized_history_not_as_reported_vintages"
    client.link_audit["summary"].update({
        "n_linked_financial_rows": int(len(out)),
        "n_securities_with_financials": int(out["ticker"].nunique()),
        "n_companies_with_financials": int(out["gvkey"].nunique()),
    })
    return out.sort_values(["ticker", "available_date", "end_date"]).reset_index(drop=True)
