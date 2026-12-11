#!/usr/bin/env python3
"""Public candidate discovery only; never turns a search result into training data.

CLI: --catalog FILE --output FILE --deadline-utc ISO8601 --max-requests 60
API: discover(catalog_path, output_path, deadline_utc, max_requests=60).

Reports original five sites separately. Kaggle/GitHub public metadata and the
DataCite index of Mendeley DOI records are queried. Roboflow public API access is
checked once; authenticated reviewed dataset acquisition belongs to the training
controller. Papers With Code is an index probe, not a media source. Hugging Face
is an additional public index. No secrets are read and no media are downloaded.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


CANONICAL_QUERIES = {
    "treadmill_walk": "treadmill walking",
    "recumbent_cycling": "recumbent cycling",
    "upright_cycling": "stationary upright cycling",
    "elliptical_training": "elliptical exercise",
    "seated_chest_press": "seated chest press",
    "pec_deck_fly": "pec deck fly",
    "high_fly": "high cable fly",
    "machine_shoulder_press": "machine shoulder press",
    "seated_cable_row": "seated cable row",
    "machine_biceps_curl": "machine biceps curl",
    "abdominal_crunch": "abdominal crunch machine",
    "chin_up": "chin up",
    "rotary_torso": "rotary torso",
    "leg_extension": "leg extension machine",
    "leg_curl": "leg curl machine",
    "seated_leg_press": "seated leg press",
    "cable_crossover": "cable crossover",
    "smith_squat": "smith machine squat",
    "mega_max_lat_pulldown": "lat pulldown",
    "dip_station_dip": "parallel bar dips",
    "power_leg_press": "incline leg press",
    "power_rack_squat": "barbell back squat",
    "sit_up": "sit up",
    "double_twist": "double twist machine",
    "hyperextension": "hyperextension bench",
    "flat_bench_press": "barbell bench press",
}
SITE_URLS = {
    "Kaggle": "https://www.kaggle.com/datasets",
    "GitHub": "https://github.com/search?type=repositories",
    "Mendeley": "https://data.mendeley.com/",
    "Roboflow": "https://universe.roboflow.com/",
    "Papers With Code": "https://paperswithcode.com/",
    "Hugging Face": "https://huggingface.co/datasets",
}
ALLOWED_HOSTS = {
    "www.kaggle.com", "api.github.com", "api.datacite.org",
    "api.roboflow.com", "paperswithcode.com", "huggingface.co",
}
SECRET_QUERY_KEYS = {"key", "api_key", "token", "access_token", "authorization"}
BODY_LIMIT = 2_000_000


def parse_utc(value: str | dt.datetime) -> dt.datetime:
    stamp = value if isinstance(value, dt.datetime) else dt.datetime.fromisoformat(
        str(value).replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("deadline-utc must include Z or a UTC offset")
    return stamp.astimezone(dt.timezone.utc)


def safe_public_url(value: str) -> str:
    parsed = urllib.parse.urlsplit(str(value))
    if parsed.scheme not in {"https", "http"} or not parsed.hostname:
        return ""
    hostname = parsed.hostname
    if parsed.port:
        hostname += ":" + str(parsed.port)
    pairs = [(k, v) for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
             if k.lower() not in SECRET_QUERY_KEYS]
    return urllib.parse.urlunsplit((parsed.scheme, hostname, parsed.path,
                                    urllib.parse.urlencode(pairs), ""))


def validate_request_url(url: str) -> None:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS:
        raise ValueError("Unreviewed public metadata endpoint")
    if parsed.username or parsed.password:
        raise ValueError("Credentials in URL are not permitted")
    if any(k.lower() in SECRET_QUERY_KEYS
           for k, _ in urllib.parse.parse_qsl(parsed.query)):
        raise ValueError("Discovery never accepts embedded secrets")


class PublicRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_request_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def read_metadata(url: str, deadline: float, timeout: float = 12) -> dict:
    """Each read is bounded; redirects cannot leave reviewed public hosts."""
    validate_request_url(url)
    remaining = deadline - time.monotonic()
    if remaining <= .5:
        return {"status": "DEADLINE_REACHED"}
    request = urllib.request.Request(url, headers={
        "User-Agent": "Exercise26BoundedPublicDiscovery/1.0",
        "Accept": "application/json",
    })
    opener = urllib.request.build_opener(PublicRedirectHandler())
    try:
        with opener.open(request, timeout=min(timeout, remaining)) as response:
            final_url = safe_public_url(response.url)
            content_type = response.headers.get("Content-Type", "")
            if "json" not in content_type.lower():
                return {"status": "NOT_JSON_INDEX_OR_WEBPAGE", "http_status": response.status,
                        "final_url": final_url, "content_type": content_type[:120]}
            chunks = []
            length = 0
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= .5:
                    return {"status": "DEADLINE_REACHED"}
                # A per-read timeout keeps a slow stream from exceeding the run budget.
                try:
                    response.fp.raw._sock.settimeout(min(timeout, remaining))
                except (AttributeError, OSError):
                    pass
                chunk = response.read(min(65536, BODY_LIMIT + 1 - length))
                if not chunk:
                    break
                chunks.append(chunk)
                length += len(chunk)
                if length > BODY_LIMIT:
                    return {"status": "RESPONSE_TOO_LARGE", "http_status": response.status}
            data = json.loads(b"".join(chunks))
            if not isinstance(data, (dict, list)):
                return {"status": "UNEXPECTED_JSON_SCHEMA"}
            return {"status": "METADATA_ONLY", "http_status": response.status,
                    "final_url": final_url, "data": data}
    except urllib.error.HTTPError as error:
        code = int(error.code)
        rate_limited = code == 429 or (code == 403 and
                       error.headers.get("X-RateLimit-Remaining") == "0")
        state = "RATE_LIMITED" if rate_limited else (
            "NEEDS_ACCESS" if code in (401, 403) else "HTTP_ERROR")
        return {"status": state, "http_status": code}
    except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as error:
        return {"status": "NETWORK_UNAVAILABLE", "exception_type": type(error).__name__}
    except (ValueError, OSError) as error:
        return {"status": "METADATA_UNAVAILABLE", "exception_type": type(error).__name__}


def load_catalog(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    records = data if isinstance(data, list) else None
    if isinstance(data, dict):
        for key in ("exercise_records", "exercises", "canonical26", "canonical_exercises"):
            value = data.get(key)
            if isinstance(value, list):
                records = value
                break
            if isinstance(value, dict):
                records = [{"exercise": name, **(entry if isinstance(entry, dict) else {})}
                           for name, entry in value.items()]
                break
    if records is None:
        raise ValueError("Catalog needs an exercise_records/exercises/canonical26 list")
    supplied = {}
    for entry in records:
        record = {"exercise": entry} if isinstance(entry, str) else entry
        if not isinstance(record, dict):
            raise ValueError("Invalid exercise record")
        exercise = record.get("exercise", record.get("canonical_id", record.get("id")))
        if exercise not in CANONICAL_QUERIES:
            raise ValueError("Catalog contains an exercise outside the original26")
        supplied[exercise] = record
    result = []
    for exercise, fallback in CANONICAL_QUERIES.items():
        record = supplied.get(exercise, {})
        query = record.get("query_en", record.get("search_query_en",
                           record.get("name_en", fallback)))
        if not isinstance(query, str) or not query.strip():
            query = fallback
        query = re.sub(r"[^a-zA-Z0-9 '\-]", " ", query)
        query = " ".join(query.split())[:100] or fallback
        result.append({"exercise": exercise, "query_en": query,
                       "name_ko": record.get("name_ko"),
                       "catalog_entry_present": exercise in supplied})
    return result


def endpoint(site: str, query: str, exercise: str | None = None) -> dict:
    if site == "Kaggle":
        url = "https://www.kaggle.com/api/v1/datasets/list?" + urllib.parse.urlencode(
            {"search": query, "pageSize": 5})
    elif site == "GitHub":
        url = "https://api.github.com/search/repositories?" + urllib.parse.urlencode(
            {"q": query, "per_page": 5})
    elif site == "Mendeley":
        url = "https://api.datacite.org/dois?" + urllib.parse.urlencode(
            {"query": "prefix:10.17632 AND (" + query + ")", "page[size]": 5,
             "disable-facets": "true"})
    elif site == "Hugging Face":
        url = "https://huggingface.co/api/datasets?" + urllib.parse.urlencode(
            {"search": query, "limit": 5})
    elif site == "Roboflow":
        url = "https://api.roboflow.com/fitness-training/fitness_merged/4"
    else:
        url = "https://paperswithcode.com/api/v1/datasets/?q=fitness"
    return {"site": site, "query": query, "exercise": exercise, "url": url}


def make_plan(records: list[dict]) -> list[dict]:
    plan = [endpoint("Papers With Code", "fitness dataset index"),
            endpoint("Roboflow", "known Fitness_merged v4 public access check"),
            endpoint("Mendeley", 'titles.title:(exercise OR fitness) AND '
                     '(titles.title:form OR titles.title:posture OR titles.title:"exercise quality")'),
            endpoint("Hugging Face", "exercise quality")]
    for record in records:
        query = record["query_en"]
        exercise = record["exercise"]
        plan.extend([endpoint("Kaggle", query + " form", exercise),
                     endpoint("GitHub", '"' + query + '" dataset', exercise)])
    plan.extend([
        endpoint("Mendeley", 'titles.title:"squat" OR titles.title:"bench press"'),
        endpoint("Mendeley", 'titles.title:"leg press" OR titles.title:"machine"'),
        endpoint("Mendeley", 'titles.title:"cycling" OR titles.title:"treadmill"'),
        endpoint("Hugging Face", "fitness"),
    ])
    return plan


def parse_candidates(site: str, data: dict | list) -> list[dict]:
    candidates = []
    if site == "Kaggle":
        items = data if isinstance(data, list) else data.get("datasets", [])
        for item in items[:5]:
            ref = item.get("ref", "")
            if isinstance(ref, str) and "/" in ref:
                candidates.append({"source_id": ref, "title": str(item.get("title", ref))[:240],
                                   "url": "https://www.kaggle.com/datasets/" + ref,
                                   "license_claim": item.get("licenseName")})
    elif site == "GitHub" and isinstance(data, dict):
        for item in data.get("items", [])[:5]:
            candidates.append({"source_id": item.get("full_name"),
                               "title": str(item.get("full_name", ""))[:240],
                               "url": item.get("html_url", ""),
                               "license_claim": (item.get("license") or {}).get("spdx_id")})
    elif site == "Mendeley" and isinstance(data, dict):
        for item in data.get("data", [])[:5]:
            attr = item.get("attributes", {})
            url = attr.get("url", "")
            if urllib.parse.urlsplit(url).hostname not in {"data.mendeley.com", "www.data.mendeley.com"}:
                continue
            titles = attr.get("titles") or []
            title = titles[0].get("title", item.get("id", "")) if titles else item.get("id", "")
            candidates.append({"source_id": item.get("id"), "title": str(title)[:240],
                               "url": url, "discovery_route": "DATACITE_DOI_INDEX",
                               "license_claim": [r.get("rightsUri", r.get("rights"))
                                                 for r in attr.get("rightsList", [])[:2]]})
    elif site == "Hugging Face" and isinstance(data, list):
        for item in data[:5]:
            ref = item.get("id", "")
            if ref:
                candidates.append({"source_id": ref, "title": str(ref)[:240],
                                   "url": "https://huggingface.co/datasets/" + ref})
    # Roboflow/PWC probes are access/index checks, not new approved candidates.
    clean = []
    for item in candidates:
        item["url"] = safe_public_url(item.get("url", ""))
        if not item["url"]:
            continue
        item.update(site=site, review_status="UNREVIEWED", label_status="UNVERIFIED",
                    exercise_match="UNVERIFIED", auto_train_eligible=False,
                    counts_as_real_human_GOOD_BAD=False)
        clean.append(item)
    return clean


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(path.name + ".tmp")
    staging.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    staging.replace(path)


def discover(catalog_path: str | Path, output_path: str | Path,
             deadline_utc: str | dt.datetime, max_requests: int = 60,
             max_seconds: float = 600) -> dict:
    records = load_catalog(Path(catalog_path))
    wall_deadline = parse_utc(deadline_utc)
    remaining = (wall_deadline - dt.datetime.now(dt.timezone.utc)).total_seconds()
    hard_budget = max(0.0, min(remaining, max_seconds))
    deadline = time.monotonic() + hard_budget
    request_limit = max(0, min(int(max_requests), 60))
    report: dict[str, Any] = {
        "schema_version": "exercise26_bounded_discovery_v1",
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "deadline_utc": wall_deadline.isoformat(), "max_seconds": hard_budget,
        "max_requests": request_limit, "requests_executed": 0,
        "canonical_exercises": 26, "training_runs": 0,
        "raw_media_downloads": 0, "approved_new_training_sources": 0,
        "exercise_queries": records, "checks": [], "candidates": [],
        "sites": {site: {"source_url": url, "requests": 0, "status": "NOT_QUERIED"}
                  for site, url in SITE_URLS.items()},
        "rules": ["Every discovered candidate is UNREVIEWED; no GOOD/BAD inference from names.",
                  "Synthetic BAD and angle-rule auto labels do not count as human quality truth.",
                  "Activity labels, equipment labels, and demonstration media are not form labels.",
                  "Mendeley uses DataCite DOI metadata; PWC is an index, not acquired training media.",
                  "Only the separately reviewed source registry can authorize a training job.",
                  "A zero-result or access failure does not prove that no dataset exists."],
    }
    output = Path(output_path)
    atomic_json(output, report)
    disabled_sites = set()
    by_url = {}
    stop_reason = "PLANNED_PUBLIC_METADATA_PASS_COMPLETE"
    for query in make_plan(records):
        if report["requests_executed"] >= request_limit:
            stop_reason = "REQUEST_BUDGET_REACHED"
            break
        if time.monotonic() + .5 >= deadline:
            stop_reason = "DEADLINE_OR_DISCOVERY_TIME_BUDGET_REACHED"
            break
        site = query["site"]
        if site in disabled_sites:
            continue
        response = read_metadata(query["url"], deadline)
        report["requests_executed"] += 1
        site_record = report["sites"][site]
        site_record["requests"] += 1
        status = response["status"]
        check = {**query, **{k: response[k] for k in ("status", "http_status", "final_url",
                                                   "content_type", "exception_type")
                             if k in response}}
        if status == "METADATA_ONLY":
            try:
                candidates = parse_candidates(site, response["data"])
            except (TypeError, ValueError, AttributeError, KeyError):
                candidates = []
                check["parse_status"] = "UNEXPECTED_METADATA_SCHEMA"
            for candidate in candidates:
                key = candidate["url"]
                if key not in by_url:
                    candidate["discovered_for_exercises"] = []
                    by_url[key] = candidate
                if query["exercise"] and query["exercise"] not in by_url[key]["discovered_for_exercises"]:
                    by_url[key]["discovered_for_exercises"].append(query["exercise"])
            check["candidate_count"] = len(candidates)
            site_record["status"] = "UNREVIEWED_CANDIDATES" if candidates else "NO_CANDIDATES_THIS_QUERY"
            if check.get("parse_status"):
                site_record["status"] = check["parse_status"]
            if site in {"Papers With Code", "Roboflow"}:
                site_record["status"] = "INDEX_ONLY" if site == "Papers With Code" else "PUBLIC_METADATA_ONLY"
        else:
            site_record["status"] = status
            if site == "Papers With Code" and status == "NOT_JSON_INDEX_OR_WEBPAGE":
                site_record["status"] = "INDEX_ONLY_API_NOT_AVAILABLE"
                site_record["note"] = "Endpoint returned an HTML page or redirected; no dataset search results parsed."
            if status in {"NEEDS_ACCESS", "RATE_LIMITED", "NETWORK_UNAVAILABLE"}:
                disabled_sites.add(site)
                site_record["remaining_queries_skipped"] = True
                site_record["note"] = "No retries, credential requests, or alternate access attempts in this pass."
        report["checks"].append(check)
        report["candidates"] = list(by_url.values())
        atomic_json(output, report)
        if status == "DEADLINE_REACHED":
            stop_reason = "DEADLINE_OR_DISCOVERY_TIME_BUDGET_REACHED"
            break
        # Avoid GitHub's unauthenticated search burst limit; no retry/backoff loop.
        if site == "GitHub" and time.monotonic() + 2 < deadline:
            time.sleep(1)
    report["completed_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    report["stop_reason"] = stop_reason
    report["unreviewed_candidate_count"] = len(by_url)
    report["approved_new_training_sources"] = 0
    for site, value in report["sites"].items():
        value["candidate_count"] = sum(c["site"] == site for c in report["candidates"])
        if value["candidate_count"] and value["status"] == "NO_CANDIDATES_THIS_QUERY":
            value["status"] = "UNREVIEWED_CANDIDATES"
    atomic_json(output, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deadline-utc", required=True)
    parser.add_argument("--max-requests", type=int, default=60)
    parser.add_argument("--max-seconds", type=float, default=600)
    args = parser.parse_args()
    result = discover(args.catalog, args.output, args.deadline_utc,
                      args.max_requests, args.max_seconds)
    print(json.dumps({key: result.get(key) for key in (
        "requests_executed", "unreviewed_candidate_count", "approved_new_training_sources",
        "training_runs", "stop_reason")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
