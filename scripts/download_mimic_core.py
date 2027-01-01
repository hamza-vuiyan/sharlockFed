#!/usr/bin/env python3
"""Resumable MIMIC-CXR-JPG core downloader for the selected MIMIC manifest."""

import argparse
import base64
import copy
import getpass
import hashlib
import json
import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
from PIL import Image

USERNAME = "amirhamza19"
MAX_RETRIES = 4
REQUEST_TIMEOUT = (15, 120)
CHUNK_SIZE = 32 * 1024
EXPECTED_ROWS = 3199
TEST20_N = 20
MAX_CONSECUTIVE_403 = 3
EXPECTED_MANIFEST_MD5 = "eb6eb2f8c1de4b4f1efb8acea6cf42a9"
PHYSIONET_BASE_URL = "https://physionet.org/files/mimic-cxr-jpg/2.1.0/"
PHYSIONET_LOGIN_URL = "https://physionet.org/login/"
DEFAULT_DESTINATION = Path("~/Desktop/Thesis/DataSets/data/raw/mimic_cxr/images")
MANIFEST_REL_PATH = Path("data/manifests/mimic_core_cohort.csv")
SUMMARY_FILENAME = "mimic_core_download_summary.json"
MANIFEST_IMAGE_COL = "relative_image_path"
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
IMAGE_REL_PATTERN = re.compile(r"^files/p\d{2}/p\d+/s\d+/[^/]+\.jpg$")
_COMPLETED_STATUSES = {"downloaded", "skipped", "resumed_complete"}

_THREAD_STATE = threading.local()


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_work_root() -> Path:
    env = os.environ.get("SHARLOCK_WORK_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[1]


def resolve_destination(dest_arg) -> Path:
    if dest_arg is not None:
        return Path(dest_arg).expanduser().resolve()
    return DEFAULT_DESTINATION.expanduser().resolve()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Resumable MIMIC-CXR-JPG core downloader."
    )
    parser.add_argument(
        "--mode",
        choices=["test20", "full", "diagnose1"],
        required=True,
    )
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--dest", type=Path, default=None)
    parser.add_argument(
        "--offset",
        type=int,
        default=None,
        help="Manifest row offset for test20 mode only (default: 0).",
    )
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.mode != "test20" and args.offset is not None:
        parser.error("--offset is only valid with --mode test20")
    if args.offset is None:
        args.offset = 0
    if args.offset < 0:
        parser.error("--offset must be non-negative")
    return args


def load_manifest(manifest_path: Path) -> pd.DataFrame:
    if not manifest_path.is_file():
        raise RuntimeError(f"Missing required manifest: {MANIFEST_REL_PATH.as_posix()}")
    actual_md5 = md5_file(manifest_path)
    if actual_md5 != EXPECTED_MANIFEST_MD5:
        raise RuntimeError(
            f"Manifest MD5 mismatch: actual={actual_md5} "
            f"expected={EXPECTED_MANIFEST_MD5}"
        )
    frame = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    if len(frame) != EXPECTED_ROWS:
        raise RuntimeError(
            f"Manifest row count mismatch: actual={len(frame)} "
            f"expected={EXPECTED_ROWS}"
        )
    for col in ["rank", "subject_id", "study_id", "dicom_id", MANIFEST_IMAGE_COL]:
        if col not in frame.columns:
            raise RuntimeError(f"Manifest missing required column: {col}")
    return frame.reset_index(drop=True)


def normalize_image_rel_path(raw_value) -> str:
    rel = str(raw_value).strip()
    if not rel:
        raise RuntimeError("Manifest contains an empty image path")
    if "\\" in rel:
        raise RuntimeError("Manifest image paths use backslashes")
    if rel.startswith("/"):
        raise RuntimeError("Manifest image paths must be relative")
    if any(part in {"", ".", ".."} for part in rel.split("/")):
        raise RuntimeError("Manifest image paths contain invalid segments")

    # IMAGE_FILENAMES entries live under files/...jpg. Collapse a duplicated
    # files/ prefix and add it when omitted before checking the exact format.
    while rel.startswith("files/files/"):
        rel = "files/" + rel[len("files/files/"):]
    if not rel.startswith("files/"):
        rel = "files/" + rel

    if not IMAGE_REL_PATTERN.fullmatch(rel):
        raise RuntimeError(
            "relative_image_path does not match IMAGE_FILENAMES format"
        )
    return rel


def build_plan(
    manifest_df: pd.DataFrame,
    mode: str,
    dest_root: Path,
    offset: int = 0,
) -> list:
    normalized_paths = [
        normalize_image_rel_path(v) for v in manifest_df[MANIFEST_IMAGE_COL].tolist()
    ]
    if len(set(normalized_paths)) != len(normalized_paths):
        raise RuntimeError("Manifest contains duplicate normalized image paths")

    if mode == "test20":
        if offset < 0:
            raise RuntimeError("test20 offset must be non-negative")
        if offset + TEST20_N > len(manifest_df):
            raise RuntimeError("test20 offset range is outside manifest bounds")
        selected_positions = list(range(offset, offset + TEST20_N))
    else:
        selected_positions = list(range(len(manifest_df)))
    if mode == "test20" and len(selected_positions) < TEST20_N:
        raise RuntimeError("Manifest has fewer than 20 rows for test20 mode")

    dest_root_resolved = dest_root.expanduser().resolve()
    if not PHYSIONET_BASE_URL.endswith("/"):
        raise RuntimeError("PHYSIONET_BASE_URL must end with a slash")
    plan = []
    for pos in selected_positions:
        rel = normalized_paths[pos]
        dest_path = (dest_root_resolved / rel).resolve()
        if dest_root_resolved not in dest_path.parents:
            raise RuntimeError("Resolved destination escaped the destination root")
        url = PHYSIONET_BASE_URL + rel
        if not url.startswith(PHYSIONET_BASE_URL):
            raise RuntimeError("Constructed URL does not use the PhysioNet base URL")
        plan.append({"url": url, "dest": dest_path})
    expected_n = TEST20_N if mode == "test20" else EXPECTED_ROWS
    if len(plan) != expected_n:
        raise RuntimeError("Download plan row count mismatch")
    return plan


def verify_jpg(path: Path) -> bool:
    try:
        p = Path(path)
        if not p.is_file() or p.stat().st_size <= 0:
            return False
        with Image.open(p) as img:
            if img.format != "JPEG":
                return False
            img.load()
        return True
    except Exception:
        return False


def is_physionet_host(hostname: str) -> bool:
    host = (hostname or "").lower().rstrip(".")
    return host == "physionet.org" or host.endswith(".physionet.org")


class PhysioNetSession(requests.Session):
    """Send preemptive Basic auth only to physionet.org over HTTPS."""

    def prepare_request(self, request):
        prepared = super().prepare_request(request)
        parsed = urlparse(prepared.url)
        if parsed.scheme != "https" or not is_physionet_host(parsed.hostname or ""):
            prepared.headers.pop("Authorization", None)
        return prepared

    def rebuild_auth(self, prepared_request, proxies):
        parsed = urlparse(prepared_request.url)
        host = parsed.hostname or ""
        authorization = self.headers.get("Authorization")
        if parsed.scheme != "https" or not is_physionet_host(host):
            prepared_request.headers.pop("Authorization", None)
            return
        if "Authorization" not in prepared_request.headers and authorization:
            prepared_request.headers["Authorization"] = authorization


def configure_session(session: requests.Session, password: str) -> requests.Session:
    credentials = f"{USERNAME}:{password}".encode("utf-8")
    authorization = "Basic " + base64.b64encode(credentials).decode("ascii")
    session.headers.update({
        "Authorization": authorization,
        "User-Agent": BROWSER_USER_AGENT,
        "Accept": "*/*",
    })
    session.auth = None
    return session


def is_physionet_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme == "https" and is_physionet_host(parsed.hostname or "")


def extract_csrf_token(html_text: str):
    patterns = [
        r'name=["\']csrfmiddlewaretoken["\'][^>]*value=["\']([^"\']+)["\']',
        r'value=["\']([^"\']+)["\'][^>]*name=["\']csrfmiddlewaretoken["\']',
    ]
    for pattern in patterns:
        match = re.search(pattern, html_text)
        if match:
            return match.group(1)
    return None


def attempt_form_login(session: requests.Session, password: str) -> bool:
    """Fallback browser-style login using the PhysioNet login form.

    Some PhysioNet responses reject preemptive Basic auth with 403. If that
    happens, authenticate once with the normal CSRF-protected login form and
    keep only session cookies. Password is posted only to https://physionet.org.
    """
    if getattr(session, "_cookie_login_attempted", False):
        return bool(getattr(session, "_cookie_login_ok", False))
    session._cookie_login_attempted = True
    old_auth = session.auth
    session.auth = None
    try:
        login_page = session.get(
            PHYSIONET_LOGIN_URL,
            allow_redirects=True,
            timeout=REQUEST_TIMEOUT,
        )
        with login_page:
            if login_page.status_code != 200 or not is_physionet_url(login_page.url):
                session.auth = old_auth
                return False
            csrf_token = extract_csrf_token(login_page.text)
        if not csrf_token:
            session.auth = old_auth
            return False

        login_response = session.post(
            PHYSIONET_LOGIN_URL,
            data={
                "csrfmiddlewaretoken": csrf_token,
                "username": USERNAME,
                "password": password,
                "next": "",
            },
            headers={"Referer": PHYSIONET_LOGIN_URL, "Origin": "https://physionet.org"},
            allow_redirects=False,
            timeout=REQUEST_TIMEOUT,
        )
        with login_response:
            location = login_response.headers.get("Location", "")
            location_url = urljoin(PHYSIONET_LOGIN_URL, location) if location else ""
            login_ok = (
                login_response.status_code in (301, 302, 303, 307, 308)
                and bool(location_url)
                and is_physionet_url(location_url)
                and session.cookies.get("sessionid") is not None
            )
        session._cookie_login_ok = login_ok
        if not login_ok:
            session.auth = old_auth
            return False
        session.auth = None
        return True
    except Exception:
        session.auth = old_auth
        return False


def get_thread_session(password: str, auth_cookies) -> requests.Session:
    session = getattr(_THREAD_STATE, "session", None)
    if session is None:
        session = configure_session(PhysioNetSession(), password)
        if auth_cookies is not None:
            session.cookies = copy.deepcopy(auth_cookies)
        _THREAD_STATE.session = session
    return session


def failed_result(transferred: int, reason: str) -> dict:
    return {
        "status": "failed",
        "file_bytes": 0,
        "transferred_bytes": int(transferred),
        "reason": str(reason),
    }


def download_one(job: dict, password: str, auth_cookies) -> dict:
    try:
        dest = Path(job["dest"])
        part = dest.with_name(dest.name + ".part")
        if dest.is_file() and verify_jpg(dest):
            return {
                "status": "skipped",
                "file_bytes": dest.stat().st_size,
                "transferred_bytes": 0,
                "reason": None,
            }

        session = get_thread_session(password, auth_cookies)
        transferred = 0
        last_reason = "not_started"

        for attempt in range(MAX_RETRIES + 1):
            try:
                if dest.is_file():
                    if verify_jpg(dest):
                        return {
                            "status": "skipped",
                            "file_bytes": dest.stat().st_size,
                            "transferred_bytes": transferred,
                            "reason": None,
                        }
                    dest.unlink()

                part.parent.mkdir(parents=True, exist_ok=True)
                if part.exists() and part.stat().st_size == 0:
                    part.unlink()

                have = part.stat().st_size if part.exists() else 0
                headers = {"Range": f"bytes={have}-"} if have > 0 else {}

                with session.get(
                    job["url"],
                    headers=headers,
                    stream=True,
                    timeout=REQUEST_TIMEOUT,
                ) as resp:
                    status = resp.status_code
                    if status in (401, 403):
                        return failed_result(transferred, f"http_{status}")
                    if status == 416:
                        if part.exists() and verify_jpg(part):
                            os.replace(part, dest)
                            return {
                                "status": "resumed_complete",
                                "file_bytes": dest.stat().st_size,
                                "transferred_bytes": transferred,
                                "reason": None,
                            }
                        if part.exists():
                            part.unlink()
                        last_reason = "http_416"
                        if attempt < MAX_RETRIES:
                            time.sleep(min(2 ** attempt, 8))
                            continue
                        return failed_result(transferred, last_reason)
                    if status not in (200, 206):
                        last_reason = f"http_{status}"
                        retryable = status in (408, 429) or 500 <= status < 600
                        if retryable and attempt < MAX_RETRIES:
                            time.sleep(min(2 ** attempt, 8))
                            continue
                        return failed_result(transferred, last_reason)

                    write_mode = "wb"
                    if have > 0:
                        if status == 206:
                            content_range = resp.headers.get("Content-Range", "")
                            if not content_range.startswith(f"bytes {have}-"):
                                last_reason = "range_mismatch"
                                part.unlink(missing_ok=True)
                                if attempt < MAX_RETRIES:
                                    time.sleep(min(2 ** attempt, 8))
                                    continue
                                return failed_result(transferred, last_reason)
                            write_mode = "ab"
                        else:
                            write_mode = "wb"

                    with open(part, write_mode) as fh:
                        for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                            if chunk:
                                fh.write(chunk)
                                transferred += len(chunk)

                if not verify_jpg(part):
                    last_reason = "invalid_jpg"
                    part.unlink(missing_ok=True)
                    if attempt < MAX_RETRIES:
                        time.sleep(min(2 ** attempt, 8))
                        continue
                    return failed_result(transferred, last_reason)

                os.replace(part, dest)
                return {
                    "status": "downloaded",
                    "file_bytes": dest.stat().st_size,
                    "transferred_bytes": transferred,
                    "reason": None,
                }

            except requests.RequestException as exc:
                last_reason = "network_" + type(exc).__name__
                if attempt < MAX_RETRIES:
                    time.sleep(min(2 ** attempt, 8))
                    continue
                return failed_result(transferred, last_reason)
            except OSError:
                last_reason = "local_io"
                if attempt < MAX_RETRIES:
                    time.sleep(min(2 ** attempt, 8))
                    continue
                return failed_result(transferred, last_reason)

        return failed_result(transferred, last_reason)
    except Exception as exc:
        return failed_result(0, "unexpected_" + type(exc).__name__)


def server_error_category(status: int) -> str:
    if status in (200, 206):
        return "ok"
    if status == 401:
        return "auth_required"
    if status == 403:
        return "forbidden"
    if status == 404:
        return "not_found"
    if status == 416:
        return "range_not_satisfiable"
    if status == 429:
        return "rate_limited"
    if 500 <= status < 600:
        return "server_error"
    if 300 <= status < 400:
        return "redirect"
    return f"http_{status}"


def mask_relative_template(rel: str) -> str:
    parts = rel.split("/")
    masked = [parts[0]]
    if len(parts) > 2:
        masked.extend("<masked>" for _ in range(len(parts) - 2))
    last = parts[-1]
    masked.append("<masked>" + Path(last).suffix)
    return "/".join(masked)


def mask_url_for_report(url: str):
    parsed = urlparse(url)
    host = parsed.hostname or ""
    segments = [s for s in parsed.path.split("/") if s]
    masked = []
    for seg in segments:
        looks_untrusted = (
            bool(re.search(r"\d", seg))
            or bool(re.fullmatch(r"[0-9a-fA-F-]{8,}", seg))
            or seg.lower().endswith(".jpg")
            or len(seg) >= 16
        )
        if looks_untrusted:
            suffix = Path(seg).suffix
            masked.append("<masked>" + (suffix if len(suffix) <= 8 else ""))
        else:
            masked.append(seg)
    path_template = "/" + "/".join(masked) if masked else "/"
    return host, path_template, bool(parsed.query)


def classify_error_body(response) -> str:
    if response.status_code < 400:
        return "none"
    content_type = response.headers.get("Content-Type", "").lower()
    if "text/html" not in content_type and "text/plain" not in content_type:
        return "non_text_error_body"
    try:
        parts = []
        total = 0
        for chunk in response.iter_content(chunk_size=4096, decode_unicode=True):
            if not chunk:
                continue
            if isinstance(chunk, bytes):
                chunk = chunk.decode("utf-8", errors="ignore")
            parts.append(chunk)
            total += len(chunk)
            if total >= 20000:
                break
        text = " ".join(parts)[:20000].lower()
    except Exception:
        return "unreadable_error_body"

    markers = [
        ("credentialed access", "credentialed_access_required"),
        ("credentialed user", "credentialed_access_required"),
        ("data use agreement", "data_use_agreement_required"),
        ("required training", "training_required"),
        ("citi", "training_required"),
        ("csrf", "csrf_failure"),
        ("invalid username", "invalid_credentials"),
        ("invalid password", "invalid_credentials"),
        ("incorrect username", "invalid_credentials"),
        ("incorrect password", "invalid_credentials"),
        ("permission denied", "permission_denied"),
        ("cloudflare", "bot_challenge_or_waf"),
        ("captcha", "bot_challenge_or_waf"),
        ("forbidden", "forbidden"),
        ("log in", "login_page_or_login_required"),
        ("login", "login_page_or_login_required"),
    ]
    found = []
    for phrase, label in markers:
        if phrase in text and label not in found:
            found.append(label)
    return ",".join(found) if found else "no_known_marker"


def collect_response_info(response) -> dict:
    history = list(response.history or [])
    redirect_templates = []
    for redirect_response in history:
        host, path_template, query_present = mask_url_for_report(
            redirect_response.url
        )
        redirect_templates.append((host, path_template, query_present))
    final_host, final_path_template, final_query = mask_url_for_report(
        response.url
    )
    info = {
        "status": response.status_code,
        "content_type": response.headers.get("Content-Type", "none"),
        "content_length": response.headers.get("Content-Length", "none"),
        "content_range": response.headers.get("Content-Range", "none"),
        "redirect_templates": redirect_templates,
        "final_host": final_host,
        "final_path_template": final_path_template,
        "final_query_present": final_query,
        "server_error_category": server_error_category(response.status_code),
        "body_category": (
            classify_error_body(response) if response.status_code >= 400 else None
        ),
    }
    return info


def print_response_info(info: dict) -> None:
    for index, (host, path_template, query_present) in enumerate(
        info["redirect_templates"], start=1
    ):
        print(
            f"diagnose1: redirect_{index}_host={host} "
            f"redirect_{index}_path_template={path_template} "
            f"redirect_{index}_query_present={'YES' if query_present else 'NO'}"
        )
    print(
        f"diagnose1: redirects={len(info['redirect_templates'])} "
        f"final_host={info['final_host']} "
        f"final_path_template={info['final_path_template']} "
        f"final_query_present={'YES' if info['final_query_present'] else 'NO'}"
    )
    print(
        f"diagnose1: method=GET range=bytes=0-0 status={info['status']} "
        f"content_type={info['content_type']} "
        f"content_length={info['content_length']} "
        f"content_range={info['content_range']} "
        f"server_error_category={info['server_error_category']}"
    )
    if info.get("body_category") is not None:
        print(f"diagnose1: response_body_category={info['body_category']}")


def run_diagnose1(manifest_df: pd.DataFrame, dest_root: Path) -> int:
    print(f"Resolved destination: {dest_root}")
    raw_rel = manifest_df.iloc[0][MANIFEST_IMAGE_COL]
    rel = normalize_image_rel_path(raw_rel)
    parts = rel.split("/")
    first_segment = parts[0]
    depth = len(parts)
    extension = Path(rel).suffix
    rel_template = mask_relative_template(rel)
    url = PHYSIONET_BASE_URL + rel
    url_template = PHYSIONET_BASE_URL + rel_template
    print(
        f"diagnose1: relative_path_first_segment={first_segment} depth={depth} "
        f"extension={extension} relative_path_template={rel_template}"
    )
    print(f"diagnose1: url_template={url_template}")

    password = getpass.getpass("PhysioNet password: ")
    if not password:
        raise RuntimeError("PhysioNet password is required")
    session = configure_session(PhysioNetSession(), password)
    request = requests.Request(
        "GET",
        url,
        headers={"Range": "bytes=0-0"},
    )
    prepared = session.prepare_request(request)
    auth_prepared = prepared.headers.get(
        "Authorization", ""
    ).startswith("Basic ")
    print(f"diagnose1: basic_auth_prepared={'YES' if auth_prepared else 'NO'}")

    response = None
    final_info = None
    auth_mode = "http_basic"
    form_login_attempted = "NO"
    form_login_ok = "NO"
    try:
        response = session.send(
            prepared,
            stream=True,
            allow_redirects=True,
            timeout=REQUEST_TIMEOUT,
        )
        final_info = collect_response_info(response)
        print(f"diagnose1: http_basic_status={response.status_code}")
        response.close()
        response = None

        if final_info["status"] == 403:
            form_login_attempted = "YES"
            login_succeeded = attempt_form_login(session, password)
            form_login_ok = "YES" if login_succeeded else "NO"
            if login_succeeded:
                auth_mode = "session_cookie"
                cookie_request = requests.Request(
                    "GET",
                    url,
                    headers={"Range": "bytes=0-0"},
                )
                prepared_cookie = session.prepare_request(cookie_request)
                response = session.send(
                    prepared_cookie,
                    stream=True,
                    allow_redirects=True,
                    timeout=REQUEST_TIMEOUT,
                )
                final_info = collect_response_info(response)
                print(
                    f"diagnose1: cookie_auth_status={response.status_code} "
                    f"cookie_auth_prepared={'YES' if session.cookies else 'NO'}"
                )

        print(
            f"diagnose1: form_login_attempted={form_login_attempted} "
            f"form_login_ok={form_login_ok} request_auth_mode={auth_mode}"
        )
        print_response_info(final_info)
    except requests.RequestException as exc:
        print(
            f"diagnose1: request_error_category=network_{type(exc).__name__} "
            f"server_error_category=network_error"
        )
    finally:
        if response is not None:
            response.close()
        session.auth = None
        del password
    return 0


def build_summary(
    results: list,
    elapsed_s: float,
    mode: str,
    jobs: int,
    target_rows: int,
    aborted_after_403: bool,
    offset: int = 0,
) -> dict:
    completed = [r for r in results if r["status"] in _COMPLETED_STATUSES]
    failed = [r for r in results if r["status"] == "failed"]
    completed_count = len(completed)
    failed_count = len(failed)
    downloaded_count = sum(1 for r in results if r["status"] == "downloaded")
    skipped_count = sum(1 for r in results if r["status"] == "skipped")
    resumed_count = sum(1 for r in results if r["status"] == "resumed_complete")

    total_bytes = sum(int(r["file_bytes"]) for r in completed)
    transferred_bytes = sum(int(r["transferred_bytes"]) for r in results)
    aggregate_kbps = (
        transferred_bytes / elapsed_s / 1024.0 if elapsed_s > 0 else 0.0
    )
    estimated_hours = None
    if completed_count > 0 and elapsed_s > 0 and transferred_bytes > 0:
        average_file_bytes = total_bytes / completed_count
        average_bytes_per_second = transferred_bytes / elapsed_s
        estimated_hours = (
            average_file_bytes * EXPECTED_ROWS / average_bytes_per_second / 3600.0
        )
    reason_counts = Counter(r["reason"] for r in failed)
    summary = {
        "mode": mode,
        "jobs": int(jobs),
        "target_rows": int(target_rows),
        "attempted": int(len(results)),
        "not_started": int(max(0, target_rows - len(results))),
        "aborted_after_403": bool(aborted_after_403),
        "count": int(completed_count),
        "downloaded": int(downloaded_count),
        "skipped_complete": int(skipped_count),
        "resumed_complete": int(resumed_count),
        "failures": int(failed_count),
        "total_bytes": int(total_bytes),
        "transferred_bytes": int(transferred_bytes),
        "elapsed_s": float(elapsed_s),
        "aggregate_kbps": float(aggregate_kbps),
        "estimated_hours": estimated_hours,
        "failure_reasons": {
            str(k): int(v) for k, v in sorted(reason_counts.items())
        },
    }
    if mode == "test20":
        summary["offset"] = int(offset)
    return summary


def summary_lines(summary: dict) -> list:
    total_mb = summary["total_bytes"] / (1024 ** 2)
    total_gb = summary["total_bytes"] / (1024 ** 3)
    reasons = (
        ",".join(f"{k}:{v}" for k, v in sorted(summary["failure_reasons"].items()))
        if summary["failure_reasons"] else "none"
    )
    aborted = "YES" if summary.get("aborted_after_403") else "NO"
    attempted = summary.get("attempted", summary.get("target_rows", 0))
    not_started = summary.get("not_started", 0)
    if summary["mode"] == "test20":
        est = summary.get("estimated_hours")
        est_text = "NA" if est is None else f"{est:.3f}"
        return [
            "MIMIC_DOWNLOAD_TEST v1",
            (
                f"mode={summary['mode']} jobs={summary['jobs']} "
                f"offset={summary.get('offset', 0)} "
                f"target_rows={summary['target_rows']} attempted={attempted} "
                f"count={summary['count']} downloaded={summary['downloaded']} "
                f"skipped_complete={summary['skipped_complete']} "
                f"resumed_complete={summary['resumed_complete']} "
                f"failures={summary['failures']} "
                f"aborted_after_403={aborted} not_started={not_started} "
                f"total_mb={total_mb:.3f} elapsed_s={summary['elapsed_s']:.2f} "
                f"aggregate_kbps={summary['aggregate_kbps']:.2f} "
                f"estimated_hours_3199={est_text} failure_reasons={reasons}"
            ),
        ]
    return [
        "MIMIC_DOWNLOAD_FULL v1",
        (
            f"mode={summary['mode']} jobs={summary['jobs']} "
            f"target_rows={summary['target_rows']} attempted={attempted} "
            f"count={summary['count']} downloaded={summary['downloaded']} "
            f"skipped_complete={summary['skipped_complete']} "
            f"resumed_complete={summary['resumed_complete']} "
            f"failures={summary['failures']} "
            f"aborted_after_403={aborted} not_started={not_started} "
            f"total_gb={total_gb:.4f} elapsed_s={summary['elapsed_s']:.2f} "
            f"aggregate_kbps={summary['aggregate_kbps']:.2f} "
            f"failure_reasons={reasons}"
        ),
    ]


def write_summary(summary_path: Path, summary: dict) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = summary_path.with_name(summary_path.name + ".tmp")
    tmp.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, summary_path)


def run_download(args, manifest_df: pd.DataFrame, dest_root: Path) -> dict:
    plan = build_plan(manifest_df, args.mode, dest_root, args.offset)
    offset_text = f" offset={args.offset}" if args.mode == "test20" else ""
    print(
        f"Config ready: mode={args.mode} jobs={args.jobs}{offset_text} "
        f"manifest_rows={len(manifest_df)} manifest_md5_ok=YES"
    )
    print(f"Resolved destination: {dest_root}")
    print(
        f"Plan ready: mode={args.mode}{offset_text} selected_rows={len(plan)} "
        f"manifest_rows={len(manifest_df)} image_path_column={MANIFEST_IMAGE_COL} "
        f"url_base={PHYSIONET_BASE_URL}"
    )

    dest_root.mkdir(parents=True, exist_ok=True)
    password = getpass.getpass("PhysioNet password: ")
    if not password:
        raise RuntimeError("PhysioNet password is required")

    auth_session = configure_session(PhysioNetSession(), password)
    login_ok = attempt_form_login(auth_session, password)
    print(
        f"Authentication ready: session_login_ok={'YES' if login_ok else 'NO'} "
        f"session_cookies_present={'YES' if auth_session.cookies else 'NO'}"
    )
    auth_cookies = copy.deepcopy(auth_session.cookies) if login_ok else None
    auth_session.close()
    del auth_session

    results = []
    aborted_after_403 = False
    consecutive_403 = 0
    next_index = 0
    active_limit = 1
    start = time.perf_counter()
    executor = ThreadPoolExecutor(max_workers=args.jobs)
    pending = {}

    def submit_more():
        nonlocal next_index
        while (
            not aborted_after_403
            and len(pending) < active_limit
            and next_index < len(plan)
        ):
            job = plan[next_index]
            next_index += 1
            future = executor.submit(download_one, job, password, auth_cookies)
            pending[future] = job

    try:
        submit_more()
        report_step = max(1, len(plan) // 10)
        while pending:
            done, _ = wait(list(pending.keys()), return_when=FIRST_COMPLETED)
            for future in done:
                pending.pop(future, None)
                try:
                    result = future.result()
                except Exception as exc:
                    result = failed_result(
                        0, "unexpected_" + type(exc).__name__
                    )
                results.append(result)
                if result["status"] == "failed" and result["reason"] == "http_403":
                    consecutive_403 += 1
                else:
                    consecutive_403 = 0
                    if not (
                        result["status"] == "failed"
                        and result["reason"] in {"http_401", "http_403"}
                    ):
                        active_limit = args.jobs
                if consecutive_403 >= MAX_CONSECUTIVE_403:
                    aborted_after_403 = True

                if args.mode == "full" and (
                    len(results) == len(plan)
                    or len(results) % report_step == 0
                ):
                    verified = sum(
                        1 for r in results if r["status"] in _COMPLETED_STATUSES
                    )
                    failures = sum(1 for r in results if r["status"] == "failed")
                    transferred = sum(r["transferred_bytes"] for r in results)
                    elapsed_now = time.perf_counter() - start
                    print(
                        f"Progress: done={len(results)}/{len(plan)} "
                        f"completed={verified} failures={failures} "
                        f"transferred_mb={transferred / (1024 ** 2):.2f} "
                        f"elapsed_s={elapsed_now:.1f}"
                    )
            if not aborted_after_403:
                submit_more()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    elapsed_s = time.perf_counter() - start
    del password
    summary = build_summary(
        results,
        elapsed_s,
        args.mode,
        args.jobs,
        len(plan),
        aborted_after_403,
        args.offset,
    )
    return summary


def main(argv=None) -> int:
    args = parse_args(argv)
    work_root = find_work_root()
    manifest_path = work_root / MANIFEST_REL_PATH
    dest_root = resolve_destination(args.dest)
    manifest_df = load_manifest(manifest_path)

    if args.mode == "diagnose1":
        return run_diagnose1(manifest_df, dest_root)

    summary = run_download(args, manifest_df, dest_root)
    summary_path = manifest_path.parent / SUMMARY_FILENAME
    write_summary(summary_path, summary)
    print("\n".join(summary_lines(summary)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
