"""Local-cache-first HuggingFace model resolver with byte-level progress and mirror auto-fallback."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.request

from asr.config import normalize_hf_endpoint_mode

logger = logging.getLogger(__name__)

OFFICIAL_HF_ENDPOINT = "https://huggingface.co"
MIRROR_HF_ENDPOINT = "https://hf-mirror.com"

# Callback signature: (stage, progress_0_to_1_or_none, downloaded_bytes, total_bytes)
ProgressCallback = Callable[[str, float | None, int, int], None]


def _probe_endpoint_reachable(endpoint: str, model_id: str, *, timeout: float = 2.5) -> bool:
    """Fast HEAD probe to avoid hanging 60s when huggingface.co is blocked."""
    url = f"{endpoint.rstrip('/')}/api/models/{model_id}"
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "macosAsr/0.2"})
    try:
        with urllib.request.urlopen(req, timeout=timeout):
            return True
    except urllib.error.HTTPError:
        # An HTTP response (401/403/404) still proves the host is reachable.
        return True
    except Exception:
        return False


def resolve_hf_endpoints(
    model_id: str,
    *,
    mode: str | None = None,
    probe_fn: Callable[[str, str], bool] | None = None,
) -> list[str]:
    """Return ordered candidate HuggingFace endpoints without duplicates."""
    effective_mode = normalize_hf_endpoint_mode(
        mode if mode is not None else os.environ.get("MACOSASR_HF_ENDPOINT_MODE", "auto")
    ) or "auto"
    env_endpoint = (os.environ.get("HF_ENDPOINT") or "").strip().rstrip("/")

    if effective_mode == "official":
        candidates = [OFFICIAL_HF_ENDPOINT]
    elif effective_mode == "mirror":
        candidates = [MIRROR_HF_ENDPOINT, OFFICIAL_HF_ENDPOINT]
    elif env_endpoint:
        candidates = [env_endpoint, MIRROR_HF_ENDPOINT]
    else:
        probe = probe_fn or _probe_endpoint_reachable
        if probe(OFFICIAL_HF_ENDPOINT, model_id):
            candidates = [OFFICIAL_HF_ENDPOINT, MIRROR_HF_ENDPOINT]
        else:
            logger.info("huggingface.co unreachable within timeout; preferring mirror %s", MIRROR_HF_ENDPOINT)
            candidates = [MIRROR_HF_ENDPOINT, OFFICIAL_HF_ENDPOINT]

    deduped: list[str] = []
    for ep in candidates:
        clean = ep.rstrip("/")
        if clean and clean not in deduped:
            deduped.append(clean)
    return deduped


def make_progress_tqdm_class(
    on_progress: ProgressCallback,
    *,
    min_interval_seconds: float = 0.2,
    base_cls: type | None = None,
) -> type:
    """Create a tqdm-compatible class that reports aggregated byte download progress."""
    if base_cls is None:
        try:
            from huggingface_hub.utils import tqdm as hf_tqdm

            base_cls = hf_tqdm
        except Exception:
            class _MinimalTqdm:
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    self.total = kwargs.get("total") or 0
                    self.n = kwargs.get("initial") or 0

                def update(self, n: int | float | None = 1) -> None:
                    if n:
                        self.n += n

                def refresh(self) -> None:
                    pass

                def set_description(self, _desc: str = "", refresh: bool = True) -> None:
                    if refresh:
                        self.refresh()

                def close(self) -> None:
                    pass

                def __enter__(self) -> "_MinimalTqdm":
                    return self

                def __exit__(self, *_exc: Any) -> None:
                    self.close()

            base_cls = _MinimalTqdm

    lock = threading.Lock()
    state = {"last_emit": 0.0, "last_pct": -1}

    def _emit(downloaded: int, total: int, *, force: bool = False) -> None:
        if total <= 0:
            return
        clamped_dl = max(0, min(downloaded, total))
        ratio = max(0.0, min(1.0, float(clamped_dl) / float(total)))
        pct = int(ratio * 100)
        now = time.monotonic()
        with lock:
            if not force and pct < 100:
                if pct == state["last_pct"]:
                    return
                if (now - state["last_emit"]) < min_interval_seconds and abs(pct - state["last_pct"]) < 2:
                    return
            state["last_emit"] = now
            state["last_pct"] = pct
        try:
            on_progress("downloading", ratio, clamped_dl, total)
        except Exception:
            logger.debug("download progress callback failed", exc_info=True)

    class _ByteProgressTqdm(base_cls):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._is_bytes_bar = kwargs.get("unit") == "B"
            self._tracked_n = int(kwargs.get("initial") or 0)
            # Suppress noisy terminal progress bars in daemon.log while still tracking
            # bytes independently (tqdm.update() skips self.n when disable=True).
            kwargs.setdefault("disable", True)
            super().__init__(*args, **kwargs)
            if not hasattr(self, "total") or self.total is None:
                self.total = int(kwargs.get("total") or 0)

        def update(self, n: int | float | None = 1) -> Any:
            if n:
                self._tracked_n += int(n)
            result = super().update(n)
            if self._is_bytes_bar:
                total = int(getattr(self, "total", 0) or 0)
                current = max(self._tracked_n, int(getattr(self, "n", 0) or 0))
                _emit(current, total)
            return result

        def refresh(self, *args: Any, **kwargs: Any) -> Any:
            result = super().refresh(*args, **kwargs)
            if self._is_bytes_bar:
                total = int(getattr(self, "total", 0) or 0)
                current = max(self._tracked_n, int(getattr(self, "n", 0) or 0))
                _emit(current, total)
            return result

        def set_description(self, desc: str | None = None, refresh: bool = True) -> Any:
            result = super().set_description(desc, refresh=refresh)
            if self._is_bytes_bar and desc and "complete" in desc.lower():
                total = int(getattr(self, "total", 0) or 0)
                if total > 0:
                    self._tracked_n = max(self._tracked_n, total)
                    _emit(total, total, force=True)
            return result

    return _ByteProgressTqdm


def resolve_or_download_model(
    model_id: str,
    *,
    on_progress: ProgressCallback | None = None,
    snapshot_download_fn: Callable[..., str] | None = None,
    hf_endpoint_mode: str | None = None,
    probe_fn: Callable[[str, str], bool] | None = None,
) -> str:
    """Return a local model directory, downloading with byte progress and mirror fallback when not cached."""
    raw = model_id.strip()
    if not raw:
        return model_id
    if Path(raw).exists():
        if on_progress is not None:
            on_progress("loading", None, 0, 0)
        return raw

    custom_fn = snapshot_download_fn is not None
    if snapshot_download_fn is None:
        try:
            from huggingface_hub import snapshot_download as snapshot_download_fn
        except ImportError:
            if on_progress is not None:
                on_progress("loading", None, 0, 0)
            return raw

    try:
        cached = snapshot_download_fn(raw, local_files_only=True)
        if cached and Path(cached).exists():
            if on_progress is not None:
                on_progress("loading", None, 0, 0)
            return cached
    except Exception:
        pass

    if custom_fn:
        if on_progress is not None:
            on_progress("downloading", 0.0, 0, 0)
            tqdm_cls = make_progress_tqdm_class(on_progress)
            downloaded = snapshot_download_fn(raw, tqdm_class=tqdm_cls)
            on_progress("loading", None, 0, 0)
            return downloaded
        return snapshot_download_fn(raw)

    endpoints = resolve_hf_endpoints(raw, mode=hf_endpoint_mode, probe_fn=probe_fn)
    last_exc: Exception | None = None
    for idx, endpoint in enumerate(endpoints):
        try:
            if on_progress is not None:
                on_progress("downloading", 0.0, 0, 0)
                tqdm_cls = make_progress_tqdm_class(on_progress)
                downloaded = snapshot_download_fn(raw, endpoint=endpoint, tqdm_class=tqdm_cls)
                on_progress("loading", None, 0, 0)
                return downloaded
            return snapshot_download_fn(raw, endpoint=endpoint)
        except Exception as exc:
            last_exc = exc
            if idx + 1 < len(endpoints):
                logger.warning(
                    "HuggingFace endpoint %s failed for %s (%s); retrying via %s",
                    endpoint,
                    raw,
                    exc,
                    endpoints[idx + 1],
                )
    assert last_exc is not None
    raise last_exc


def download_hf_file_with_mirror(
    repo_id: str,
    filename: str,
    *,
    hf_endpoint_mode: str | None = None,
    probe_fn: Callable[[str, str], bool] | None = None,
) -> str:
    """Download a single file from HuggingFace with automatic mirror fallback."""
    from huggingface_hub import hf_hub_download

    endpoints = resolve_hf_endpoints(repo_id, mode=hf_endpoint_mode, probe_fn=probe_fn)
    last_exc: Exception | None = None
    for idx, endpoint in enumerate(endpoints):
        try:
            return hf_hub_download(repo_id=repo_id, filename=filename, endpoint=endpoint)
        except Exception as exc:
            last_exc = exc
            if idx + 1 < len(endpoints):
                logger.warning(
                    "HuggingFace file download failed at %s for %s/%s (%s); retrying via %s",
                    endpoint,
                    repo_id,
                    filename,
                    exc,
                    endpoints[idx + 1],
                )
    assert last_exc is not None
    raise last_exc
