from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from asr.config import normalize_hf_endpoint_mode
from asr.model_download import (
    MIRROR_HF_ENDPOINT,
    OFFICIAL_HF_ENDPOINT,
    resolve_hf_endpoints,
    resolve_or_download_model,
)
from asr.vad import resolve_silero_onnx_path

ROOT = Path(__file__).resolve().parents[1]


class EasyInstallAndMirrorTests(unittest.TestCase):
    def test_bundled_silero_vad_asset_resolves_without_network(self) -> None:
        bundled = ROOT / "asr" / "assets" / "silero_vad.onnx"
        self.assertTrue(bundled.is_file(), "bundled silero_vad.onnx must exist in asr/assets")
        resolved = resolve_silero_onnx_path("onnx-community/silero-vad", "onnx/model.onnx")
        self.assertEqual(resolved.resolve(), bundled.resolve())

    def test_hf_endpoint_mode_normalization_and_fallback_ordering(self) -> None:
        self.assertEqual(normalize_hf_endpoint_mode(" AUTO "), "auto")
        self.assertEqual(normalize_hf_endpoint_mode("Mirror"), "mirror")
        self.assertEqual(normalize_hf_endpoint_mode("official"), "official")
        self.assertIsNone(normalize_hf_endpoint_mode("unknown"))

        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(
                resolve_hf_endpoints("org/repo", mode="auto", probe_fn=lambda _ep, _m: True),
                [OFFICIAL_HF_ENDPOINT, MIRROR_HF_ENDPOINT],
            )
            self.assertEqual(
                resolve_hf_endpoints("org/repo", mode="auto", probe_fn=lambda _ep, _m: False),
                [MIRROR_HF_ENDPOINT, OFFICIAL_HF_ENDPOINT],
            )
            self.assertEqual(
                resolve_hf_endpoints("org/repo", mode="mirror"),
                [MIRROR_HF_ENDPOINT, OFFICIAL_HF_ENDPOINT],
            )
            self.assertEqual(
                resolve_hf_endpoints("org/repo", mode="official"),
                [OFFICIAL_HF_ENDPOINT],
            )

    def test_resolve_or_download_model_falls_back_to_mirror_when_primary_fails(self) -> None:
        calls: list[dict[str, object]] = []
        with tempfile.TemporaryDirectory() as tmp:
            def _fake_snapshot(repo_id: str, **kwargs):
                calls.append({"repo_id": repo_id, **kwargs})
                if kwargs.get("local_files_only"):
                    raise FileNotFoundError("not cached")
                if kwargs.get("endpoint") == OFFICIAL_HF_ENDPOINT:
                    raise ConnectionError("blocked")
                return tmp

            with (
                patch("huggingface_hub.snapshot_download", side_effect=_fake_snapshot),
                patch.dict("os.environ", {}, clear=True),
            ):
                resolved = resolve_or_download_model(
                    "mlx-community/Qwen3-ASR-0.6B-8bit",
                    hf_endpoint_mode="auto",
                    probe_fn=lambda _ep, _m: True,
                )

            self.assertEqual(resolved, tmp)
            endpoints = [c.get("endpoint") for c in calls if not c.get("local_files_only")]
            self.assertEqual(endpoints, [OFFICIAL_HF_ENDPOINT, MIRROR_HF_ENDPOINT])

    def test_install_sh_rejects_windows_linux_intel_and_old_macos(self) -> None:
        installer = ROOT / "install.sh"
        cases = [
            {"MACOSASR_TEST_OS": "MINGW64_NT-10.0", "MACOSASR_TEST_ARCH": "x86_64"},
            {"MACOSASR_TEST_OS": "Linux", "MACOSASR_TEST_ARCH": "x86_64"},
            {"MACOSASR_TEST_OS": "Darwin", "MACOSASR_TEST_ARCH": "x86_64"},
            {"MACOSASR_TEST_OS": "Darwin", "MACOSASR_TEST_ARCH": "arm64", "MACOSASR_TEST_MACOS_VER": "14.6"},
        ]
        for env_override in cases:
            proc = subprocess.run(
                ["bash", str(installer)],
                env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", **env_override},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0, f"expected failure for {env_override}")
            self.assertIn("macosAsr", proc.stderr)


if __name__ == "__main__":
    unittest.main()
