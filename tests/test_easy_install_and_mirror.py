from __future__ import annotations

from pathlib import Path
import os
import stat
import subprocess
import tarfile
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

    def test_bootstrap_runtime_downloads_uv_cleanly_on_first_run_primary_and_mirror(self) -> None:
        script_src = (ROOT / "scripts" / "bootstrap_runtime.sh").read_text(encoding="utf-8")
        self.assertIn('UV_BIN="$(download_uv)"', script_src)

        for mode in ("primary", "mirror"):
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                support_dir = tmp / "support"
                shim_bin = tmp / "shim_bin"
                shim_bin.mkdir()

                # Build a valid tar.gz containing a runnable fake uv binary.
                fake_uv_stage = tmp / "uv-aarch64-apple-darwin"
                fake_uv_stage.mkdir()
                fake_uv = fake_uv_stage / "uv"
                fake_uv.write_text(
                    "#!/usr/bin/env bash\n"
                    "set -euo pipefail\n"
                    "cmd=\"${1:-}\"\n"
                    "shift || true\n"
                    "if [[ \"$cmd\" == \"venv\" ]]; then\n"
                    "  venv_dir=\"${@: -1}\"\n"
                    "  mkdir -p \"$venv_dir/bin\"\n"
                    "  cat > \"$venv_dir/bin/python\" <<'PY'\n"
                    "#!/usr/bin/env bash\n"
                    "exit 0\n"
                    "PY\n"
                    "  chmod +x \"$venv_dir/bin/python\"\n"
                    "  exit 0\n"
                    "fi\n"
                    "if [[ \"$cmd\" == \"pip\" ]]; then\n"
                    "  exit 0\n"
                    "fi\n"
                    "exit 1\n",
                    encoding="utf-8",
                )
                fake_uv.chmod(fake_uv.stat().st_mode | stat.S_IEXEC)

                archive_path = tmp / "uv.tar.gz"
                with tarfile.open(archive_path, "w:gz") as tf:
                    tf.add(fake_uv, arcname="uv-aarch64-apple-darwin/uv")

                # Fake curl shim serving local archive (failing primary GitHub URL in mirror mode).
                fake_curl = shim_bin / "curl"
                fake_curl.write_text(
                    "#!/usr/bin/env bash\n"
                    "set -euo pipefail\n"
                    "out=\"\"\n"
                    "url=\"\"\n"
                    "while [[ $# -gt 0 ]]; do\n"
                    "  case \"$1\" in\n"
                    "    -o) out=\"$2\"; shift 2 ;;\n"
                    "    http://*|https://*) url=\"$1\"; shift ;;\n"
                    "    *) shift ;;\n"
                    "  esac\n"
                    "done\n"
                    "if [[ \"$url\" == *\"pypi.org\"* ]]; then\n"
                    "  exit 0\n"
                    "fi\n"
                    f"if [[ \"{mode}\" == \"mirror\" && \"$url\" == https://github.com/* ]]; then\n"
                    "  exit 22\n"
                    "fi\n"
                    "if [[ -n \"$out\" ]]; then\n"
                    f"  cp \"{archive_path}\" \"$out\"\n"
                    "  exit 0\n"
                    "fi\n"
                    "exit 1\n",
                    encoding="utf-8",
                )
                fake_curl.chmod(fake_curl.stat().st_mode | stat.S_IEXEC)

                # Copy bootstrap_runtime.sh and force find_uv to miss so bare-Mac download_uv runs.
                test_script = tmp / "bootstrap_runtime.sh"
                patched_script = script_src.replace(
                    "find_uv() {\n",
                    "find_uv() {\n  return 1\n",
                    1,
                )
                self.assertNotEqual(patched_script, script_src)
                test_script.write_text(patched_script, encoding="utf-8")
                test_script.chmod(test_script.stat().st_mode | stat.S_IEXEC)

                req_file = tmp / "requirements.txt"
                req_file.write_text("mlx==0.31.2\n", encoding="utf-8")

                env = {
                    "PATH": f"{shim_bin}:/usr/bin:/bin:/usr/sbin:/sbin",
                    "HOME": str(tmp / "home"),
                    "MACOSASR_APP_SUPPORT_DIR": str(support_dir),
                    "MACOSASR_REQUIREMENTS_FILE": str(req_file),
                }
                proc = subprocess.run(
                    ["bash", str(test_script)],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"mode={mode} failed rc={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}",
                )
                expected_uv = support_dir / "bin" / "uv"
                self.assertTrue(expected_uv.is_file())
                self.assertTrue(os.access(expected_uv, os.X_OK))
                self.assertTrue((support_dir / "venv" / ".runtime-stamp").is_file())

                log_text = (support_dir / "log" / "bootstrap.log").read_text(encoding="utf-8")
                self.assertIn("[bootstrap] Downloading uv package manager...", log_text)
                self.assertIn(f"[bootstrap] Using uv: {expected_uv}\n", log_text)
                if mode == "mirror":
                    self.assertIn("[bootstrap] Downloaded uv via mirror.", log_text)


if __name__ == "__main__":
    unittest.main()
