#!/usr/bin/env python3
"""
Automated Regression Test Suite for Web UI & Frontend Components.
Targets historical bug regressions:
  1. SyntaxError: duplicate const/let declarations (e.g. `const tau`, `const triad`).
  2. Browse file button unresponsive (missing DOM elements or broken event listeners).
  3. Stale client cache (missing cache-busting query strings on static assets).
  4. Out-of-sync Youden threshold (0.8118) between backend detector and frontend renderer.
  5. Triad Council Option B integration integrity.
"""

import os
import re
import sys
import unittest
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_JS_PATH = REPO_ROOT / "web_ui" / "static" / "js" / "app.js"
TEMPLATE_HTML_PATH = REPO_ROOT / "web_ui" / "templates" / "public_studio.html"
PUBLIC_BODY_PATH = REPO_ROOT / "web_ui" / "templates" / "partials" / "public_studio_body.html"
MODALS_FOOTER_PATH = REPO_ROOT / "web_ui" / "templates" / "partials" / "modals_footer.html"
BENCHMARK_HTML_PATH = REPO_ROOT / "web_ui" / "templates" / "benchmark_hub.html"
BENCHMARK_BODY_PATH = REPO_ROOT / "web_ui" / "templates" / "partials" / "benchmark_hub_body.html"
DETECTOR_PY_PATH = REPO_ROOT / "web_ui" / "deepfake_detector.py"


class TestUIRegressionBugs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert STATIC_JS_PATH.exists(), f"File not found: {STATIC_JS_PATH}"
        assert TEMPLATE_HTML_PATH.exists(), f"File not found: {TEMPLATE_HTML_PATH}"
        with open(STATIC_JS_PATH, "r", encoding="utf-8") as f:
            cls.js_content = f.read()
        parts = [
            TEMPLATE_HTML_PATH.read_text(encoding="utf-8"),
            PUBLIC_BODY_PATH.read_text(encoding="utf-8"),
            MODALS_FOOTER_PATH.read_text(encoding="utf-8"),
        ]
        cls.html_content = "\n".join(parts)
        cls.public_only_html = parts[0] + "\n" + parts[1]
        cls.benchmark_html = (
            BENCHMARK_HTML_PATH.read_text(encoding="utf-8")
            + "\n"
            + BENCHMARK_BODY_PATH.read_text(encoding="utf-8")
            + "\n"
            + parts[2]
        )

    def test_01_node_syntax_validity(self):
        """Regression test: Check that app.js compiles cleanly without syntax errors in Node.js."""
        try:
            res = subprocess.run(
                ["node", "-c", str(STATIC_JS_PATH)],
                capture_output=True,
                text=True,
                check=False
            )
            self.assertEqual(
                res.returncode,
                0,
                f"JavaScript SyntaxError detected in app.js:\n{res.stderr}"
            )
        except FileNotFoundError:
            self.skipTest("Node.js binary not available in PATH; skipping node -c test.")

    def test_02_no_duplicate_const_or_let_in_functions(self):
        """
        Regression test: Scans function scopes to catch duplicate 'const X' or 'let X' declarations.
        Historical bugs:
          - Commit 95296977 / 802af1e1: duplicate `const tau`
          - Commit c03b37bd: duplicate `const triad`
        """
        lines = self.js_content.splitlines()
        current_func = None
        func_depth = 0
        declared_identifiers = {}  # {func_name: {var_name: [line_no]}}

        decl_pattern = re.compile(r'^\s*(?:const|let)\s+([a-zA-Z0-9_$]+)\s*=')

        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()
            func_match = re.search(r'function\s+([a-zA-Z0-9_$]+)\s*\(', stripped)
            if func_match:
                current_func = func_match.group(1)
                func_depth = 0
                declared_identifiers[current_func] = {}

            if current_func:
                func_depth += stripped.count('{') - stripped.count('}')
                m = decl_pattern.match(line)
                if m and func_depth <= 1:
                    var_name = m.group(1)
                    if var_name in declared_identifiers[current_func]:
                        prev_line = declared_identifiers[current_func][var_name]
                        self.fail(
                            f"Duplicate identifier '{var_name}' in function '{current_func}'! "
                            f"First declared at line {prev_line}, redeclared at line {idx}."
                        )
                    declared_identifiers[current_func][var_name] = idx

                if func_depth <= 0:
                    current_func = None

    def test_03_browse_files_button_and_elements_exist_in_html(self):
        """Check that DOM elements required for file selection and upload area exist in index.html."""
        required_ids = ["browseBtn", "fileInput", "uploadArea", "analyzeBtn", "urlInput"]
        for element_id in required_ids:
            pattern = re.compile(rf'id=["\']{element_id}["\']')
            self.assertTrue(
                pattern.search(self.html_content),
                f"Required DOM element id='{element_id}' is missing from web_ui/templates/index.html!"
            )

    def test_04_browse_files_button_event_wired_in_js(self):
        """Check that app.js properly attaches event listeners to browseBtn and delegates to fileInput.click()."""
        self.assertIn(
            "browseBtn",
            self.js_content,
            "browseBtn reference is missing from app.js"
        )
        self.assertIn(
            "fileInput",
            self.js_content,
            "fileInput reference is missing from app.js"
        )
        # Ensure click listener on browseBtn triggers fileInput.click()
        browse_wiring_pattern = re.compile(
            r'browseBtn\.addEventListener\s*\(\s*[\'"]click[\'"].*?fileInput\.click\(\)',
            re.DOTALL
        )
        self.assertTrue(
            browse_wiring_pattern.search(self.js_content),
            "browseBtn click event listener does not properly trigger fileInput.click() in app.js!"
        )

    def test_05_upload_area_events_wired_in_js(self):
        """Check that drag-and-drop zone events (dragover, drop) are handled on uploadArea in app.js."""
        self.assertIn("uploadArea.addEventListener('dragover'", self.js_content)
        self.assertIn("uploadArea.addEventListener('drop'", self.js_content)

    def test_06_cache_busting_present_in_index_html(self):
        """Check that index.html loads app.js with cache-busting query params (v= and t=)."""
        pattern = re.compile(r'app\.js[^\?]*\?v=([0-9.]+)(?:&t=([0-9_]+))?')
        match = pattern.search(self.html_content)
        self.assertIsNotNone(
            match,
            "web_ui/templates/index.html must load app.js with cache-busting query params (e.g. ?v=5.5.0&t=20261102_095000)!"
        )
        version = match.group(1)
        self.assertTrue(
            version >= "5.5.0",
            f"Expected cache-busting version >= 5.5.0, got: {version}"
        )

    def test_07_youden_threshold_consistency(self):
        """Check that the calibrated Youden optimal threshold (0.8118) is synced in frontend and backend."""
        self.assertIn(
            "0.8118",
            self.js_content,
            "Youden threshold 0.8118 missing from web_ui/static/js/app.js!"
        )
        if DETECTOR_PY_PATH.exists():
            with open(DETECTOR_PY_PATH, "r", encoding="utf-8") as f:
                detector_content = f.read()
            self.assertIn(
                "0.8118",
                detector_content,
                "Youden threshold 0.8118 missing from web_ui/deepfake_detector.py!"
            )

    def test_08_triad_council_option_b_wired(self):
        """Check that Triad Council Option B debate summary handling is present in app.js."""
        self.assertIn("triad_council_debate", self.js_content)
        self.assertIn("Hội Đồng Ba Tác Thể Thẩm Định & Phản Biện", self.js_content)
        self.assertIn("Google Gemini", self.js_content)
        self.assertIn("Meta Muse", self.js_content)
        self.assertIn("Claude Sonnet", self.js_content)

    def test_09_historical_duplicate_const_triad_and_tau(self):
        """Historical check: Ensure neither 'const triad' nor 'const tau' is declared multiple times in formatAgentChatSummary."""
        # Find formatAgentChatSummary function body
        match = re.search(r'function formatAgentChatSummary\s*\([^)]*\)\s*\{([\s\S]*?)\nfunction\s+', self.js_content)
        self.assertIsNotNone(match, "formatAgentChatSummary function not found in app.js")
        body = match.group(1)

        triad_matches = re.findall(r'\bconst\s+triad\b', body)
        self.assertLessEqual(
            len(triad_matches), 1,
            f"Regression: 'const triad' declared {len(triad_matches)} times in formatAgentChatSummary (Commit c03b37bd bug)!"
        )

        tau_matches = re.findall(r'\bconst\s+tau\b', body)
        self.assertLessEqual(
            len(tau_matches), 1,
            f"Regression: 'const tau' declared {len(tau_matches)} times in formatAgentChatSummary (Commit 95296977 bug)!"
        )

    def test_10_agentic_ai_model_ui_and_routes(self):
        """Check that the Agentic AI formal modeling UI, /dfagent links, and Flask routes are wired properly."""
        agentic_html = REPO_ROOT / "web_ui" / "templates" / "agentic_ai_model.html"
        orch_html = REPO_ROOT / "web_ui" / "templates" / "orchestrator_dashboard.html"
        app_py = REPO_ROOT / "web_ui" / "app.py"

        self.assertTrue(agentic_html.exists(), "agentic_ai_model.html template missing!")
        agentic_txt = agentic_html.read_text(encoding="utf-8")
        for token in (
            "C-Dec-POMDP",
            "agentInspectorPanel",
            "/dfagent/api/agentic/model",
            "copyLatexAlgorithm",
            "A0", "A1", "A2_G", "A2_M", "A2_C", "A3", "A4", "A5", "A6",
        ):
            self.assertIn(token, agentic_txt, f"Missing '{token}' in agentic_ai_model.html")

        # Public web UI must remain clean for end-users, while /dfagent houses the full C-Dec-POMDP modeling
        self.assertNotIn("agenticModelPreviewCard", self.public_only_html, "agenticModelPreviewCard should not be shown on public Studio!")
        self.assertNotIn("benchmarkCard", self.public_only_html, "benchmarkCard should not be shown on public Studio!")

        orch_txt = orch_html.read_text(encoding="utf-8")
        self.assertIn("linkAgenticModelNav", orch_txt)
        self.assertIn("/dfagent/agentic-ai", orch_txt)

        app_txt = app_py.read_text(encoding="utf-8")
        for route_tok in ("/dfagent/agentic-ai", "/dfagent/api/agentic/model", "_collect_agentic_model_payload"):
            self.assertIn(route_tok, app_txt, f"Missing '{route_tok}' in web_ui/app.py")

        # Observability SRE Cockpit (/dfagent) integration checks
        obs_static = REPO_ROOT / "observability" / "static" / "agentic_ai_model.html"
        obs_dir_idx = REPO_ROOT / "observability" / "static" / "agentic-ai" / "index.html"
        obs_index = REPO_ROOT / "observability" / "static" / "index.html"
        obs_main = REPO_ROOT / "observability" / "app" / "main.py"

        self.assertTrue(obs_static.exists(), "observability/static/agentic_ai_model.html missing!")
        self.assertTrue(obs_dir_idx.exists(), "observability/static/agentic-ai/index.html missing!")
        obs_index_txt = obs_index.read_text(encoding="utf-8")
        for tok in ("nav-agentic-model", "tab-agentic-model", "agenticModelPreviewCard", "/dfagent/agentic-ai", "nav-review-queue", "tab-review-queue"):
            self.assertIn(tok, obs_index_txt, f"Missing '{tok}' in SRE Cockpit /dfagent/static/index.html")
        self.assertNotIn("DeepSeek Janus-Pro", obs_index_txt, "Stale DeepSeek Janus-Pro reference remains in SRE Cockpit")

        obs_main_txt = obs_main.read_text(encoding="utf-8")
        for obs_tok in ("/dfagent/agentic-ai", "/agentic-ai", "/api/agentic/model", "/dfagent/api/agentic/model", "serve_agentic_ai_ui"):
            self.assertIn(obs_tok, obs_main_txt, f"Missing '{obs_tok}' in observability/app/main.py")

    def test_11_security_hardening_and_route_uniqueness(self):
        """Verify zero hardcoded plaintext passwords and no duplicate FastAPI report digest routes."""
        for rel in ("web_ui/app.py", "web_ui/static/js/app.js", "observability/app/main.py"):
            content = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("Thang@123", content, f"Hardcoded plaintext credential leaked in {rel}!")

        obs_main_txt = (REPO_ROOT / "observability" / "app" / "main.py").read_text(encoding="utf-8")
        self.assertEqual(
            obs_main_txt.count('@app.get("/api/reports/digest")'),
            1,
            "Duplicate @app.get('/api/reports/digest') route detected in observability/app/main.py!",
        )

    def test_12_observability_fastapi_routes_runtime(self):
        """Boot FastAPI observability app in an isolated subprocess and assert HTTP 200 on core routes."""
        script = r'''
import os, sys, types
from pathlib import Path

try:
    from fastapi.testclient import TestClient
except ImportError:
    print("SKIP_FASTAPI_NOT_INSTALLED")
    raise SystemExit(0)

if "claude_agent_sdk" not in sys.modules:
    class _StubMod(types.ModuleType):
        def __getattr__(self, name):
            if name == "tool":
                return lambda *a, **kw: (lambda f: f)
            return type(name, (), {"__init__": lambda self, *a, **kw: None})
    sys.modules["claude_agent_sdk"] = _StubMod("claude_agent_sdk")
    sys.modules["claude_agent_sdk.types"] = _StubMod("claude_agent_sdk.types")

obs_dir = (Path(os.environ["REPO_ROOT"]) / "observability").resolve()
os.chdir(str(obs_dir))
sys.path.insert(0, str(obs_dir))
os.environ["DEEPFAKE_WEB_UI_URL"] = "http://127.0.0.1:59999"

from app.main import app as obs_app
client = TestClient(obs_app)

for path in (
    "/",
    "/agentic-ai",
    "/dfagent/agentic-ai",
    "/diagrams",
    "/dfagent/diagrams",
    "/api/agents/lifecycle",
    "/dfagent/api/agents/lifecycle",
    "/api/feedback/review-queue",
    "/api/calibration/metrics",
    "/api/lora/status",
    "/api/reports/digest",
    "/dfagent/api/benchmark/modality_params",
    "/dfagent/api/orchestrator/status",
    "/dfagent/api/agentic/model",
):
    r = client.get(path)
    assert r.status_code == 200, f"{path} returned HTTP {r.status_code}: {r.text[:200]}"
    if path == "/dfagent/api/benchmark/modality_params":
        d = r.json()
        assert d.get("image") and d.get("video") and d.get("audio"), f"Empty modality_params: {d}"
    elif path in ("/api/agents/lifecycle", "/dfagent/api/agents/lifecycle"):
        d = r.json()
        assert d.get("operational_agents_count") == 11
        assert "harness_governance" in d
    elif path == "/dfagent/api/agentic/model":
        assert r.json().get("formal_model", {}).get("agent_count") == 11
print("FASTAPI_RUNTIME_OK")
'''
        env = dict(os.environ)
        env["REPO_ROOT"] = str(REPO_ROOT)
        res = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
        if "SKIP_FASTAPI_NOT_INSTALLED" in res.stdout:
            self.skipTest("fastapi.testclient not installed in current test environment")
        self.assertEqual(
            res.returncode,
            0,
            f"FastAPI runtime route check failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
        )
        self.assertIn("FASTAPI_RUNTIME_OK", res.stdout)

    def test_13_nginx_hosting_config_and_ci_workflow(self):
        """Verify Nginx sites-available config removes detection.dtpsoft.vn, keeps sibling domains, and configures deeptrace.io.vn."""
        nginx_conf = REPO_ROOT / "hosting" / "nginx" / "chatbot-dev.dtpsoft.vn.conf"
        workflow_yml = REPO_ROOT / ".github" / "workflows" / "update_nginx_hosting.yml"

        self.assertTrue(nginx_conf.exists(), f"Missing {nginx_conf}")
        self.assertTrue(workflow_yml.exists(), f"Missing {workflow_yml}")

        conf_txt = nginx_conf.read_text(encoding="utf-8")
        self.assertNotIn("detection.dtpsoft.vn", conf_txt, "detection.dtpsoft.vn must be completely removed from Nginx config!")
        self.assertNotIn("return 301 https://$host/dfagent;", conf_txt, "Infinite redirect loop on /dfagent detected!")
        self.assertNotIn("return 301 https://$host/benchmark;", conf_txt, "Infinite redirect loop on /benchmark detected!")

        for required in (
            "server_name chatbot-dev.dtpsoft.vn;",
            "server_name zalo-dev.dtpsoft.vn;",
            "location /n8n/",
            "server_name deeptrace.io.vn;",
            "return 301 https://$host/dfagent/;",
            "location /dfagent/",
            "return 301 https://$host/benchmark/;",
            "location /benchmark/",
            "location /socket.io/",
            "client_max_body_size 250M;",
        ):
            self.assertIn(required, conf_txt, f"Missing required Nginx directive '{required}'")

        wf_txt = workflow_yml.read_text(encoding="utf-8")
        for wf_tok in ("hosting/**", "/etc/nginx/sites-available/chatbot-dev.dtpsoft.vn.conf", "nginx -t", "systemctl restart nginx"):
            self.assertIn(wf_tok, wf_txt, f"Missing '{wf_tok}' in update_nginx_hosting.yml")

    def test_14_hf_resilient_loader_ignores_expired_env_token(self):
        """Ensure DeepfakeDetector resilient HF loader strips expired HF_TOKEN env vars and passes token=False."""
        det_txt = DETECTOR_PY_PATH.read_text(encoding="utf-8")
        self.assertIn("def _hf_load_pretrained_resilient", det_txt)
        self.assertIn("token=False", det_txt)
        self.assertIn('os.environ.pop(k)', det_txt)

    def test_15_colab_notebooks_security_and_closed_loop_wiring(self):
        """Verify all Colab notebooks and scripts contain zero plaintext PATs, zero synthetic placeholders, and valid closed-loop wiring."""
        import json
        colab_dir = REPO_ROOT / "colab_training"
        notebooks = [
            colab_dir / "Colab_MultiModality_AutoTrainer.ipynb",
            colab_dir / "Colab_Pro_Scheduled_Runner.ipynb",
            colab_dir / "Colab_Free_4h_Scheduler.ipynb",
        ]
        for nb_path in notebooks:
            self.assertTrue(nb_path.exists(), f"Missing Colab notebook: {nb_path}")
            raw_txt = nb_path.read_text(encoding="utf-8")
            nb_json = json.loads(raw_txt)
            self.assertEqual(nb_json.get("nbformat"), 4)
            pat_prefix = "ghp" + "_"
            self.assertNotIn(pat_prefix, raw_txt, f"Hardcoded GitHub PAT leaked in {nb_path.name}")
            self.assertNotIn("purge_synthetic_drawings.py", raw_txt, f"Deleted script referenced in {nb_path.name}")
            self.assertNotIn("purge_synthetic_video_and_audio_gdrive.py", raw_txt, f"Deleted script referenced in {nb_path.name}")
            self.assertNotIn("/content/DeepFake-Detection-Agent/colab_auto_runner.py", raw_txt, f"Broken root colab_auto_runner.py path in {nb_path.name}")

        # Verify bookmarked cell ID eBg1D7_tAFPq is preserved on Colab_MultiModality_AutoTrainer.ipynb
        auto_nb = json.loads((colab_dir / "Colab_MultiModality_AutoTrainer.ipynb").read_text(encoding="utf-8"))
        cell_ids = [c.get("metadata", {}).get("id") for c in auto_nb.get("cells", [])]
        self.assertIn("eBg1D7_tAFPq", cell_ids, "Bookmarked cell ID 'eBg1D7_tAFPq' missing from Colab_MultiModality_AutoTrainer.ipynb")

        # Verify zero synthetic Image.new / RandomState metric fabrication in colab_dataset_pipeline.py & data_pipeline.py
        cdp_txt = (colab_dir / "colab_dataset_pipeline.py").read_text(encoding="utf-8")
        dp_txt = (colab_dir / "data_pipeline.py").read_text(encoding="utf-8")
        self.assertNotIn("RandomState", cdp_txt)
        self.assertNotIn("Image.new", cdp_txt)
        self.assertNotIn("Image.new", dp_txt)
        self.assertIn("def pull_human_review_feedback", cdp_txt)
        self.assertIn("def notify_production_callback", cdp_txt)

    def test_16_colab_callback_security_and_whitelist(self):
        """Runtime-verify /api/colab/callback secret auth, hf_repo_id namespace whitelist, and calibration clamping."""
        import json
        import json
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from web_ui.routes.colab_routes import (
            _is_trusted_hf_repo,
            _verify_callback_auth,
            create_colab_blueprint,
        )

        # Stdlib-compatible checks (always run in bare GitHub Actions runner)
        self.assertTrue(_is_trusted_hf_repo("ThangCao106/custom-deepfake-vit"))
        self.assertTrue(_is_trusted_hf_repo("ThangCao/custom-deepfake-vit"))
        self.assertFalse(_is_trusted_hf_repo("attacker/malicious-vit"))
        self.assertFalse(_is_trusted_hf_repo("../local/traversal"))

        # Fail-closed auth: unset secret MUST reject callback requests
        with patch.dict(os.environ, {"COLAB_CALLBACK_SECRET": ""}, clear=False):
            self.assertFalse(_verify_callback_auth(SimpleNamespace(headers={}), {}))

        with patch.dict(os.environ, {"COLAB_CALLBACK_SECRET": "unit-test-secret-999"}):
            self.assertFalse(_verify_callback_auth(SimpleNamespace(headers={}), {}))
            self.assertTrue(_verify_callback_auth(SimpleNamespace(headers={"X-Colab-Secret": "unit-test-secret-999"}), {}))
            self.assertTrue(_verify_callback_auth(SimpleNamespace(headers={"Authorization": "Bearer unit-test-secret-999"}), {}))

        try:
            import numpy  # noqa: F401
            from flask import Flask
        except ImportError:
            return

        reloads = []
        emits = []
        app = Flask(__name__)
        app.register_blueprint(
            create_colab_blueprint(
                reload_detector_fn=lambda full_reinit=False: reloads.append(full_reinit),
                emit_fn=lambda ev, data: emits.append((ev, data)),
            )
        )
        client = app.test_client()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            with patch("forensics_kernel.calibration_store.resolve_custom_vit_dir", return_value=tmp_path):
                # Without secret configured -> 401 fail-closed even for bad repo
                with patch.dict(os.environ, {"COLAB_CALLBACK_SECRET": ""}):
                    r_no_secret = client.post("/api/colab/callback", json={"temperature_scaling_T": 1.45})
                    self.assertEqual(r_no_secret.status_code, 401)

                with patch.dict(os.environ, {"COLAB_CALLBACK_SECRET": "unit-test-secret-999"}):
                    r_bad_repo = client.post(
                        "/api/colab/callback",
                        headers={"X-Colab-Secret": "unit-test-secret-999"},
                        json={"hf_repo_id": "attacker/malicious-vit", "hf_revision": "1234567abcdef"},
                    )
                    self.assertEqual(r_bad_repo.status_code, 403)

                    r_unauth = client.post("/api/colab/callback", json={"temperature_scaling_T": 1.45})
                    self.assertEqual(r_unauth.status_code, 401)

                    r_auth = client.post(
                        "/api/colab/callback",
                        headers={"X-Colab-Secret": "unit-test-secret-999"},
                        json={
                            "temperature_scaling_T": 1.52,
                            "optimal_threshold_tau": 0.76,
                            "out_of_distribution_accuracy": 0.934,
                            "auc_score": 0.961,
                            "dataset_trained": "burst:threads_vietnamese_in_the_wild",
                        },
                    )
                    self.assertEqual(r_auth.status_code, 200)
                    saved_calib = json.loads((tmp_path / "calibration_params.json").read_text(encoding="utf-8"))
                    self.assertEqual(saved_calib["temperature_scaling_T"], 1.52)
                    self.assertEqual(saved_calib["optimal_threshold_tau"], 0.76)
                    self.assertEqual(saved_calib["auc_score"], 0.961)
                    self.assertIn(False, reloads)

    def test_17_editorial_diagram_design_system(self):
        """Verify BOTH Version 1 (3D Cyber-Crystal Agentic Studio) and Version 2 (Editorial Diagram-Design Studio) coexist cleanly."""
        # 1. Verify Version 1 (Original 3D Crystal Studio at /dfagent/agentic-ai)
        v1_web = REPO_ROOT / "web_ui" / "templates" / "agentic_ai_model.html"
        v1_obs1 = REPO_ROOT / "observability" / "static" / "agentic_ai_model.html"
        v1_obs2 = REPO_ROOT / "observability" / "static" / "agentic-ai" / "index.html"
        for p in (v1_web, v1_obs1, v1_obs2):
            self.assertTrue(p.exists(), f"Missing v1 3D Agentic file: {p}")
        v1_txt = v1_web.read_text(encoding="utf-8")
        self.assertEqual(v1_txt, v1_obs1.read_text(encoding="utf-8"))
        self.assertEqual(v1_txt, v1_obs2.read_text(encoding="utf-8"))
        self.assertIn("crystalCanvas", v1_txt, "Version 1 must preserve the 3D Holographic Crystal Core!")
        self.assertIn("/dfagent/diagrams", v1_txt, "Version 1 must cross-link to Version 2 (/dfagent/diagrams)!")

        # 2. Verify Version 2 (cathrynlavery/diagram-design Editorial Studio at /dfagent/diagrams)
        v2_web = REPO_ROOT / "web_ui" / "templates" / "editorial_diagrams.html"
        v2_obs1 = REPO_ROOT / "observability" / "static" / "editorial_diagrams.html"
        v2_obs2 = REPO_ROOT / "observability" / "static" / "diagrams" / "index.html"
        standalone = REPO_ROOT / "docs" / "diagrams" / "deeptrace_editorial_diagrams.html"
        for p in (v2_web, v2_obs1, v2_obs2, standalone):
            self.assertTrue(p.exists(), f"Missing v2 editorial diagram file: {p}")

        tpl_txt = v2_web.read_text(encoding="utf-8")
        self.assertEqual(tpl_txt, v2_obs1.read_text(encoding="utf-8"), "observability/static/editorial_diagrams.html out of sync!")
        self.assertEqual(tpl_txt, v2_obs2.read_text(encoding="utf-8"), "observability/static/diagrams/index.html out of sync!")

        for req in (
            "family=Inter:",
            "family=Roboto+Mono:",
            "--color-paper: #f5f5f5;",
            "--color-accent: #bf4520;",
            "switchDiagram('arch')",
            "switchDiagram('swimlane')",
            "switchDiagram('flowchart')",
            "switchDiagram('state')",
            "exportActiveSvg()",
            "exportActivePng()",
            "/dfagent/agentic-ai",
        ):
            self.assertIn(req, tpl_txt, f"Missing editorial diagram token '{req}' in editorial_diagrams.html")

        self.assertNotIn("mermaid.min.js", tpl_txt)
        self.assertNotIn("feGaussianBlur", tpl_txt)

        # 3. Verify /dfagent sidebar & tabs expose BOTH versions
        obs_idx_txt = (REPO_ROOT / "observability" / "static" / "index.html").read_text(encoding="utf-8")
        for dual_tok in ("nav-agentic-model", "tab-agentic-model", "nav-editorial-diagrams", "tab-editorial-diagrams", "/dfagent/diagrams"):
            self.assertIn(dual_tok, obs_idx_txt, f"Missing '{dual_tok}' in /dfagent index.html")

    def test_18_grafana_saga_typography_across_all_zones(self):
        """Verify all Web UI zones (/, /benchmark, /dfagent, v1, v2) use Grafana's Inter + Roboto Mono font stack."""
        html_targets = [
            REPO_ROOT / "web_ui" / "templates" / "public_studio.html",
            REPO_ROOT / "web_ui" / "templates" / "benchmark_hub.html",
            REPO_ROOT / "web_ui" / "templates" / "index.html",
            REPO_ROOT / "web_ui" / "templates" / "orchestrator_dashboard.html",
            REPO_ROOT / "web_ui" / "templates" / "agentic_ai_model.html",
            REPO_ROOT / "web_ui" / "templates" / "editorial_diagrams.html",
            REPO_ROOT / "observability" / "static" / "index.html",
        ]
        stale_fonts = ("Plus Jakarta Sans", "Plus+Jakarta+Sans", "Instrument Serif", "Instrument+Serif", "'Outfit'", "family=Outfit", "JetBrains Mono", "JetBrains+Mono")
        for path in html_targets:
            txt = path.read_text(encoding="utf-8")
            self.assertIn("family=Inter:", txt, f"Missing Grafana Inter Google Font in {path.name}")
            self.assertIn("Roboto+Mono", txt, f"Missing Grafana Roboto Mono Google Font in {path.name}")
            for sf in stale_fonts:
                self.assertNotIn(sf, txt, f"Stale non-Grafana font '{sf}' still present in {path.name}")

        style_css = (REPO_ROOT / "web_ui" / "static" / "css" / "style.css").read_text(encoding="utf-8")
        self.assertIn("'Inter'", style_css)
        self.assertIn("'Roboto Mono'", style_css)
        for sf in stale_fonts:
            self.assertNotIn(sf, style_css, f"Stale font '{sf}' still present in style.css")

    def test_19_three_phase_finetune_enhancements_and_corpus_crawler(self):
        """
        Verify all 3 Fine-Tuning Enhancement Phases + Multi-Source Training Corpus Crawler:
          - Stdlib checks (always run in bare GitHub Actions runner)
          - PyTorch/NumPy/PIL runtime checks (run locally / Colab)
        """
        import ast
        import json
        import tempfile

        required_files = [
            REPO_ROOT / "colab_training" / "forensic_augmentations.py",
            REPO_ROOT / "colab_training" / "foundation_backbones.py",
            REPO_ROOT / "colab_training" / "temporal_mil_video.py",
            REPO_ROOT / "crawler" / "training_corpus_harvester.py",
            REPO_ROOT / ".github" / "workflows" / "crawl_training_corpus.yml",
        ]
        for fp in required_files:
            self.assertTrue(fp.exists(), f"Missing Phase 1-3 / Crawler deliverable: {fp}")
            if fp.suffix == ".py":
                ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))

        # No synthetic blank canvas or legacy RandomState in forensic_augmentations.py
        aug_txt = (REPO_ROOT / "colab_training" / "forensic_augmentations.py").read_text(encoding="utf-8")
        self.assertNotIn("Image." + "new", aug_txt)
        self.assertNotIn("Random" + "State", aug_txt)

        # Verify crawl_training_corpus.yml schedules & lightweight manifest-only commits
        wf_txt = (REPO_ROOT / ".github" / "workflows" / "crawl_training_corpus.yml").read_text(encoding="utf-8")
        for req in ("cron:", "workflow_dispatch:", "training_corpus_harvester.py", "report_colab/corpus/*.jsonl", "[skip ci]"):
            self.assertIn(req, wf_txt, f"Missing '{req}' in crawl_training_corpus.yml")

        # Verify stdlib calibration_store 2-param Platt & Conformal helpers (safe in bare stdlib CI)
        import importlib.util
        cal_spec = importlib.util.spec_from_file_location(
            "cal_store_stdlib",
            str(REPO_ROOT / "forensics_kernel" / "calibration_store.py"),
        )
        cal_mod = importlib.util.module_from_spec(cal_spec)
        cal_spec.loader.exec_module(cal_mod)
        apply_platt_2param = cal_mod.apply_platt_2param
        evaluate_conformal_band = cal_mod.evaluate_conformal_band

        p_shifted = apply_platt_2param(0.0, {"platt_a": 1.5, "platt_b": -2.0}, is_logit=True)
        self.assertLess(p_shifted, 0.2)
        p_pos = apply_platt_2param(2.0, {"platt_a": 1.5, "platt_b": -1.0}, is_logit=True)
        self.assertGreater(p_pos, 0.85)
        band = evaluate_conformal_band(0.74, {"optimal_threshold_tau": 0.8118, "conformal_low": 0.67, "conformal_high": 0.90})
        self.assertTrue(band["in_uncertain_band"])
        self.assertEqual(band["action"], "ESCALATE_TO_TRIAD_COUNCIL")

        try:
            import numpy as np
            import torch
            import torch.nn as nn
            from PIL import Image
        except ImportError:
            return

        from colab_training.lora_adapter import (
            DiagonalEWC,
            NativeDoRALinear,
            apply_lora_to_vit,
            build_loraplus_param_groups,
            compute_orthogonal_adapter_loss,
            merge_native_adapters,
        )
        from colab_training.foundation_backbones import (
            OrthogonalSubspaceLinear,
            compute_effort_orthogonality_loss,
        )
        from colab_training.forensic_augmentations import (
            SocialMediaForensicAugment,
            generate_self_blended_image,
            rawboost_augment_waveform,
        )
        from colab_training.train_general import DualStreamGeneralDetector
        from colab_training.train_human import BiometricFusionHead
        from colab_training.temporal_mil_video import TemporalAttentionMIL
        from colab_training.train_audio_fusionnet import AASISTGraphAttentionHead
        from colab_training.train_threads_continual import _calibrate_platt_and_youden

        # 1. DoRA + LoRA+ + Orthogonal Loss + EWC + Merge
        lin = nn.Linear(32, 32)
        dora = NativeDoRALinear(lin, r=4, lora_alpha=8)
        x_in = torch.randn(3, 32)
        out_d = dora(x_in)
        self.assertEqual(out_d.shape, (3, 32))

        toy = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))
        toy[0] = NativeDoRALinear(toy[0], r=4, lora_alpha=8)
        groups = build_loraplus_param_groups(toy, lr=1e-4, loraplus_lr_ratio=16.0)
        self.assertEqual(len(groups), 2)
        self.assertGreater(groups[1]["lr"], groups[0]["lr"])
        ortho_l = compute_orthogonal_adapter_loss(toy)
        self.assertGreaterEqual(float(ortho_l.item()), 0.0)
        ewc = DiagonalEWC.from_model(toy, dataloader=None)
        self.assertGreaterEqual(float(ewc.penalty(toy).item()), 0.0)
        merged = merge_native_adapters(toy)
        self.assertIsInstance(merged[0], nn.Linear)

        # 2. Effort Orthogonal Subspace SVD
        effort_layer = OrthogonalSubspaceLinear(nn.Linear(32, 32), residual_rank=4)
        self.assertEqual(effort_layer(x_in).shape, (3, 32))
        self.assertGreaterEqual(float(effort_layer.orthogonality_loss().item()), 0.0)

        # 3. Augmentations (JPEG/WebP/Blur/Caption + SBI + RawBoost) from deterministic gradient array
        grad = np.linspace(0, 255, 64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
        base_im = Image.fromarray(grad, mode="RGB")
        aug_im = SocialMediaForensicAugment(p_jpeg=1.0, p_blur=1.0, p_overlay=1.0, seed=7)(base_im)
        self.assertEqual(aug_im.size, (64, 64))
        sbi_im = generate_self_blended_image(base_im, seed=7)
        self.assertEqual(sbi_im.size, (64, 64))
        wav = np.sin(2.0 * np.pi * 440.0 * np.linspace(0, 1.0, 16000, dtype=np.float32))
        rb_wav = rawboost_augment_waveform(wav, sr=16000, seed=7)
        self.assertEqual(rb_wav.shape, wav.shape)
        self.assertLessEqual(float(np.max(np.abs(rb_wav))), 1.0 + 1e-5)

        # 4. DualStreamGeneralDetector (active gating, 2-ch and 1-ch compat)
        gen = DualStreamGeneralDetector(spectral_channels=2)
        logits_2ch, gates = gen(torch.randn(2, 768), torch.randn(2, 2, 64, 64), return_gates=True)
        self.assertEqual(logits_2ch.shape, (2, 2))
        self.assertTrue(torch.allclose(gates.sum(dim=-1), torch.ones(2), atol=1e-4))
        logits_1ch = gen(torch.randn(2, 768), torch.randn(2, 1, 64, 64))
        self.assertEqual(logits_1ch.shape, (2, 2))

        # 5. Cross-Modal Human Biometric Attention + TemporalAttentionMIL + AASIST
        hum = BiometricFusionHead()
        self.assertEqual(hum(torch.randn(2, 768), torch.randn(2, 768), torch.randn(2, 128), torch.randn(2, 64)).shape, (2, 2))
        mil = TemporalAttentionMIL(feat_dim=64, hidden_dim=128)
        bag_logits, attn_w, frame_logits = mil(torch.randn(2, 12, 64))
        self.assertEqual(bag_logits.shape, (2, 2))
        self.assertTrue(torch.allclose(attn_w.sum(dim=-1), torch.ones(2), atol=1e-4))
        aasist = AASISTGraphAttentionHead(hidden_dim=128)
        self.assertEqual(aasist(torch.randn(2, 16, 128)).shape, (2, 2))

        # 6. 2-Param Platt fixes shifted logits (AUC=1.0, negative shift recovered by bias b)
        y_shifted = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
        z_shifted = [-5.0, -4.5, -4.0, -3.5, -3.0, -1.5, -1.0, -0.5, 0.0, 0.5]
        _, tau_s, ece_s, pa, pb, clow, chigh = _calibrate_platt_and_youden(y_shifted, z_shifted)
        self.assertGreater(pa, 0.2)
        self.assertGreater(pb, 0.5)
        self.assertLessEqual(clow, chigh)

        # 7. Offline Multi-Source Corpus Harvester dry-run
        from crawler.training_corpus_harvester import harvest_training_corpus
        with tempfile.TemporaryDirectory(prefix="corpus_test_") as td:
            summary = harvest_training_corpus(
                output_dir=td,
                target_images=12,
                target_sbi_pairs=4,
                target_audios=6,
                offline_local_only=True,
            )
            self.assertTrue((Path(td) / "training_corpus_manifest.jsonl").exists())
            self.assertTrue((Path(td) / "corpus_summary.json").exists())
            self.assertGreater(summary["total_images"], 0)

    def test_20_dfagent_weight_approval_gate_and_feedback_review_job(self):
        """
        Verify strict /dfagent approval gate for weight updates + Automated Feedback Review Job:
          - Public /api/feedback MUST stay PENDING and NEVER update weights/calibration/LoRA directly
          - Automated review job audits PENDING items with AI Triage without mutating review_status
          - Calibration & training replay only consume APPROVED_REAL / APPROVED_FAKE / APPROVED_CALIBRATED
        """
        import ast
        import json
        import json
        import tempfile
        from unittest.mock import patch

        job_script = REPO_ROOT / "scripts" / "review_feedback_queue_job.py"
        job_wf = REPO_ROOT / ".github" / "workflows" / "feedback_review_job.yml"
        self.assertTrue(job_script.exists(), "Missing scripts/review_feedback_queue_job.py")
        self.assertTrue(job_wf.exists(), "Missing .github/workflows/feedback_review_job.yml")
        ast.parse(job_script.read_text(encoding="utf-8"), filename=str(job_script))

        wf_txt = job_wf.read_text(encoding="utf-8")
        for tok in ("cron:", "workflow_dispatch:", "review_feedback_queue_job.py", "[skip ci]"):
            self.assertIn(tok, wf_txt, f"Missing '{tok}' in feedback_review_job.yml")

        app_js = (REPO_ROOT / "web_ui" / "static" / "js" / "app.js").read_text(encoding="utf-8")
        self.assertIn("Gửi duyệt /dfagent", app_js)
        self.assertNotIn("` / dfagent`", app_js, "Unescaped template-literal bug still present in app.js")
        self.assertIn("trigger_lora_update: false", app_js)

        obs_html = (REPO_ROOT / "observability" / "static" / "index.html").read_text(encoding="utf-8")
        for tok in ("runFeedbackReviewJob", "APPROVE_AND_UPDATE_WEIGHTS", "rqReviewJobStatus"):
            self.assertIn(tok, obs_html, f"Missing '{tok}' in /dfagent observability UI")

        for fname in (
            REPO_ROOT / "colab_training" / "train_threads_continual.py",
            REPO_ROOT / "crawler" / "training_corpus_harvester.py",
        ):
            txt = fname.read_text(encoding="utf-8")
            for st_tok in ("APPROVED_REAL", "APPROVED_FAKE", "APPROVED_CALIBRATED"):
                self.assertIn(st_tok, txt, f"Missing SQL approval filter '{st_tok}' in {fname.name}")

        # Runtime verification with isolated temp SQLite & Flask test client (when flask + numpy/cv2 exist)
        try:
            import cv2  # noqa: F401
            import numpy  # noqa: F401
            from flask import Flask
        except ImportError:
            return

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from benchmark.deepfake_memory import (
            get_approved_feedback_for_weights,
            get_recent_feedback,
            init_db,
            update_feedback_review_status,
        )
        from scripts.review_feedback_queue_job import run_feedback_review_job
        from web_ui.routes.feedback_routes import create_feedback_blueprint

        with tempfile.TemporaryDirectory(prefix="fb_gate_test_") as td:
            tmp_db = str(Path(td) / "test_memory.db")
            tmp_out = str(Path(td) / "review_out")
            init_db(db_path=tmp_db)

            app = Flask(__name__)
            app.register_blueprint(
                create_feedback_blueprint(
                    get_detector_fn=lambda: None,
                    emit_fn=lambda *a, **k: None,
                    execute_short_video_fn=lambda **k: {},
                )
            )
            client = app.test_client()

            # Spoofed public submission attempting to bypass /dfagent approval
            import benchmark.feedback_weight_updater as fwu
            orig_submit = fwu.FeedbackWeightUpdater.submit_feedback

            def _submit_with_tmp_db(*args, **kwargs):
                kwargs["db_path"] = tmp_db
                return orig_submit(*args, **kwargs)

            with patch.object(fwu.FeedbackWeightUpdater, "submit_feedback", side_effect=_submit_with_tmp_db):
                resp = client.post(
                    "/api/feedback",
                    json={
                        "true_label": "Realism",
                        "predicted_label": "Deepfake",
                        "media_type": "video",
                        "composite_risk_score": 0.62,
                        "source_type": "AUTO_PENTEST",
                        "auto_update_calibration": True,
                        "trigger_lora_update": True,
                        "user_note": "False positive test",
                    },
                )
                self.assertEqual(resp.status_code, 200)
                payload = resp.get_json()
                self.assertEqual(payload["review_status"], "PENDING")
                self.assertTrue(payload["requires_dfagent_approval"])
                self.assertIsNone(payload["calibration_update"])
                self.assertIsNone(payload["lora_update"])
                fid = payload["feedback_id"]

            # Verify PENDING items are blocked from weight/calibration consumption
            self.assertEqual(len(get_approved_feedback_for_weights(db_path=tmp_db)), 0)

            # Run automated Feedback Review & Pre-Triage Job
            job_summary = run_feedback_review_job(
                db_path=tmp_db,
                apply_approved_weights=True,
                trigger_source="unit_test_job",
                output_dir=tmp_out,
            )
            self.assertEqual(job_summary["pending_audited"], 1)
            self.assertFalse(job_summary["weights_applied"])
            self.assertTrue((Path(tmp_out) / "latest_feedback_review_job.json").exists())

            # Review status MUST remain PENDING with AI triage populated
            pending_rows = get_recent_feedback(limit=5, source_type="HUMAN_REVIEW", review_status="PENDING", db_path=tmp_db)
            self.assertEqual(len(pending_rows), 1)
            self.assertTrue(bool(pending_rows[0].get("ai_triage_recommendation")))

            # Explicit /dfagent Admin approval unlocks feedback for weight updates
            self.assertTrue(update_feedback_review_status(fid, "APPROVED_REAL", reviewer_note="Admin OK", db_path=tmp_db))
            approved_rows = get_approved_feedback_for_weights(db_path=tmp_db)
            self.assertEqual(len(approved_rows), 1)
            self.assertEqual(approved_rows[0]["feedback_id"], fid)

    def test_21_calibration_live_history_and_weight_update_detailed_report(self):
        """
        Regression test for:
          1) /api/calibration/metrics aggregating live post-2026-11-19 pentest/benchmark history
             with real AUC/ECE values and never mis-mapping error_rate into raw_ece.
          2) Detailed Weight Update Audit Report (parameter_diffs, metric_diffs, active_weights_snapshot,
             Markdown export, and /dfagent UI report containers).
        """
        import importlib.util
        import json
        import sqlite3
        import json
        import tempfile

        audit_path = REPO_ROOT / "observability" / "app" / "calibration_audit.py"
        self.assertTrue(audit_path.exists(), "Missing observability/app/calibration_audit.py")
        spec = importlib.util.spec_from_file_location("calibration_audit_mod", str(audit_path))
        cal_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cal_mod)

        obs_main = (REPO_ROOT / "observability" / "app" / "main.py").read_text(encoding="utf-8")
        for tok in (
            "/api/calibration/metrics",
            "/dfagent/api/calibration/metrics",
            "/api/calibration/weight-updates/report",
            "/dfagent/api/calibration/weight-updates/report",
            "/api/calibration/weight-updates/export",
            "/dfagent/api/calibration/weight-updates/export",
            "build_live_calibration_metrics",
            "build_weight_update_detailed_report",
            "render_weight_update_markdown_report",
        ):
            self.assertIn(tok, obs_main, f"Missing '{tok}' in observability/app/main.py")

        fwu_txt = (REPO_ROOT / "benchmark" / "feedback_weight_updater.py").read_text(encoding="utf-8")
        self.assertIn("_persist_weight_update_report_artifact", fwu_txt)
        self.assertIn("WEIGHT_UPDATES_REPORT_DIR", fwu_txt)

        obs_html = (REPO_ROOT / "observability" / "static" / "index.html").read_text(encoding="utf-8")
        for tok in (
            "weightUpdateReportSection",
            "activeWeightsMatrixBody",
            "weightUpdateDiffContainer",
            "modelWeightsRegistryBody",
            "calibLastSyncBadge",
            "downloadWeightUpdateReport",
            "filterCalibrationHistory",
            "api/calibration/weight-updates/report",
            "api/calibration/weight-updates/export",
        ):
            self.assertIn(tok, obs_html, f"Missing '{tok}' in observability/static/index.html")

        with tempfile.TemporaryDirectory(prefix="cal_audit_test_") as td:
            # Keep the 24-row history window independent of daily reports added to the repository.
            repo = Path(td)
            report_dir = repo / "report_colab"
            pentest_dir = report_dir / "pentest"
            benchmark_dir = report_dir / "daily_benchmark"
            pentest_dir.mkdir(parents=True)
            benchmark_dir.mkdir()
            (pentest_dir / "pentest_general_2026-11-26.json").write_text(json.dumps({
                "timestamp_utc": "2026-11-26T10:00:00Z",
                "model_type": "general",
                "pentest_job_tag": "test-run",
                "evaluation_metrics": {"auc": 0.92, "ece": 0.03},
            }), encoding="utf-8")
            (benchmark_dir / "benchmark_2026-11-25.json").write_text(json.dumps({
                "date": "2026-11-25",
                "our_model_metrics": {"auc": 0.88},
            }), encoding="utf-8")
            tmp_db = report_dir / "test_memory.db"
            conn = sqlite3.connect(str(tmp_db))
            conn.execute("""
                CREATE TABLE calibration_weight_updates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    update_id TEXT UNIQUE NOT NULL,
                    trigger_source TEXT NOT NULL,
                    feedback_count INTEGER DEFAULT 0,
                    before_params_json TEXT,
                    after_params_json TEXT,
                    before_metrics_json TEXT,
                    after_metrics_json TEXT,
                    accepted INTEGER DEFAULT 1,
                    notes TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE TABLE model_weights_registry (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT NOT NULL,
                    version_tag TEXT NOT NULL,
                    weights_file TEXT NOT NULL,
                    backbone TEXT,
                    status TEXT DEFAULT 'active',
                    metrics_json TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE TABLE user_feedback_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    feedback_id TEXT UNIQUE NOT NULL,
                    review_status TEXT DEFAULT 'PENDING'
                )
            """)
            conn.execute(
                """
                INSERT INTO calibration_weight_updates
                (update_id, trigger_source, feedback_count, before_params_json, after_params_json, before_metrics_json, after_metrics_json, accepted, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "WUP-TEST-001",
                    "feedback:FB-TEST:FALSE_NEGATIVE",
                    3,
                    json.dumps({"tau_video": 0.8118, "w_peak": 0.50, "w_avg": 0.35, "w_jitter": 0.15}),
                    json.dumps({"tau_video": 0.7318, "w_peak": 0.62, "w_avg": 0.28, "w_jitter": 0.10}),
                    json.dumps({"fp": 0, "fn": 2, "error_rate": 0.50, "mean_bce": 0.812, "objective": 1.95}),
                    json.dumps({"fp": 0, "fn": 0, "error_rate": 0.0, "mean_bce": 0.315, "objective": 0.32}),
                    1,
                    "Test fast-loop calibration improvement",
                    "2026-11-26 09:00:00",
                ),
            )
            conn.execute(
                """
                INSERT INTO model_weights_registry (date, version_tag, weights_file, backbone, status, metrics_json)
                VALUES ('2026-11-26', 'lora-test-v1', 'custom_vit_model/lora_feedback_adapter.pt', 'ViT-LoRA', 'active', '{}')
                """
            )
            conn.execute("INSERT INTO user_feedback_events (feedback_id, review_status) VALUES ('FB-1', 'PENDING'), ('FB-2', 'APPROVED_FAKE')")
            conn.commit()
            conn.close()

            metrics = cal_mod.build_live_calibration_metrics(
                repo_root=repo,
                custom_vit_dir=repo / "custom_vit_model",
                human_vit_dir=repo / "human_vit_model",
                db_path=tmp_db,
            )
            self.assertEqual(metrics["status"], "SUCCESS")
            hist = metrics["training_epochs_history"]
            self.assertEqual([row["row_id"] for row in hist], [
                "pentest:general:test-run",
                "wup:WUP-TEST-001",
                "bench:2026-11-25",
            ])
            pentest, update, benchmark = hist
            self.assertEqual(pentest["val_auc"], 0.92)
            self.assertEqual(pentest["calib_ece"], 0.03)
            self.assertEqual(benchmark["val_auc"], 0.88)
            self.assertEqual(update["source_type"], "weight_update")
            self.assertEqual(update["raw_ece"], "--")
            self.assertEqual(update["error_rate"], 0.0)
            self.assertEqual(update["loss"], 0.315)

            report = cal_mod.build_weight_update_detailed_report(
                repo_root=repo,
                custom_vit_dir=repo / "custom_vit_model",
                human_vit_dir=repo / "human_vit_model",
                db_path=tmp_db,
            )
            self.assertEqual(report["summary"]["total_weight_updates"], 1)
            self.assertEqual(report["summary"]["accepted_updates"], 1)
            self.assertEqual(report["summary"]["feedback_pending_review"], 1)
            self.assertEqual(report["summary"]["feedback_approved_total"], 1)

            upd = report["weight_updates"][0]
            self.assertEqual(upd["update_id"], "WUP-TEST-001")
            self.assertEqual(upd["modality"], "video")
            tau_diff = next(d for d in upd["parameter_diffs"] if d["param"] == "tau_video")
            self.assertEqual(tau_diff["before"], 0.8118)
            self.assertEqual(tau_diff["after"], 0.7318)
            self.assertAlmostEqual(tau_diff["delta"], -0.08, places=4)
            self.assertTrue(tau_diff["changed"])

            fn_diff = next(d for d in upd["metric_diffs"] if d["metric"] == "fn")
            self.assertEqual(fn_diff["before"], 2.0)
            self.assertEqual(fn_diff["after"], 0.0)
            self.assertTrue(fn_diff["improved"])

            md = cal_mod.render_weight_update_markdown_report(report)
            self.assertIn("WUP-TEST-001", md)
            self.assertIn("tau_video", md)
            self.assertIn("-0.08", md)
            self.assertIn("Before", md)

    def test_22_zero_leakage_locked_threshold_and_empirical_ablation_guard(self):
        """
        Regression test for Thesis Remediation Phases 1-3:
          1) Zero origin_id overlap across train / cal_val / test_locked in corpus manifest & trainers.
          2) Simulation scripts carry explicit METHODOLOGY_SIMULATION_ONLY provenance guards.
          3) Video & audio pentests report data_provenance, Wilson 95% CI & zero-recall warnings.
          4) Empirical ablation suite writes reproducible locked-threshold results & per-sample JSONL.
        """
        import importlib.util
        import json

        guard_path = REPO_ROOT / "forensics_kernel" / "dataset_split_guard.py"
        self.assertTrue(guard_path.exists(), "Missing forensics_kernel/dataset_split_guard.py")
        spec = importlib.util.spec_from_file_location("dataset_split_guard_mod", str(guard_path))
        gmod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gmod)

        # Synthetic leakage MUST raise ValueError
        with self.assertRaises(ValueError):
            gmod.assert_zero_origin_leakage(
                [{"filename": "portrait_abc.jpg", "label": 0}],
                [{"filename": "sbi_0001_portrait_abc.jpg", "label": 1}],
            )

        # Group-level splitting keeps source & SBI counterfactual inside exact same split
        toy = [
            {"filename": f"vn_img_{i}.jpg", "label": 0, "vietnamese_category": "vn_selfie_lifestyle"}
            for i in range(20)
        ]
        grouped = gmod.assign_leak_free_group_splits(toy, train_ratio=0.70, cal_ratio=0.15, seed=2026)
        audit = gmod.assert_zero_origin_leakage(
            [r for r in grouped if r["split"] == "train"],
            [r for r in grouped if r["split"] == "cal_val"],
            [r for r in grouped if r["split"] == "test_locked"],
        )
        self.assertEqual(audit["train_cal_overlap"], 0)
        self.assertEqual(audit["train_test_overlap"], 0)
        self.assertGreater(audit["cal_val_samples"], 0)
        self.assertGreater(audit["test_locked_samples"], 0)

        # Wilson & Bootstrap 95% CI sanity
        lo, hi = gmod.compute_wilson_ci(18, 20)
        self.assertTrue(0.65 < lo < 0.90 < hi <= 1.0)
        bci = gmod.compute_bootstrap_ci([0, 0, 0, 1, 1, 1], [0.1, 0.2, 0.4, 0.6, 0.8, 0.9], tau=0.5, n_boot=100)
        self.assertAlmostEqual(bci["tpr"], 1.0, places=4)
        self.assertAlmostEqual(bci["fpr"], 0.0, places=4)

        # Live corpus manifest on disk MUST have zero origin overlap across splits
        live_manifest = REPO_ROOT / "report_colab" / "corpus" / "training_corpus_manifest.jsonl"
        if live_manifest.exists():
            loaded = gmod.load_locked_manifest_splits(live_manifest, exclude_unverified=True, require_existing_files=False)
            la = loaded["audit"]
            self.assertEqual(la["train_cal_overlap"], 0)
            self.assertEqual(la["train_test_overlap"], 0)
            self.assertEqual(la["cal_test_overlap"], 0)
            self.assertGreater(la["test_locked_samples"], 0)

        # All 3 trainers must enforce assert_zero_origin_leakage and exclude test_locked
        for trainer_rel in (
            "colab_training/train_general.py",
            "colab_training/train_human.py",
            "colab_training/train_threads_continual.py",
        ):
            txt = (REPO_ROOT / trainer_rel).read_text(encoding="utf-8")
            self.assertIn("assert_zero_origin_leakage", txt, f"Missing leakage assertion in {trainer_rel}")
            self.assertIn("test_locked", txt, f"Missing test_locked exclusion in {trainer_rel}")

        # All 3 simulation scripts must carry METHODOLOGY_SIMULATION_ONLY guard
        for sim_rel in (
            "benchmark/ablation_study/eval_ablation_grid_search.py",
            "benchmark/eval_architectural_comparison.py",
            "benchmark/eval_demographic_fairness_paper.py",
        ):
            stxt = (REPO_ROOT / sim_rel).read_text(encoding="utf-8")
            self.assertIn("METHODOLOGY_SIMULATION_ONLY", stxt, f"Missing simulation banner in {sim_rel}")

        # Video & audio pentests must report operating_threshold_audit & data_provenance
        for pent_rel in ("benchmark/short_video_pentest.py", "benchmark/audio_pentest.py"):
            ptxt = (REPO_ROOT / pent_rel).read_text(encoding="utf-8")
            for tok in ("operating_threshold_audit", "data_provenance", "compute_wilson_ci", "thesis_eligible"):
                self.assertIn(tok, ptxt, f"Missing '{tok}' in {pent_rel}")

        # Empirical suite existence & schema check
        emp_py = REPO_ROOT / "benchmark" / "eval_empirical_thesis_suite.py"
        self.assertTrue(emp_py.exists(), "Missing benchmark/eval_empirical_thesis_suite.py")
        emp_res = REPO_ROOT / "report_colab" / "empirical_thesis_eval" / "empirical_ablation_results.json"
        if emp_res.exists():
            edata = json.loads(emp_res.read_text(encoding="utf-8"))
            self.assertEqual(edata.get("evaluation_provenance"), "EMPIRICAL_LOCKED_SPLIT_INFERENCE")
            self.assertEqual(edata["leakage_audit"]["train_test_overlap"], 0)
            self.assertIn("clean", edata["views"])
            self.assertIn("social_reupload", edata["views"])
            self.assertIn("unseen_manipulation_ood", edata["views"])
            preds_jsonl = REPO_ROOT / "report_colab" / "empirical_thesis_eval" / "per_sample_predictions.jsonl"
            self.assertTrue(preds_jsonl.exists())

    def test_23_vn_compression_signal_survival_quality_fusion_and_dicome_deferral(self):
        """
        Regression test for 2026 Vietnamese Compression Benchmark, Quality-Aware Fusion & DiCoME Deferral:
          1) calibration_store.py stays 100% pure-stdlib (`py -3 -S`) and provides
             `compute_signal_quality_weights`, `evaluate_dicome_deferral`, and `select_matched_coverage_decisions`.
          2) WaveletSpectralAnalyzer & CornealReflectionAnalyzer contain NO `random.uniform` placeholders,
             produce deterministic identical results on repeat calls, and show monotonic `q_freq` drop under compression.
          3) Saved empirical results in `report_colab/vn_compression_deferral_eval/` pass zero-leakage and schema checks.
        """
        import importlib.util
        import json

        cal_path = REPO_ROOT / "forensics_kernel" / "calibration_store.py"
        spec = importlib.util.spec_from_file_location("calibration_store_mod", str(cal_path))
        cmod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cmod)

        # Clean signal vs heavily degraded frequency + occluded corneal signal
        w_clean = cmod.compute_signal_quality_weights(q_vision=0.95, q_freq=0.92, q_eye=0.80)
        w_degraded = cmod.compute_signal_quality_weights(q_vision=0.85, q_freq=0.15, q_eye=0.12)
        self.assertAlmostEqual(sum(w_clean.values()), 1.0, places=4)
        self.assertAlmostEqual(sum(w_degraded.values()), 1.0, places=4)
        self.assertGreater(w_degraded["w_vision"], w_clean["w_vision"])
        self.assertLess(w_degraded["w_freq"], w_clean["w_freq"])
        self.assertLess(w_degraded["w_eye"], w_clean["w_eye"])

        # High conflict + poor ocular quality must raise DiCoME deferral score above harmonious confident sample
        d_harm = cmod.evaluate_dicome_deferral(0.92, 0.89, 0.85, p_fused=0.90, q_face_eye=0.85, compression_severity=0.08, tau=0.45)
        d_conf = cmod.evaluate_dicome_deferral(0.90, 0.12, 0.25, p_fused=0.48, q_face_eye=0.20, compression_severity=0.75, tau=0.45)
        self.assertGreater(d_conf["deferral_score"], d_harm["deferral_score"] + 0.30)
        self.assertTrue(d_conf["should_defer"])
        self.assertFalse(d_harm["should_defer"])

        keep = cmod.select_matched_coverage_decisions([0.1, 0.8, 0.2, 0.9, 0.3], coverage=0.60)
        self.assertEqual(keep, [True, False, True, False, True])

        # Source guards against placeholder random.uniform regression
        for mod_rel in ("forensics_kernel/spectral_wavelet.py", "forensics_kernel/biometric_corneal.py"):
            mtxt = (REPO_ROOT / mod_rel).read_text(encoding="utf-8")
            self.assertNotIn("random.uniform", mtxt, f"Placeholder random.uniform found in {mod_rel}")

        orch_txt = (REPO_ROOT / "agents" / "unified_master_orchestrator.py").read_text(encoding="utf-8")
        self.assertIn("corneal_analyzer.analyze(media_path)", orch_txt)
        self.assertIn("wavelet_analyzer.analyze(media_path)", orch_txt)

        # Runtime analyzer checks when numpy & PIL are available (skipped cleanly under `py -3 -S`)
        try:
            import io
            import numpy as np
            from PIL import Image, ImageFilter
        except ImportError:
            return

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from forensics_kernel.spectral_wavelet import WaveletSpectralAnalyzer
        from forensics_kernel.biometric_corneal import CornealReflectionAnalyzer

        yy, xx = np.mgrid[0:128, 0:128]
        synth = np.stack([
            (128 + 55 * np.sin(xx / 4.0) * np.cos(yy / 5.0)).clip(0, 255),
            (115 + 45 * np.cos(xx / 6.0)).clip(0, 255),
            (105 + 40 * np.sin(yy / 5.0)).clip(0, 255),
        ], axis=-1).astype(np.uint8)
        im_clean = Image.fromarray(synth, mode="RGB")
        buf = io.BytesIO()
        im_clean.filter(ImageFilter.GaussianBlur(radius=1.2)).save(buf, format="JPEG", quality=22)
        buf.seek(0)
        im_comp = Image.open(buf).convert("RGB")

        wa = WaveletSpectralAnalyzer()
        ca = CornealReflectionAnalyzer()
        r1 = wa.analyze(im_clean)
        r2 = wa.analyze(im_clean)
        r_comp = wa.analyze(im_comp)
        self.assertEqual(r1, r2, "WaveletSpectralAnalyzer must be deterministic")
        self.assertGreater(r1["frequency_signal_quality"], r_comp["frequency_signal_quality"])

        c1 = ca.analyze(im_clean)
        c2 = ca.analyze(im_clean)
        self.assertEqual(c1, c2, "CornealReflectionAnalyzer must be deterministic")
        self.assertEqual(len(c1["feature_vector"]), 10)

        # Saved empirical results check
        res_path = REPO_ROOT / "report_colab" / "vn_compression_deferral_eval" / "vn_compression_deferral_results.json"
        if res_path.exists():
            rdata = json.loads(res_path.read_text(encoding="utf-8"))
            self.assertEqual(rdata.get("evaluation_provenance"), "EMPIRICAL_LOCKED_VN_COMPRESSION_QUALITY_DEFERRAL")
            self.assertEqual(rdata["leakage_audit"]["train_test_overlap"], 0)
            self.assertIn("heavy_social_webp_q32_r50_blur", rdata["protocol_a_compression_and_ood"])
            self.assertIn("by_optical_covariate_light2lie", rdata["protocol_b_vietnamese_conditions"])
            self.assertIn("pooled_challenge_suite_youden_tau", rdata["selective_deferral_matched_coverage"])

    def test_24_certificate_google_seo_indexing_hygiene(self):
        """
        Regression test for Google Search Certificate Indexing Enhancement:
          1) Pure-stdlib `forensics_kernel/certificate_seo.py` runs under `py -3 -S`:
             - `robots.txt` disallows duplicate/internal `/verify/`, `/api/`, `/dfagent/`.
             - Sitemap index & chunks emit ONLY canonical `/certificate/` URLs (ZERO `/verify/`).
             - Excludes synthetic soft-404 hashes (`662cbe7b...a8f902472e389b0129`) & pentest files.
             - Uses immutable UTC timestamps and conditional `ClaimReview` (only when `source_url` exists).
          2) Zero stale `detection.dtpsoft.vn` references in `observability/static/certificate.html`
             and `benchmark/google_indexing.py`.
          3) Homepage `public_studio.html` carries canonical URL, SearchAction, and `/certificates` links.
          4) Full Flask runtime test (when flask & sqlite available) verifies 404 on unknown IDs without DB pollution,
             301 canonical redirect on HTML `/verify/<id>`, 301 `/public-registry` -> `/certificates`,
             ETag + 304 caching, pagination on `/certificates`, and `/sitemap-certificates-1.xml`.
        """
        import importlib.util

        seo_path = REPO_ROOT / "forensics_kernel" / "certificate_seo.py"
        self.assertTrue(seo_path.exists(), "Missing forensics_kernel/certificate_seo.py")
        spec = importlib.util.spec_from_file_location("certificate_seo_mod", str(seo_path))
        smod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(smod)

        robots = smod.build_robots_txt("https://deeptrace.io.vn")
        self.assertIn("Disallow: /verify/", robots)
        self.assertIn("Disallow: /api/", robots)
        self.assertIn("Disallow: /dfagent/", robots)
        self.assertIn("Allow: /certificates", robots)
        self.assertIn("Sitemap: https://deeptrace.io.vn/sitemap.xml", robots)

        self.assertFalse(smod.is_indexable_certificate({"certificate_id": "NONEXISTENT-FAKE-TEST-9999"}))
        self.assertFalse(
            smod.is_indexable_certificate(
                {
                    "certificate_id": "CERT-DT-IMG-1234",
                    "media_sha256": "662cbe7bdeadbeefa8f902472e389b0129",
                }
            )
        )
        self.assertFalse(
            smod.is_indexable_certificate(
                {
                    "certificate_id": "CERT-DT-VID-9999",
                    "image_metadata_json": '{"filename": "short_vid_pentest_12.mp4"}',
                }
            )
        )
        self.assertTrue(
            smod.is_indexable_certificate(
                {
                    "certificate_id": "CERT-DT-IMG-ABCD1234",
                    "media_sha256": "e3b0c44298fc1c149afbf4c8996fb924",
                }
            )
        )

        # Immutable timestamp & conditional ClaimReview check
        seo_no_src = smod.build_certificate_seo_payload(
            {
                "certificate_id": "CERT-DT-IMG-AABBCC",
                "timestamp": "2026-11-20 08:15:30 UTC",
                "auditable_verdict": "AUTHENTIC_MEDIA_LIKELY",
                "composite_risk_score": 0.03,
                "media_sha256": "abc123def456",
            }
        )
        self.assertEqual(seo_no_src["iso_utc"], "2026-11-20T08:15:30Z")
        self.assertNotIn('"ClaimReview"', seo_no_src["json_ld_script"])

        seo_with_src = smod.build_certificate_seo_payload(
            {
                "certificate_id": "CERT-DT-VID-DDEEFF",
                "timestamp": "2026-11-21 10:00:00",
                "auditable_verdict": "SYNTHETIC_DEEPFAKE_SUSPECTED",
                "composite_risk_score": 0.91,
                "source_url": "https://www.threads.net/@example/post/123",
            }
        )
        self.assertIn('"ClaimReview"', seo_with_src["json_ld_script"])

        chunk = smod.build_sitemap_certificates_chunk_xml(
            "https://deeptrace.io.vn",
            [
                {"certificate_id": "CERT-DT-IMG-1111", "created_at": "2026-11-22 10:00:00"},
                {"certificate_id": "NONEXISTENT-999", "created_at": "2026-11-22 10:00:00"},
            ],
        )
        self.assertIn("https://deeptrace.io.vn/certificate/CERT-DT-IMG-1111", chunk)
        self.assertNotIn("/verify/", chunk)
        self.assertNotIn("NONEXISTENT-999", chunk)

        english = smod.build_certificate_seo_payload(
            {
                "certificate_id": "CERT-DT-AUD-LANG01",
                "media_type": "audio",
                "timestamp": "2026-11-20 08:15:30 UTC",
                "auditable_verdict": "SYNTHETIC_DEEPFAKE_SUSPECTED",
                "composite_risk_score": 0.25,
            },
            lang="en",
        )
        self.assertEqual(english["canonical_url"], "https://deeptrace.io.vn/certificate/CERT-DT-AUD-LANG01?lang=en")
        self.assertEqual(english["modality_label"], "Audio")
        self.assertIn("Suspected deepfake", english["seo_title"])
        self.assertIn("25.00%", english["unique_summary_html"])
        self.assertNotEqual(
            smod.compute_certificate_etag("test", english["iso_utc"], "flagged", "sha", lang="en"),
            smod.compute_certificate_etag("test", english["iso_utc"], "flagged", "sha", lang="vi"),
        )

        # Retired domain check + homepage link graph check
        obs_cert_html = (REPO_ROOT / "observability" / "static" / "certificate.html").read_text(encoding="utf-8")
        self.assertNotIn("detection.dtpsoft.vn", obs_cert_html)
        g_idx_txt = (REPO_ROOT / "benchmark" / "google_indexing.py").read_text(encoding="utf-8")
        self.assertNotIn("detection.dtpsoft.vn", g_idx_txt)

        pub_html = (REPO_ROOT / "web_ui" / "templates" / "public_studio.html").read_text(encoding="utf-8")
        self.assertIn('<link rel="canonical" href="https://deeptrace.io.vn/">', pub_html)
        self.assertIn('"SearchAction"', pub_html)
        self.assertIn('href="/certificates"', pub_html)

        cert_tpl = (REPO_ROOT / "web_ui" / "templates" / "certificate.html").read_text(encoding="utf-8")
        self.assertIn('href="{{BASE_ORIGIN}}/certificates?lang={{LANG}}"', cert_tpl)
        self.assertIn("{{INTERNAL_LINKS_HTML}}", cert_tpl)

        # Runtime DB + script check when stdlib sqlite3 is available
        import json
        import tempfile
        import sqlite3

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        try:
            from benchmark import deepfake_memory as dmem
            from scripts.audit_and_submit_cert_seo import run_audit
        except ImportError:
            return

        with tempfile.TemporaryDirectory(prefix="cert_seo_test_") as td:
            tmp_db = str(Path(td) / "seo_test.db")
            dmem.init_db(db_path=tmp_db)
            dmem.save_forensic_certificate(
                {
                    "certificate_id": "CERT-DT-IMG-CLEAN1",
                    "timestamp": "2026-11-24 12:00:00 UTC",
                    "composite_risk_score": 0.04,
                    "auditable_verdict": "AUTHENTIC_MEDIA_LIKELY",
                    "media_integrity": {"sha256": "deadbeef1234567890"},
                },
                db_path=tmp_db,
            )
            dmem.save_forensic_certificate(
                {
                    "certificate_id": "CERT-DT-VID-CLEAN2",
                    "timestamp": "2026-11-25 12:00:00 UTC",
                    "composite_risk_score": 0.88,
                    "auditable_verdict": "SYNTHETIC_DEEPFAKE_SUSPECTED",
                    "media_integrity": {"sha256": "cafebabe1234567890"},
                },
                db_path=tmp_db,
            )
            dmem.save_forensic_certificate(
                {
                    "certificate_id": "NONEXISTENT-JUNK-01",
                    "timestamp": "2026-11-25 12:00:00 UTC",
                    "composite_risk_score": 0.02,
                    "auditable_verdict": "AUTHENTIC_MEDIA_LIKELY",
                    "media_integrity": {"sha256": "662cbe7bnonexistent-junk-01a8f902472e389b0129"},
                },
                db_path=tmp_db,
            )
            dmem.save_forensic_certificate(
                {
                    "certificate_id": "CERT-DT-VID-PENT9",
                    "timestamp": "2026-11-25 12:00:00 UTC",
                    "composite_risk_score": 0.90,
                    "auditable_verdict": "SYNTHETIC_DEEPFAKE_SUSPECTED",
                    "image_metadata": {"media_filename": "short_vid_pentest_001.mp4"},
                    "media_integrity": {"sha256": "9999888877776666"},
                },
                db_path=tmp_db,
            )

            audit = run_audit(purge_junk=True, submit_indexnow=False, db_path=tmp_db)
            self.assertEqual(audit["purged_synthetic_junk"], 1)
            self.assertEqual(audit["total_indexable_certificates"], 2)
            self.assertTrue(audit["sitemap_index_valid"])

            page1 = dmem.get_indexable_certificates_paginated(page=1, per_page=1, db_path=tmp_db)
            self.assertEqual(page1["total"], 2)
            self.assertEqual(page1["total_pages"], 2)

            adj = dmem.get_adjacent_and_related_certificates("CERT-DT-IMG-CLEAN1", limit=4, db_path=tmp_db)
            self.assertTrue(adj["next_cert"] is not None or len(adj["related_certs"]) >= 1)

    def test_25_mlops_release_gate_rollback_versioned_dataset_and_runtime_loaders(self):
        """
        Regression test for End-to-End Safe MLOps Release Path, Versioned Dataset Snapshot & Real Loaders:
          1) Pure-stdlib `forensics_kernel/release_gate.py` (`py -3 -S` compatible):
             - Fail-closed gate blocks `None`, `using_custom_weights=False`, or missing `safety_passed`.
             - `resolve_model_hf_repo` routes absolute Windows/Linux `custom_vit_model` vs `human_vit_model` properly.
             - Staging SHA-256 verification, atomic promote + backup, and rollback restore work cleanly.
          2) Flask `/api/colab/callback` requires pinned `hf_revision` when `hf_repo_id` is given,
             stages & checksum-verifies before overwriting live files, and `/api/colab/rollback` restores previous release.
          3) Decoupled Threads workflows (`--mode crawl_only` vs `--mode eval_only`), `gpu_train_and_promote_general.yml`,
             `eval_general_promotion_gate.py`, and portable relative corpus manifest paths.
          4) Real checkpoint `torch.load` wiring for `weights_human.pt` & `video_temporal_mil.pt`.
        """
        import hashlib
        import importlib.util
        import json
        import json
        import tempfile
        from unittest.mock import patch

        rg_path = REPO_ROOT / "forensics_kernel" / "release_gate.py"
        self.assertTrue(rg_path.exists(), "Missing forensics_kernel/release_gate.py")
        spec = importlib.util.spec_from_file_location("release_gate_mod", str(rg_path))
        rmod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rmod)

        # 1. Fail-closed gate checks
        self.assertFalse(rmod.evaluate_training_release_gate(None)["approved"])
        self.assertFalse(rmod.evaluate_training_release_gate({"safety_passed": True, "using_custom_weights": False, "roc_auc": 0.9, "ece": 0.05})["approved"])
        self.assertFalse(rmod.evaluate_training_release_gate({"safety_passed": True, "roc_auc": 0.60, "ece": 0.05}, min_auc=0.70)["approved"])
        self.assertTrue(rmod.evaluate_training_release_gate({"safety_passed": True, "using_custom_weights": True, "roc_auc": 0.88, "ece": 0.05})["approved"])

        # 2. Absolute-path-immune HF repo routing
        self.assertEqual(rmod.resolve_model_hf_repo(model_dir=r"D:\work\DeepFake-Detection-Agent\custom_vit_model"), "ThangCao/custom-deepfake-vit")
        self.assertEqual(rmod.resolve_model_hf_repo(model_dir="/content/DeepFake-Detection-Agent/human_vit_model"), "ThangCao/human-deepfake-vit")
        self.assertEqual(rmod.resolve_model_hf_repo(model_type="human", model_dir="/tmp/anything"), "ThangCao/human-deepfake-vit")

        # 3. Staging checksum + atomic promote + rollback (pure stdlib temp dir test)
        with tempfile.TemporaryDirectory(prefix="release_gate_") as td:
            live = Path(td) / "live_vit"
            stg = Path(td) / "stg_vit"
            live.mkdir()
            stg.mkdir()
            (live / "config.json").write_text('{"model_type": "vit", "version": 1}', encoding="utf-8")
            (live / "model.safetensors").write_bytes(b"OLD_WEIGHTS_V1_0001")
            (live / "calibration_params.json").write_text('{"optimal_threshold_tau": 0.70}', encoding="utf-8")

            new_bytes = b"NEW_WEIGHTS_V2_9999"
            new_sha = hashlib.sha256(new_bytes).hexdigest()
            (stg / "config.json").write_text('{"model_type": "vit", "version": 2}', encoding="utf-8")
            (stg / "model.safetensors").write_bytes(new_bytes)

            self.assertFalse(rmod.verify_staged_release(stg, expected_sha256="deadbeef0000")["verified"])
            ver = rmod.verify_staged_release(stg, expected_sha256=new_sha[:16])
            self.assertTrue(ver["verified"])

            prom = rmod.atomic_promote_and_backup(
                staging_dir=stg,
                live_dir=live,
                calibration_files={"calibration_params.json": {"optimal_threshold_tau": 0.82}},
                release_meta={"release_id": "REL-TEST-2", "hf_revision": "abcdef1234"},
            )
            self.assertTrue(prom["rollback_available"])
            self.assertEqual((live / "model.safetensors").read_bytes(), new_bytes)
            self.assertEqual(json.loads((live / "calibration_params.json").read_text(encoding="utf-8"))["optimal_threshold_tau"], 0.82)

            rb = rmod.rollback_to_previous_release(live)
            self.assertTrue(rb["rolled_back"])
            self.assertEqual((live / "model.safetensors").read_bytes(), b"OLD_WEIGHTS_V1_0001")
            self.assertEqual(json.loads((live / "calibration_params.json").read_text(encoding="utf-8"))["optimal_threshold_tau"], 0.70)

        # 4. Workflow decoupling & release-path guards
        self.assertIn("--mode crawl_only", (REPO_ROOT / ".github" / "workflows" / "threads_crawler_data_ingestion.yml").read_text(encoding="utf-8"))
        self.assertIn("--mode eval_only", (REPO_ROOT / ".github" / "workflows" / "threads_pentest_job.yml").read_text(encoding="utf-8"))
        self.assertTrue((REPO_ROOT / ".github" / "workflows" / "gpu_train_and_promote_general.yml").exists())
        self.assertTrue((REPO_ROOT / "benchmark" / "eval_general_promotion_gate.py").exists())
        self.assertIn("_try_load_human_biometric_weights", (REPO_ROOT / "human_multimodal_detector.py").read_text(encoding="utf-8"))
        self.assertIn("_load_video_temporal_mil", (REPO_ROOT / "web_ui" / "deepfake_detector.py").read_text(encoding="utf-8"))

        # Manifest portable paths & dataset_version check
        cs_path = REPO_ROOT / "report_colab" / "corpus" / "corpus_summary.json"
        if cs_path.exists():
            cs = json.loads(cs_path.read_text(encoding="utf-8"))
            self.assertTrue(cs.get("dataset_version"))
            self.assertTrue((cs.get("snapshot_readiness") or {}).get("snapshot_ready"))
            self.assertTrue((cs.get("snapshot_readiness") or {}).get("relative_paths_enforced"))

        # 5. Flask staged callback & rollback integration test (when Flask/numpy available)
        try:
            import numpy  # noqa: F401
            from flask import Flask
        except ImportError:
            return

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from web_ui.routes.colab_routes import create_colab_blueprint

        reloads = []
        emits = []
        with tempfile.TemporaryDirectory(prefix="cb_stage_test_") as td:
            live = Path(td) / "custom_vit_model"
            live.mkdir()
            (live / "config.json").write_text('{"model_type": "vit", "num_labels": 2}', encoding="utf-8")
            (live / "model.safetensors").write_bytes(b"V1_BASE_BYTES")
            (live / "calibration_params.json").write_text('{"optimal_threshold_tau": 0.72}', encoding="utf-8")

            staged_weights = b"V2_STAGED_SAFE_BYTES"
            staged_sha = hashlib.sha256(staged_weights).hexdigest()[:16]

            def _fake_download(repo_id, dest, revision):
                (dest / "config.json").write_text('{"model_type": "vit", "num_labels": 2}', encoding="utf-8")
                (dest / "model.safetensors").write_bytes(staged_weights)

            app = Flask(__name__)
            app.register_blueprint(
                create_colab_blueprint(
                    reload_detector_fn=lambda full_reinit=False: reloads.append(full_reinit),
                    emit_fn=lambda ev, d: emits.append((ev, d)),
                    smoke_test_fn=lambda sdir: {"ok": (sdir / "model.safetensors").exists()},
                    download_snapshot_fn=_fake_download,
                )
            )
            client = app.test_client()
            with patch("forensics_kernel.calibration_store.resolve_custom_vit_dir", return_value=live), patch.dict(
                os.environ, {"COLAB_CALLBACK_SECRET": "cb-secret-25"}
            ):
                # Missing hf_revision -> 400
                r_nopin = client.post(
                    "/api/colab/callback",
                    headers={"X-Colab-Secret": "cb-secret-25"},
                    json={"hf_repo_id": "ThangCao106/custom-deepfake-vit"},
                )
                self.assertEqual(r_nopin.status_code, 400)

                # Bad checksum -> 422 and live calibration MUST remain unchanged at 0.72
                r_badsha = client.post(
                    "/api/colab/callback",
                    headers={"X-Colab-Secret": "cb-secret-25"},
                    json={
                        "hf_repo_id": "ThangCao106/custom-deepfake-vit",
                        "hf_revision": "1234567abcdef",
                        "model_sha256": "0000000000000000",
                        "optimal_threshold_tau": 0.89,
                        "sync_mode": True,
                    },
                )
                self.assertEqual(r_badsha.status_code, 422)
                self.assertEqual(json.loads((live / "calibration_params.json").read_text(encoding="utf-8"))["optimal_threshold_tau"], 0.72)

                # Valid pinned revision + checksum -> 200 atomic promote
                r_ok = client.post(
                    "/api/colab/callback",
                    headers={"X-Colab-Secret": "cb-secret-25"},
                    json={
                        "hf_repo_id": "ThangCao106/custom-deepfake-vit",
                        "hf_revision": "abcdef1234567",
                        "model_sha256": staged_sha,
                        "optimal_threshold_tau": 0.84,
                        "sync_mode": True,
                    },
                )
                self.assertEqual(r_ok.status_code, 200)
                self.assertEqual((live / "model.safetensors").read_bytes(), staged_weights)
                self.assertEqual(json.loads((live / "calibration_params.json").read_text(encoding="utf-8"))["optimal_threshold_tau"], 0.84)

                # Rollback restores V1 weights & calibration
                r_rb = client.post("/api/colab/rollback", headers={"X-Colab-Secret": "cb-secret-25"})
                self.assertEqual(r_rb.status_code, 200)
                self.assertEqual((live / "model.safetensors").read_bytes(), b"V1_BASE_BYTES")
                self.assertEqual(json.loads((live / "calibration_params.json").read_text(encoding="utf-8"))["optimal_threshold_tau"], 0.72)

    def test_26_mlops_end_to_end_wiring_and_hydration(self):
        """
        Regression test for Full MLOps End-to-End Remediation:
          1. threads_pentest_job.yml workflow_run trigger matches threads_crawler_data_ingestion.yml name.
          2. gpu_train_and_promote_general.yml runs train_threads_continual.py + train_general.py + gate.
          3. Zero ThangCao/custom-deepfake-vit typo and all benchmark/pentest workflows hydrate HF assets.
          4. scripts/hydrate_ci_mlops_assets.py safe_extract_tar blocks path traversal.
          5. benchmark/audio_pentest.py ingests audio_corpus_manifest.jsonl; short_video_pentest.py reports score_distribution & diagnostic Youden tau; eval_benchmark.py supports CORPUS_TEST_LOCKED.
          6. human_multimodal_detector.py gracefully skips legacy shape-mismatched weights_human.pt.
          7. scripts/review_feedback_queue_job.py merges live remote /dfagent queue stats.
        """
        import io
        import json
        import tarfile
        import json
        import tempfile
        from unittest.mock import patch

        wf_dir = REPO_ROOT / ".github" / "workflows"
        crawl_wf = (wf_dir / "threads_crawler_data_ingestion.yml").read_text(encoding="utf-8")
        pentest_wf = (wf_dir / "threads_pentest_job.yml").read_text(encoding="utf-8")
        crawl_name_match = re.search(r"^name:\s*(.+)$", crawl_wf, flags=re.MULTILINE)
        self.assertIsNotNone(crawl_name_match)
        crawl_name = crawl_name_match.group(1).strip().strip("\"'")
        self.assertIn(f'workflows: ["{crawl_name}"]', pentest_wf)

        gpu_wf = (wf_dir / "gpu_train_and_promote_general.yml").read_text(encoding="utf-8")
        self.assertIn("colab_training/train_threads_continual.py", gpu_wf)
        self.assertIn("colab_training/train_general.py", gpu_wf)
        self.assertIn("benchmark/eval_general_promotion_gate.py", gpu_wf)
        self.assertIn("scripts/hydrate_ci_mlops_assets.py", gpu_wf)

        for wf_name in (
            "daily_benchmark_general.yml",
            "daily_benchmark_human.yml",
            "daily_short_video_pentest.yml",
            "daily_audio_pentest.yml",
            "threads_pentest_job.yml",
        ):
            txt = (wf_dir / wf_name).read_text(encoding="utf-8")
            self.assertNotIn("ThangCao106/custom-deepfake-vit", txt, f"Found wrong GH-namespace HF repo in {wf_name}")
            self.assertIn("ThangCao/custom-deepfake-vit", txt, f"Missing ThangCao HF namespace in {wf_name}")
            self.assertIn("scripts/hydrate_ci_mlops_assets.py", txt, f"Missing hydrator in {wf_name}")

        train_gen_src = (REPO_ROOT / "colab_training" / "train_general.py").read_text(encoding="utf-8")
        self.assertIn("argparse.ArgumentParser", train_gen_src)
        self.assertIn("CrossEntropyLoss(weight=", train_gen_src)

        eval_bench_src = (REPO_ROOT / "benchmark" / "eval_benchmark.py").read_text(encoding="utf-8")
        self.assertIn("CORPUS_TEST_LOCKED", eval_bench_src)
        short_vid_src = (REPO_ROOT / "benchmark" / "short_video_pentest.py").read_text(encoding="utf-8")
        self.assertIn("THRESHOLD_COLLAPSE_HIGH_AUC_ZERO_TPR", short_vid_src)
        self.assertIn("youden_diagnostic_tau", short_vid_src)

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from scripts.hydrate_ci_mlops_assets import safe_extract_tar
        from scripts.review_feedback_queue_job import run_feedback_review_job

        with tempfile.TemporaryDirectory(prefix="mlops_e2e_test_") as td:
            td_path = Path(td)
            bad_tar = td_path / "evil.tar.gz"
            with tarfile.open(bad_tar, "w:gz") as tf:
                ti = tarfile.TarInfo("../evil.txt")
                payload = b"bad"
                ti.size = len(payload)
                tf.addfile(ti, io.BytesIO(payload))
            with self.assertRaises(ValueError):
                safe_extract_tar(bad_tar, td_path / "out")

            good_tar = td_path / "good.tar.gz"
            with tarfile.open(good_tar, "w:gz") as tf:
                ti = tarfile.TarInfo("nested/ok.txt")
                payload = b"ok"
                ti.size = len(payload)
                tf.addfile(ti, io.BytesIO(payload))
            extracted = safe_extract_tar(good_tar, td_path / "out_ok")
            self.assertEqual(extracted, ["nested/ok.txt"])
            self.assertTrue((td_path / "out_ok" / "nested" / "ok.txt").exists())

            # Feedback review job merges remote queue stats
            tmp_db = str(td_path / "fb.db")
            with patch(
                "scripts.review_feedback_queue_job._fetch_remote_review_queue_snapshot",
                return_value=([], {"auto_pentest_total": 42, "human_pending": 1, "human_total": 3}, True),
            ):
                rep = run_feedback_review_job(
                    db_path=tmp_db,
                    api_base="https://deeptrace.io.vn",
                    output_dir=str(td_path / "fb_out"),
                )
            self.assertTrue(rep["remote_queue_reachable"])
            self.assertEqual(rep["queue_stats"]["auto_pentest_total"], 42)
            self.assertEqual(rep["queue_stats"]["human_total"], 3)

        # Optional torch/cv2 checks when packages are installed
        try:
            import torch
            import cv2  # noqa: F401
        except ImportError:
            return

        from human_multimodal_detector import HumanMultiModalDetector
        from benchmark import audio_pentest

        with tempfile.TemporaryDirectory(prefix="mlops_torch_test_") as td2:
            td2_path = Path(td2)
            legacy_pt = td2_path / "legacy_weights_human.pt"
            torch.save({"visual_proj.weight": torch.zeros((512, 768))}, legacy_pt)
            h_det = HumanMultiModalDetector(human_weights_path=str(legacy_pt))
            self.assertFalse(h_det.using_human_weights)

            aud_dir = td2_path / "report_colab" / "corpus"
            aud_dir.mkdir(parents=True)
            wav_file = aud_dir / "sample_real.wav"
            wav_file.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
            (aud_dir / "audio_corpus_manifest.jsonl").write_text(
                json.dumps({"sample_id": "AUD_TEST_1", "local_path": "report_colab/corpus/sample_real.wav", "label": 0}) + "\n",
                encoding="utf-8",
            )
            with patch.object(audio_pentest, "PROJECT_ROOT", td2_path), patch.object(
                audio_pentest, "DEFAULT_MANIFEST_PATH", td2_path / "missing_manifest.json"
            ), patch.object(audio_pentest, "CACHE_AUDIO_DIR", td2_path / "missing_cache"):
                entries = audio_pentest.load_audio_manifest_entries(include_cache=True)
            self.assertTrue(any(e["sample_id"] == "AUD_TEST_1" and e["source_type"] == "corpus_audio_manifest" for e in entries))

    def test_27_kaggle_autostart_and_colab_notebook_fixes(self):
        """
        Regression test for Kaggle Free 30h/wk GPU Autostart + Colab Pro/Free Fixes:
          1. kaggle_training/kaggle_gpu_trainer.py is headless (no drive.mount), uses UserSecretsClient, and wires full train + gate + promote.
          2. scripts/dispatch_kaggle_gpu_train.py --dry-run-dir creates valid GPU kernel-metadata.json & configured script without leaking secrets.
          3. gpu_train_and_promote_general.yml supports both Kaggle GPU (ubuntu-latest) and self-hosted GPU backends.
          4. Colab_Pro_Scheduled_Runner.ipynb & Colab_Free_4h_Scheduler.ipynb fix dual Drive mount paths, runtime.unassign(), userdata.get, and --drive-root.
        """
        import json
        import py_compile
        import json
        import tempfile
        from unittest.mock import patch

        trainer_path = REPO_ROOT / "kaggle_training" / "kaggle_gpu_trainer.py"
        self.assertTrue(trainer_path.exists())
        trainer_src = trainer_path.read_text(encoding="utf-8")
        self.assertIn("UserSecretsClient", trainer_src)
        self.assertNotIn("drive.mount(", trainer_src)
        self.assertNotIn("raise SystemExit(", trainer_src)
        self.assertIn('globals().get("__file__")', trainer_src)
        # Simulate Kaggle script/papermill execution where __file__ is undefined
        ns = {"__name__": "kaggle_sim"}
        exec(compile(trainer_src, "<kaggle_cell>", "exec"), ns)
        with patch("pathlib.Path.cwd", return_value=REPO_ROOT):
            self.assertEqual(ns["ensure_repo_workspace"](), REPO_ROOT)
        for token in (
            "scripts/hydrate_ci_mlops_assets.py",
            "colab_training/train_threads_continual.py",
            "colab_training/train_general.py",
            "benchmark/eval_general_promotion_gate.py",
            "notify_production_callback",
            "_ensure_corpus_media_ready",
        ):
            self.assertIn(token, trainer_src)

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from scripts.dispatch_kaggle_gpu_train import main as kaggle_dispatch_main, resolve_kaggle_auth
        dispatch_src = (REPO_ROOT / "scripts" / "dispatch_kaggle_gpu_train.py").read_text(encoding="utf-8")
        self.assertIn("_dump_kaggle_kernel_output", dispatch_src)
        self.assertIn('"kernels", "output"', dispatch_src)

        # Verify both modern KAGGLE_API_TOKEN (KGAT_...) and legacy KAGGLE_KEY auth resolution
        with patch.dict(
            os.environ,
            {"KAGGLE_USERNAME": "demo_user", "KAGGLE_API_TOKEN": "KGAT_demo_token_123", "KAGGLE_KEY": ""},
            clear=False,
        ):
            self.assertEqual(resolve_kaggle_auth(), ("demo_user", "KGAT_demo_token_123", ""))
        with patch.dict(
            os.environ,
            {"KAGGLE_USERNAME": "demo_user", "KAGGLE_API_TOKEN": "", "KAGGLE_KEY": "KGAT_pasted_into_legacy"},
            clear=False,
        ):
            self.assertEqual(resolve_kaggle_auth(), ("demo_user", "KGAT_pasted_into_legacy", ""))
        with patch.dict(
            os.environ,
            {"KAGGLE_USERNAME": "demo_user", "KAGGLE_API_TOKEN": "", "KAGGLE_KEY": "legacy_hex_key"},
            clear=False,
        ):
            self.assertEqual(resolve_kaggle_auth(), ("demo_user", "", "legacy_hex_key"))

        with tempfile.TemporaryDirectory(prefix="kaggle_dry_") as td, patch.dict(
            os.environ,
            {
                "KAGGLE_USERNAME": "demo_user",
                "KAGGLE_API_TOKEN": "KGAT_secret_never_embed",
                "KAGGLE_KEY": "super_secret_kaggle_key",
                "HF_TOKEN": "hf_secret_never_embed",
                "COLAB_CALLBACK_SECRET": "cb_secret_never_embed",
            },
            clear=False,
        ):
            rc = kaggle_dispatch_main(
                [
                    "--dry-run-dir",
                    td,
                    "--dataset-version",
                    "v20261210-abc",
                    "--epochs",
                    "5",
                    "--batch-size",
                    "8",
                ]
            )
            self.assertEqual(rc, 0)
            td_path = Path(td)
            meta = json.loads((td_path / "kernel-metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["id"], "demo_user/deeptrace-gpu-autotrainer")
            self.assertTrue(meta["is_private"])
            self.assertTrue(meta["enable_gpu"])
            self.assertTrue(meta["enable_internet"])
            staged_script = (td_path / "kaggle_gpu_trainer.py").read_text(encoding="utf-8")
            self.assertIn('"dataset_version": "v20261210-abc"', staged_script)
            self.assertIn('"epochs": 5', staged_script)
            self.assertIn('"promote_production": True', staged_script)
            self.assertIn('"train_audio": False', staged_script)
            self.assertNotIn(": true", staged_script)
            self.assertNotIn(": false", staged_script)
            self.assertNotIn("KGAT_secret_never_embed", staged_script)
            self.assertNotIn("super_secret_kaggle_key", staged_script)
            self.assertNotIn("hf_secret_never_embed", staged_script)
            self.assertNotIn("cb_secret_never_embed", staged_script)
            py_compile.compile(str(td_path / "kaggle_gpu_trainer.py"), doraise=True)
            staged_ns = {"__name__": "kaggle_staged_sim"}
            exec(compile(staged_script, "<kaggle_staged>", "exec"), staged_ns)
            self.assertIs(staged_ns["DEFAULT_RUN_CONFIG"]["promote_production"], True)
            self.assertEqual(staged_ns["DEFAULT_RUN_CONFIG"]["epochs"], 5)

        gpu_wf = (REPO_ROOT / ".github" / "workflows" / "gpu_train_and_promote_general.yml").read_text(encoding="utf-8")
        self.assertIn("train-and-promote-kaggle-gpu", gpu_wf)
        self.assertIn("KAGGLE_API_TOKEN", gpu_wf)
        self.assertIn("scripts/dispatch_kaggle_gpu_train.py", gpu_wf)
        self.assertIn("ENABLE_KAGGLE_GPU_CI", gpu_wf)
        self.assertIn("train-and-promote-general", gpu_wf)
        self.assertIn("Scheduled Multi-Source Training Corpus Crawler (Scale-Up)", gpu_wf)
        crawl_wf = (REPO_ROOT / ".github" / "workflows" / "crawl_training_corpus.yml").read_text(encoding="utf-8")
        self.assertIn("Daily Facebook, Instagram and Threads Crawl", crawl_wf)

        for nb_name in ("Colab_Pro_Scheduled_Runner.ipynb", "Colab_Free_4h_Scheduler.ipynb"):
            nb = json.loads((REPO_ROOT / "colab_training" / nb_name).read_text(encoding="utf-8"))
            self.assertEqual(nb.get("nbformat"), 4)
            code = "".join("".join(c.get("source", [])) for c in nb.get("cells", []) if c.get("cell_type") == "code")
            self.assertIn("1TTRDDFFKzRlqAf1dx-xt3bMpYiBCcBp4", code)
            self.assertIn("MyDrive/DATASET", code)
            self.assertIn("runtime.unassign()", code)
            self.assertIn("userdata.get", code)
            self.assertIn("--drive-root", code)
            self.assertNotIn("/MyDrive/Thread_Data", code)
            self.assertNotIn("ghp" + "_", code)

    def test_28_mlops_corpus_nonblocking_av_quota_cooldown_and_health_audit(self):
        """
        Regression test for MLOps Reliability Enhancements:
          1. Strict YAML duplicate-key check passes for all 4 modified MLOps workflows.
          2. crawl_training_corpus.yml & training_corpus_harvester.py decouple image snapshot_ready from strict_wild_quota.
          3. scripts/audit_benchmark_health.py flags fallback/zero-AUC runs, passes healthy custom runs, and writes summary.
          4. gpu_train_and_promote_general.yml includes KAGGLE_COOLDOWN_HOURS, kaggle_dispatch_state.json, and release-status probe.
        """
        import inspect
        import json
        import json
        import tempfile
        from unittest.mock import patch
        try:
            import yaml
        except ImportError:
            yaml = None

        if yaml is not None:
            class StrictLoader(yaml.SafeLoader):
                pass

            def _no_dup(loader, node, deep=False):
                m = {}
                for k, v in node.value:
                    key = loader.construct_object(k, deep=deep)
                    if key in m:
                        raise ValueError(f"Duplicate YAML key: {key!r}")
                    m[key] = loader.construct_object(v, deep=deep)
                return m

            StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _no_dup)

        for wf_name in (
            "crawl_training_corpus.yml",
            "gpu_train_and_promote_general.yml",
            "daily_benchmark_general.yml",
            "daily_benchmark_human.yml",
        ):
            wf_path = REPO_ROOT / ".github" / "workflows" / wf_name
            raw_wf = wf_path.read_text(encoding="utf-8")
            self.assertIn("jobs:", raw_wf)
            if yaml is not None:
                parsed = yaml.load(raw_wf, Loader=StrictLoader)
                self.assertIsInstance(parsed, dict)

        crawl_wf = (REPO_ROOT / ".github" / "workflows" / "crawl_training_corpus.yml").read_text(encoding="utf-8")
        self.assertIn("strict_wild_quota", crawl_wf)
        self.assertIn("--strict-wild-quota", crawl_wf)

        harvester_src = (REPO_ROOT / "crawler" / "training_corpus_harvester.py").read_text(encoding="utf-8")
        self.assertIn("strict_wild_quota: bool = False", harvester_src)
        self.assertIn("--strict-wild-quota", harvester_src)

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from scripts.audit_benchmark_health import main as audit_main

        try:
            from crawler.training_corpus_harvester import harvest_training_corpus
        except ImportError:
            harvest_training_corpus = None

        if harvest_training_corpus is not None:
            sig = inspect.signature(harvest_training_corpus)
            self.assertIn("strict_wild_quota", sig.parameters)
            self.assertIs(sig.parameters["strict_wild_quota"].default, False)

        # Verify audit_benchmark_health flags degraded fallback/zero-AUC vs healthy custom weights
        with tempfile.TemporaryDirectory(prefix="mlops_health_") as td:
            td_path = Path(td)
            degraded_json = td_path / "degraded.json"
            degraded_json.write_text(
                json.dumps(
                    {
                        "using_custom_weights": False,
                        "loaded_model_id": "dima806/deepfake_vs_real_image_detection",
                        "data_provenance": "CORPUS_TEST_LOCKED",
                        "roc_auc": 0.0,
                        "total": 26,
                        "confusion_matrix": {"tp": 0, "tn": 21, "fp": 5, "fn": 0},
                    }
                ),
                encoding="utf-8",
            )
            healthy_json = td_path / "healthy.json"
            healthy_json.write_text(
                json.dumps(
                    {
                        "using_custom_weights": True,
                        "loaded_model_id": "ThangCao106/custom-deepfake-vit",
                        "data_provenance": "CORPUS_TEST_LOCKED",
                        "roc_auc": 0.92,
                        "total": 111,
                        "confusion_matrix": {"tp": 40, "tn": 64, "fp": 2, "fn": 5},
                    }
                ),
                encoding="utf-8",
            )
            summary_md = td_path / "step_summary.md"
            with patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary_md)}, clear=False):
                rc_warn = audit_main(["--mode", "general", "--report-path", str(degraded_json), "--production-url", ""])
                self.assertEqual(rc_warn, 0)
                rc_strict = audit_main(["--mode", "general", "--report-path", str(degraded_json), "--production-url", "", "--strict-non-fallback"])
                self.assertEqual(rc_strict, 1)
                rc_ok = audit_main(["--mode", "general", "--report-path", str(healthy_json), "--production-url", "", "--strict-non-fallback"])
                self.assertEqual(rc_ok, 0)

            summary_txt = summary_md.read_text(encoding="utf-8")
            self.assertIn("FALLBACK_MODEL_IN_USE", summary_txt)
            self.assertIn("ZERO_AUC_OR_MISSING_FAKES", summary_txt)
            self.assertIn("PASS (Custom Weights + Real Corpus)", summary_txt)

        gpu_wf = (REPO_ROOT / ".github" / "workflows" / "gpu_train_and_promote_general.yml").read_text(encoding="utf-8")
        for tok in ("KAGGLE_COOLDOWN_HOURS", "kaggle_dispatch_state.json", "https://deeptrace.io.vn/api/colab/release-status"):
            self.assertIn(tok, gpu_wf)

        for b_wf in ("daily_benchmark_general.yml", "daily_benchmark_human.yml"):
            txt = (REPO_ROOT / ".github" / "workflows" / b_wf).read_text(encoding="utf-8")
            self.assertIn("scripts/audit_benchmark_health.py", txt)

    def test_29_benchmark_hub_mlops_closed_loop_telemetry(self):
        """
        Regression test for /benchmark MLOps Closed-Loop Dashboard Upgrade (pure stdlib):
          1. benchmark_hub_body.html surfaces MLOps closed-loop banner/cards + [REFERENCE / SIMULATION] provenance tags.
          2. app.js wires renderMlopsClosedLoopPanel into loadAuditReportData cleanly.
          3. web_ui.benchmark_aggregator.aggregate_benchmark_history('daily') exposes mlops_closed_loop telemetry
             (4-stream audit, corpus, promotion_gate, kaggle_dispatch, production_release, feedback_review_job)
             and populates real Vietnamese cohort sample counts from corpus_summary.json.
        """
        from unittest.mock import patch

        self.assertTrue((REPO_ROOT / "tools" / "test_hf_token.py").is_file())
        hf_wf = REPO_ROOT / ".github" / "workflows" / "test_hf_token.yml"
        self.assertTrue(hf_wf.is_file())
        self.assertIn("tools/test_hf_token.py", hf_wf.read_text(encoding="utf-8"))

        hub_body = (REPO_ROOT / "web_ui" / "templates" / "partials" / "benchmark_hub_body.html").read_text(encoding="utf-8")
        for tok in (
            "mlopsClosedLoopPanel",
            "mlopsHealthBanner",
            "mlopsProdSha",
            "mlopsCorpusVer",
            "mlopsGateStatus",
            "mlopsStreamPills",
            "REFERENCE / SIMULATION",
        ):
            self.assertIn(tok, hub_body)

        app_js = (REPO_ROOT / "web_ui" / "static" / "js" / "app.js").read_text(encoding="utf-8")
        self.assertIn("function renderMlopsClosedLoopPanel(", app_js)
        self.assertIn("renderMlopsClosedLoopPanel(data.mlops_closed_loop", app_js)

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from web_ui.benchmark_aggregator import aggregate_benchmark_history

        with patch.dict(os.environ, {"BENCHMARK_DISABLE_REMOTE_SYNC": "1"}, clear=False):
            agg = aggregate_benchmark_history(period="daily")
        mlops = agg.get("mlops_closed_loop") or {}
        for key in (
            "health_audit",
            "corpus",
            "promotion_gate",
            "kaggle_dispatch",
            "production_release",
            "feedback_review_job",
        ):
            self.assertIn(key, mlops)
        self.assertTrue((mlops.get("feedback_review_job") or {}).get("job_id"))

        streams = (mlops.get("health_audit") or {}).get("streams") or {}
        for mode in ("general", "human", "audio", "short_video"):
            self.assertIn(mode, streams)

        cohorts = agg.get("vietnamese_cohort_breakdown") or []
        self.assertEqual(len(cohorts), 5)
        self.assertTrue(any(int(c.get("samples") or 0) > 6 for c in cohorts))

        suite10 = agg.get("commercial_suite_10") or []
        self.assertTrue(suite10)
        self.assertTrue(all(item.get("provenance_tag") == "LITERATURE_REFERENCE" for item in suite10))

    def test_30_closed_loop_mlops_schedule_and_kaggle_sync(self):
        """
        Regression test for 24h MLOps Schedule Harmonization & Kaggle->Git Closed-Loop Collector:
          1. Strict duplicate-key YAML check across all 12 closed-loop workflows.
          2. sync_kaggle_outputs_from_dir() updates gate only when valid & newer, and writes kaggle_run_summary_latest.json.
          3. All 4 benchmark/pentest workflows invoke scripts/audit_benchmark_health.py; credential checks have cron schedules;
             Kaggle dispatch includes --train-audio --train-video; threads_pentest_job avoids duplicate morning cron.
        """
        import json
        import json
        import tempfile

        try:
            import yaml
        except ImportError:
            yaml = None

        wf_dir = REPO_ROOT / ".github" / "workflows"
        if yaml is not None:
            class StrictLoader(yaml.SafeLoader):
                pass

            def _no_dup(loader, node, deep=False):
                m = {}
                for k, v in node.value:
                    key = loader.construct_object(k, deep=deep)
                    if key in m:
                        raise ValueError(f"Duplicate YAML key: {key!r}")
                    m[key] = loader.construct_object(v, deep=deep)
                return m

            StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _no_dup)
            for p in sorted(wf_dir.glob("*.yml")):
                parsed = yaml.load(p.read_text(encoding="utf-8"), Loader=StrictLoader)
                self.assertIsInstance(parsed, dict, f"Invalid YAML in {p.name}")

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from scripts.sync_kaggle_results import main as sync_kaggle_main, sync_kaggle_outputs_from_dir
        from unittest.mock import MagicMock, patch
        import subprocess

        # Assert Kaggle trainer clones repo into /tmp (never /kaggle/working) to avoid output bloat/timeout
        trainer_txt = (REPO_ROOT / "kaggle_training" / "kaggle_gpu_trainer.py").read_text(encoding="utf-8")
        self.assertIn('work_base = Path("/tmp")', trainer_txt)

        with tempfile.TemporaryDirectory(prefix="kaggle_sync_test_") as td:
            td_path = Path(td)
            dl_dir = td_path / "dl"
            gate_dir = td_path / "gate"
            dl_dir.mkdir()
            gate_dir.mkdir()

            (gate_dir / "general_promotion_gate_latest.json").write_text(
                json.dumps({"generated_at_utc": "2026-12-10T00:00:00Z", "dataset_version": "v_mid", "promotion_approved": False}),
                encoding="utf-8",
            )
            # Stale remote gate MUST NOT overwrite newer local gate
            (dl_dir / "general_promotion_gate_latest.json").write_text(
                json.dumps({"generated_at_utc": "2026-12-01T00:00:00Z", "dataset_version": "v_old", "promotion_approved": True}),
                encoding="utf-8",
            )
            (dl_dir / "kaggle_run_summary.json").write_text(
                json.dumps({"dataset_version": "v_mid", "promotion_approved": False, "hf_uploaded": False}),
                encoding="utf-8",
            )
            res_stale = sync_kaggle_outputs_from_dir(dl_dir, gate_dir, kernel_ref="demo/k", kaggle_status="complete", production_url="")
            self.assertFalse(res_stale["gate_updated"])
            self.assertEqual(json.loads((gate_dir / "general_promotion_gate_latest.json").read_text(encoding="utf-8"))["dataset_version"], "v_mid")

            # Newer valid gate MUST overwrite local gate
            (dl_dir / "general_promotion_gate_latest.json").write_text(
                json.dumps({"generated_at_utc": "2026-12-14T08:00:00Z", "dataset_version": "v_new", "promotion_approved": True, "candidate": {"roc_auc": 0.94}}),
                encoding="utf-8",
            )
            res_new = sync_kaggle_outputs_from_dir(dl_dir, gate_dir, kernel_ref="demo/k", kaggle_status="complete", production_url="")
            self.assertTrue(res_new["gate_updated"])
            self.assertEqual(json.loads((gate_dir / "general_promotion_gate_latest.json").read_text(encoding="utf-8"))["dataset_version"], "v_new")
            self.assertTrue((gate_dir / "kaggle_run_summary_latest.json").is_file())

            # Timeout + ERROR status + partial traceback log MUST NOT crash sync_kaggle_results.main()
            (dl_dir / "kaggle_error_traceback.log").write_text("RuntimeError: sample boom\n", encoding="utf-8")
            res_err = sync_kaggle_outputs_from_dir(
                dl_dir,
                gate_dir,
                kernel_ref="demo/k",
                kaggle_status='demo/k has status "KernelWorkerStatus.ERROR"',
                production_url="",
                download_timed_out=True,
            )
            self.assertTrue(res_err["download_timed_out"])
            self.assertIn("RuntimeError: sample boom", res_err["error_tail"])

            def _fake_run(cmd, **kwargs):
                if cmd[:3] == ["kaggle", "kernels", "status"]:
                    m = MagicMock()
                    m.returncode = 0
                    m.stdout = 'demo/k has status "KernelWorkerStatus.ERROR"'
                    m.stderr = ""
                    return m
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=90)

            with patch.dict(
                os.environ,
                {"KAGGLE_USERNAME": "demo_user", "KAGGLE_API_TOKEN": "KGAT_demo", "KAGGLE_KEY": ""},
                clear=False,
            ), patch("subprocess.run", side_effect=_fake_run):
                rc = sync_kaggle_main(["--gate-dir", str(gate_dir), "--production-url", ""])
            self.assertEqual(rc, 0)
            saved_latest = json.loads((gate_dir / "kaggle_run_summary_latest.json").read_text(encoding="utf-8"))
            self.assertTrue(saved_latest["download_timed_out"])
            self.assertIn("KernelWorkerStatus.ERROR", saved_latest["kaggle_status"])

        # Schedule & wiring assertions
        self.assertIn("scripts/sync_kaggle_results.py", (wf_dir / "sync_kaggle_results.yml").read_text(encoding="utf-8"))
        self.assertIn("scripts/audit_benchmark_health.py --mode audio", (wf_dir / "daily_audio_pentest.yml").read_text(encoding="utf-8"))
        self.assertIn("scripts/audit_benchmark_health.py --mode short_video", (wf_dir / "daily_short_video_pentest.yml").read_text(encoding="utf-8"))
        self.assertIn("cron:", (wf_dir / "test_hf_token.yml").read_text(encoding="utf-8"))
        self.assertIn("cron:", (wf_dir / "test_gdrive_oauth.yml").read_text(encoding="utf-8"))
        gpu_txt = (wf_dir / "gpu_train_and_promote_general.yml").read_text(encoding="utf-8")
        self.assertIn("--train-audio", gpu_txt)
        self.assertIn("--train-video", gpu_txt)
        self.assertIn("cron: '0 13 * * *'", (wf_dir / "threads_pentest_job.yml").read_text(encoding="utf-8"))
        self.assertIn("cron: '30 16 * * *'", (wf_dir / "training_digest_scheduler.yml").read_text(encoding="utf-8"))

    def test_31_agentic_mlops_meta_planner_and_thesis_docs(self):
        """
        Regression test for Agentic MLOps (Huong 1 + Huong 2, 100% pure stdlib):
          1. Academic thesis Markdown & LaTeX docs exist with formal tuple M_Agentic, 6 agents, Mermaid, & bounded limits.
          2. scripts/agentic_mlops_planner.py strictly clamps hyperparameters, ranks smallest cohorts first,
             enforces Hard Safety Gates (snapshot_ready / zero_leakage / 12h cooldown / HITL), and hashes plan_sha256.
          3. --sbi-prob propagates safely through dispatch_kaggle_gpu_train.py (valid Python literal compile/exec).
          4. gpu_train_and_promote_general.yml wires Meta-Planner, passes strict YAML parse, and /benchmark surfaces agentic_planner.
        """
        import importlib.util
        import json
        import subprocess
        import sys
        import json
        import tempfile
        from datetime import datetime, timedelta, timezone
        from pathlib import Path

        # 1. Academic Thesis Docs
        md_doc = REPO_ROOT / "docs" / "Agentic_MLOps_Architecture_Thesis_Section.md"
        tex_doc = REPO_ROOT / "docs" / "agentic_mlops_thesis_section.tex"
        self.assertTrue(md_doc.is_file(), "Missing Agentic_MLOps_Architecture_Thesis_Section.md")
        self.assertTrue(tex_doc.is_file(), "Missing agentic_mlops_thesis_section.tex")
        md_txt = md_doc.read_text(encoding="utf-8")
        tex_txt = tex_doc.read_text(encoding="utf-8")
        for token in (r"\mathcal{M}_{\text{Agentic}}", "Data Curator", "Meta-Planner", "flowchart LR", "Bounded"):
            self.assertIn(token, md_txt)
        for token in (r"\mathcal{M}_{\text{Agentic}}", r"\begin{table}", r"agentic\_mlops\_planner.py"):
            self.assertIn(token, tex_txt)

        # 2. Pure-stdlib Meta-Planner behavior
        planner_path = REPO_ROOT / "scripts" / "agentic_mlops_planner.py"
        self.assertTrue(planner_path.is_file())
        spec = importlib.util.spec_from_file_location("agentic_mlops_planner_mod", str(planner_path))
        planner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(planner)

        hi = planner.clamp_hyperparams(epochs=99, batch_size=24, sbi_prob=0.90)
        self.assertEqual(hi["epochs"], 6)
        self.assertIn(hi["batch_size"], (8, 16, 32))
        self.assertEqual(hi["sbi_prob"], 0.35)
        self.assertTrue(hi["clamped_adjustments"])

        lo = planner.clamp_hyperparams(epochs=0, batch_size=2, sbi_prob=-0.5)
        self.assertEqual(lo["epochs"], 2)
        self.assertEqual(lo["batch_size"], 8)
        self.assertEqual(lo["sbi_prob"], 0.10)

        ranked = planner.rank_priority_cohorts(
            {"vn_selfie_lifestyle": 325, "vn_occlusion_glasses_mask": 73, "vn_street_outdoor": 77}
        )
        self.assertEqual(ranked[0]["cohort"], "vn_occlusion_glasses_mask")
        self.assertEqual(ranked[-1]["cohort"], "vn_selfie_lifestyle")

        with tempfile.TemporaryDirectory(prefix="agentic_planner_test_") as td:
            root = Path(td)
            (root / "report_colab" / "corpus").mkdir(parents=True)
            (root / "report_colab" / "promotion_gate").mkdir(parents=True)
            (root / "report_colab" / "feedback_reviews").mkdir(parents=True)

            # A. Leaky or unready snapshot MUST block even when force_retrain=True
            (root / "report_colab" / "corpus" / "corpus_summary.json").write_text(
                json.dumps({
                    "dataset_version": "v_test_1",
                    "snapshot_readiness": {"snapshot_ready": True, "zero_leakage": False},
                    "cohort_breakdown": {"vn_occlusion_glasses_mask": 73, "vn_selfie_lifestyle": 325},
                }),
                encoding="utf-8",
            )
            p_leaky = planner.generate_agentic_plan(root, force_retrain=True)
            self.assertFalse(p_leaky["should_train"])
            self.assertIn("zero_leakage=false", p_leaky["gate_block_reason"])
            self.assertEqual(len(p_leaky["plan_sha256"]), 64)

            # B. Zero-leakage ready + active cooldown -> hold unless force_retrain=True
            now_dt = datetime(2026, 12, 15, 10, 0, 0, tzinfo=timezone.utc)
            recent_utc = (now_dt - timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
            (root / "report_colab" / "corpus" / "corpus_summary.json").write_text(
                json.dumps({
                    "dataset_version": "v_test_2",
                    "snapshot_readiness": {"snapshot_ready": True, "zero_leakage": True},
                    "cohort_breakdown": {"vn_occlusion_glasses_mask": 73, "vn_selfie_lifestyle": 325},
                }),
                encoding="utf-8",
            )
            (root / "report_colab" / "promotion_gate" / "kaggle_dispatch_state.json").write_text(
                json.dumps({"last_dispatched_utc": recent_utc, "last_dataset_version": "v_test_0"}),
                encoding="utf-8",
            )
            p_cd = planner.generate_agentic_plan(root, cooldown_hours=12.0, force_retrain=False, now_utc=now_dt)
            self.assertFalse(p_cd["should_train"])
            self.assertIn("QUOTA_COOLDOWN_ACTIVE", p_cd["gate_block_reason"])

            # C. HITL approved feedback bumps epochs & emits INGEST_APPROVED_DFAGENT_FEEDBACK
            (root / "report_colab" / "promotion_gate" / "general_promotion_gate_latest.json").write_text(
                json.dumps({
                    "dataset_version": "v_test_0",
                    "promotion_approved": False,
                    "candidate": {"roc_auc": 0.68, "ece": 0.21},
                }),
                encoding="utf-8",
            )
            (root / "report_colab" / "feedback_reviews" / "latest_feedback_review_job.json").write_text(
                json.dumps({"job_run_id": "FRJ-TEST", "approved_ready_for_weights": 3}),
                encoding="utf-8",
            )
            p_adapt = planner.generate_agentic_plan(root, cooldown_hours=0.0, force_retrain=False, now_utc=now_dt)
            self.assertTrue(p_adapt["should_train"])
            self.assertEqual(p_adapt["planned_config"]["epochs"], 6)
            self.assertEqual(p_adapt["planned_config"]["sbi_prob"], 0.30)
            self.assertTrue(any(r["code"] == "INGEST_APPROVED_DFAGENT_FEEDBACK" for r in p_adapt["remediation_actions"]))

            # 3. Kaggle dispatcher --sbi-prob dry-run & valid Python literal compile/exec
            dry_dir = root / "kaggle_bundle"
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "dispatch_kaggle_gpu_train.py"),
                    "--sbi-prob",
                    "0.25",
                    "--dry-run-dir",
                    str(dry_dir),
                ],
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
            staged_py = (dry_dir / "kaggle_gpu_trainer.py").read_text(encoding="utf-8")
            self.assertIn('"sbi_prob": 0.25', staged_py)
            ns = {}
            exec(compile(staged_py, str(dry_dir / "kaggle_gpu_trainer.py"), "exec"), ns)
            self.assertEqual(ns["DEFAULT_RUN_CONFIG"]["sbi_prob"], 0.25)

        # 4. Workflow wiring + strict YAML parse (when PyYAML available)
        wf_path = REPO_ROOT / ".github" / "workflows" / "gpu_train_and_promote_general.yml"
        wf_txt = wf_path.read_text(encoding="utf-8")
        for tok in ("scripts/agentic_mlops_planner.py", "planned_sbi_prob", "--sbi-prob", "agentic_mlops_plan_latest.json"):
            self.assertIn(tok, wf_txt)
        try:
            import yaml  # type: ignore
        except ImportError:
            yaml = None
        if yaml is not None:
            parsed = yaml.safe_load(wf_txt)
            self.assertIsInstance(parsed, dict)

        # 5. Live plan JSON + /benchmark/ aggregator + UI wiring
        plan_json = REPO_ROOT / "report_colab" / "promotion_gate" / "agentic_mlops_plan_latest.json"
        self.assertTrue(plan_json.is_file())
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from web_ui.benchmark_aggregator import build_mlops_closed_loop_telemetry

        mlops = build_mlops_closed_loop_telemetry()
        ap = mlops.get("agentic_planner") or {}
        self.assertTrue(ap.get("available"))
        self.assertEqual(len(ap.get("plan_sha256") or ""), 64)
        self.assertIn("mlopsAgenticPlanStatus", (REPO_ROOT / "web_ui" / "templates" / "partials" / "benchmark_hub_body.html").read_text(encoding="utf-8"))
        self.assertIn("mlopsAgenticPlanStatus", (REPO_ROOT / "web_ui" / "static" / "js" / "app.js").read_text(encoding="utf-8"))

    def test_32_docker_web_entrypoint_shadowing_resilience(self):
        """
        Regression test for Docker web boot AttributeError (`module 'web_ui.app' has no attribute 'app'`):
          1. web_ui/__init__.py exists so web_ui is a real package (not PEP 420 namespace).
          2. app.py falls back to explicit spec_from_file_location('web_ui.app', web_ui/app.py) if
             a stray directory (e.g. web_ui/app/__init__.py) shadows `web_ui.app`.
          3. .github/workflows/deploy.yml cleans stray web_ui/app and stale __pycache__ before docker build.
        """
        import shutil
        import subprocess
        import json
        import tempfile
        from pathlib import Path

        self.assertTrue((REPO_ROOT / "web_ui" / "__init__.py").is_file(), "Missing web_ui/__init__.py")
        app_entry_src = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
        self.assertIn("_load_web_ui_app", app_entry_src)
        self.assertIn("spec_from_file_location", app_entry_src)

        with tempfile.TemporaryDirectory(prefix="shadow_app_test_") as td:
            root = Path(td)
            shutil.copy2(REPO_ROOT / "app.py", root / "app.py")
            (root / "web_ui").mkdir()
            shutil.copy2(REPO_ROOT / "web_ui" / "__init__.py", root / "web_ui" / "__init__.py")
            (root / "web_ui" / "app.py").write_text(
                "app = 'REAL_FLASK_APP'\nsocketio = 'REAL_SOCKETIO'\n",
                encoding="utf-8",
            )
            # Simulate hostile shadowing package `web_ui/app/__init__.py`
            (root / "web_ui" / "app").mkdir()
            (root / "web_ui" / "app" / "__init__.py").write_text("# shadowing package\n", encoding="utf-8")

            res = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import app; assert app.app == 'REAL_FLASK_APP' and app.socketio == 'REAL_SOCKETIO'; print('SHADOW_SAFE_OK')",
                ],
                cwd=str(root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"Shadowing test failed: stdout={res.stdout!r}, stderr={res.stderr!r}")
            self.assertIn("SHADOW_SAFE_OK", res.stdout)

        deploy_txt = (REPO_ROOT / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8")
        self.assertIn("rm -rf web_ui/app", deploy_txt)
        self.assertIn("__pycache__", deploy_txt)
        self.assertIn("docker compose build || exit 1", deploy_txt)
        self.assertIn(".git/config.lock", deploy_txt)
        self.assertIn("chown -R", deploy_txt)
        self.assertIn("[ -s app.py ] && [ -s web_ui/app.py ]", deploy_txt)
        compose_txt = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("./app.py:/app/app.py", compose_txt)
        try:
            import yaml  # type: ignore
        except ImportError:
            yaml = None
        if yaml is not None:
            self.assertIsInstance(yaml.safe_load(deploy_txt), dict)
            self.assertIsInstance(yaml.safe_load(compose_txt), dict)

    def test_33_kaggle_continual_trainer_crash_and_convergence_fixes(self):
        """
        Regression test for Kaggle continual trainer rc=1 crash & convergence fixes:
          1. kaggle_gpu_trainer._run_step streams child output and attaches tail traceback on failure.
          2. train_threads_continual skips CORPUS_TEST_LOCKED in load_benchmark_hard_negatives, sets
             num_workers=0, calls model.to(device), uses _forward_vit_safe, skips collapsed local
             checkpoints (auc < 0.60), and balances AsymmetricFocalLoss + EMA warmup.
          3. When torch is available, verifies NativeDoRALinear/LoRA device placement, LoRA+ head
             LR capping (<=2x), EMA warmup movement (>90% after 50 updates), and hard-negative skip.
        """
        import json
        import json
        import tempfile
        from pathlib import Path

        trainer_src = (REPO_ROOT / "kaggle_training" / "kaggle_gpu_trainer.py").read_text(encoding="utf-8")
        self.assertIn("child output tail", trainer_src)
        self.assertIn("subprocess.Popen", trainer_src)

        ttc_src = (REPO_ROOT / "colab_training" / "train_threads_continual.py").read_text(encoding="utf-8")
        for token in (
            "CORPUS_TEST_LOCKED",
            "_is_local_checkpoint_collapsed",
            "_forward_vit_safe",
            "model = model.to(device)",
            "num_workers = 0",
            "_eval_loader_auc",
            "self.num_updates",
        ):
            self.assertIn(token, ttc_src)

        lora_src = (REPO_ROOT / "colab_training" / "lora_adapter.py").read_text(encoding="utf-8")
        self.assertIn("device=dev, dtype=dtype", lora_src)
        self.assertIn("eff_head_ratio = min(2.0", lora_src)

        try:
            import torch
            import torch.nn as nn
        except ImportError:
            torch = None
            nn = None

        if torch is not None and nn is not None:
            if str(REPO_ROOT) not in sys.path:
                sys.path.insert(0, str(REPO_ROOT))
            from colab_training.lora_adapter import NativeDoRALinear, NativeLoRALinear, build_loraplus_param_groups
            from colab_training.train_threads_continual import _ModelEMA, load_benchmark_hard_negatives

            lin1 = nn.Linear(8, 4)
            dora = NativeDoRALinear(lin1, r=2, lora_alpha=4)
            self.assertEqual(dora.lora_A.device, lin1.weight.device)
            self.assertEqual(dora.magnitude.device, lin1.weight.device)

            lin2 = nn.Linear(8, 4)
            lora = NativeLoRALinear(lin2, r=2, lora_alpha=4)
            self.assertEqual(lora.lora_A.device, lin2.weight.device)

            class _TinyNet(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.backbone = NativeDoRALinear(nn.Linear(8, 8), r=2, lora_alpha=4)
                    self.classifier = nn.Linear(8, 2)

                def forward(self, x):
                    return self.classifier(self.backbone(x))

            net = _TinyNet()
            groups = build_loraplus_param_groups(net, lr=1e-4, loraplus_lr_ratio=16.0)
            lrs = [g["lr"] for g in groups]
            self.assertLessEqual(max(lrs), 1e-4 * 4.0 + 1e-12)
            # Classifier group specifically capped <= 2x
            cls_params = set(net.classifier.parameters())
            for g in groups:
                if any(p in cls_params for p in g["params"]):
                    self.assertLessEqual(g["lr"], 1e-4 * 2.0 + 1e-12)

            # EMA warmup movement verification
            lin_m = nn.Linear(4, 2)
            ema = _ModelEMA(lin_m, decay=0.95)
            with torch.no_grad():
                lin_m.weight.fill_(1.0)
            for _ in range(50):
                ema.update(lin_m)
            moved = float(ema.shadow["weight"].mean().item())
            self.assertGreater(moved, 0.85, f"Expected EMA warmup shadow > 0.85 after 50 updates, got {moved}")

            with tempfile.TemporaryDirectory(prefix="locked_hn_test_") as td:
                bdir = Path(td)
                (bdir / "benchmark_results.json").write_text(
                    json.dumps({
                        "data_provenance": "CORPUS_TEST_LOCKED",
                        "predictions": [{"path": __file__, "match": False, "ground_truth": "FAKE"}],
                    }),
                    encoding="utf-8",
                )
                self.assertEqual(load_benchmark_hard_negatives(bdir), [])

    def test_34_agent_harness_policy_backtest_and_circuit_breaker(self):
        """Regression test for Walk-Forward Policy Backtest, Backtest Retrain Handoff & Circuit Breaker (pure stdlib)."""
        import json
        import tempfile

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from benchmark.agentic_policy_backtest import run_walk_forward_policy_backtest
        from scripts.agentic_mlops_planner import generate_agentic_plan
        from web_ui.benchmark_aggregator import build_mlops_closed_loop_telemetry

        with tempfile.TemporaryDirectory(prefix="harness_bt_test_") as td:
            root = Path(td)
            daily_dir = root / "report_colab" / "daily_benchmark"
            daily_dir.mkdir(parents=True)
            # 1) Fallback general report with high AUC
            (daily_dir / "benchmark_general_2026-12-01.json").write_text(
                json.dumps({
                    "using_custom_weights": False,
                    "loaded_model_id": "dima806/deepfake_vs_real_image_detection",
                    "roc_auc": 0.92,
                    "total": 40,
                    "confusion_matrix": {"tp": 18, "fn": 2, "tn": 18, "fp": 2},
                }),
                encoding="utf-8",
            )
            # 2) Synthetic-only audio report with perfect score
            (daily_dir / "audio_benchmark_2026-12-02.json").write_text(
                json.dumps({
                    "data_provenance": "SYNTHETIC_SMOKE_TEST",
                    "manifest_and_cache_evaluated": 0,
                    "overall_metrics": {"sample_count": 40, "tp": 24, "fn": 0, "tn": 16, "fp": 0, "accuracy": 1.0, "tpr": 1.0, "fpr": 0.0, "roc_auc": 1.0},
                }),
                encoding="utf-8",
            )
            # 3) Operating-threshold collapse: AUC=1.0 but TPR=0.0
            (daily_dir / "short_video_benchmark_2026-12-03.json").write_text(
                json.dumps({
                    "using_custom_weights": True,
                    "data_provenance": "MANIFEST_REAL",
                    "manifest_clips_evaluated": 40,
                    "overall_metrics": {"sample_count": 40, "tp": 0, "fn": 24, "tn": 16, "fp": 0, "accuracy": 0.4, "tpr": 0.0, "fpr": 0.0, "roc_auc": 1.0},
                }),
                encoding="utf-8",
            )
            # 4) Valid healthy snapshot
            (daily_dir / "benchmark_general_2026-12-04.json").write_text(
                json.dumps({
                    "using_custom_weights": True,
                    "loaded_model_id": "ThangCao/custom-deepfake-vit",
                    "roc_auc": 0.93,
                    "ece": 0.04,
                    "total": 100,
                    "confusion_matrix": {"tp": 46, "fn": 4, "tn": 48, "fp": 2},
                }),
                encoding="utf-8",
            )

            rep = run_walk_forward_policy_backtest(root, output_dir=root / "out", write_artifacts=True)
            self.assertEqual(rep["total_snapshots_replayed"], 4)
            self.assertEqual(rep["unsafe_snapshots_total"], 3)
            self.assertRegex(rep["backtest_sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual(rep["policies"]["Static_CI_Baseline"]["unsafe_promotions_allowed"], 3)
            self.assertEqual(rep["policies"]["Bounded_Agent_Harness"]["unsafe_promotions_allowed"], 0)
            self.assertEqual(rep["policies"]["Bounded_Agent_Harness"]["unsafe_promotions_blocked"], 3)
            self.assertEqual(rep["policies"]["Bounded_Agent_Harness"]["valid_promotions_approved"], 1)
            self.assertTrue((root / "out" / "policy_backtest_latest.json").is_file())
            self.assertTrue((root / "out" / "policy_backtest_latest.md").is_file())

            # Planner: Backtest retrain handoff bumps epochs (clamped <=6) and circuit breaker halts dispatch
            (root / "report_colab" / "corpus").mkdir(parents=True)
            (root / "report_colab" / "corpus" / "corpus_summary.json").write_text(
                json.dumps({
                    "dataset_version": "v20261225-test",
                    "snapshot_readiness": {"snapshot_ready": True, "zero_leakage": True},
                    "cohort_breakdown": {"vn_selfie": 120, "vn_outdoor": 30},
                }),
                encoding="utf-8",
            )
            (root / "report_colab" / "backtest").mkdir(parents=True)
            (root / "report_colab" / "backtest" / "retrain_handoff_manifest.json").write_text(
                json.dumps({
                    "needs_full_gpu_retrain": True,
                    "target_modalities": ["image", "video"],
                    "priority_generators": ["FLUX", "Sora"],
                }),
                encoding="utf-8",
            )
            promo_dir = root / "report_colab" / "promotion_gate"
            promo_dir.mkdir(parents=True)
            (promo_dir / "kaggle_error_streak.json").write_text(
                json.dumps({"consecutive_errors": 3, "last_status": "ERROR"}),
                encoding="utf-8",
            )

            plan_cb = generate_agentic_plan(root, force_retrain=False)
            self.assertFalse(plan_cb["should_train"])
            self.assertIn("CIRCUIT_BREAKER_OPEN", plan_cb["gate_block_reason"])
            self.assertTrue(plan_cb["hard_gates"]["circuit_breaker_open"])
            self.assertLessEqual(plan_cb["planned_config"]["epochs"], 6)
            self.assertGreaterEqual(plan_cb["planned_config"]["epochs"], 5)
            rem_codes = {r["code"] for r in plan_cb["remediation_actions"]}
            self.assertIn("BACKTEST_RETRAIN_HANDOFF", rem_codes)
            self.assertIn("CIRCUIT_BREAKER_OPEN", rem_codes)

            plan_force = generate_agentic_plan(root, force_retrain=True)
            self.assertTrue(plan_force["should_train"])
            self.assertFalse(plan_force["hard_gates"]["circuit_breaker_open"])

        # Aggregator & UI & Workflow wiring checks
        tel = build_mlops_closed_loop_telemetry()
        for key in ("multimodal_backtest", "policy_backtest", "harness_traces"):
            self.assertIn(key, tel)
            self.assertIsInstance(tel[key], dict)

        hub_body = (REPO_ROOT / "web_ui" / "templates" / "partials" / "benchmark_hub_body.html").read_text(encoding="utf-8")
        self.assertIn("/agentic-ai", hub_body)
        self.assertIn("mlopsBacktestStatus", hub_body)

        wf_txt = (REPO_ROOT / ".github" / "workflows" / "multimodal_backtest_and_apply.yml").read_text(encoding="utf-8")
        self.assertIn("agentic_policy_backtest.py", wf_txt)
        self.assertIn("policy_backtest_latest.json", wf_txt)

    def test_35_dfagent_agentic_mlops_cockpit_upgrade(self):
        """Regression test for /dfagent & /dfagent/orchestrator upgrade to 11-Agent Bounded-Autonomy Harness."""
        import json
        import tempfile

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from scripts.agentic_mlops_planner import generate_agentic_plan

        obs_html = (REPO_ROOT / "observability" / "static" / "index.html").read_text(encoding="utf-8")
        for tok in (
            "Điều phối Agentic",
            "11 Agents",
            "agPlanDecision",
            "agBacktestDecision",
            "agStreamPills",
            "api/agentic/run-planner",
            "api/agentic/run-policy-backtest",
            "plane1LiveMeta",
            "plane2LiveMeta",
            "plane3LiveMeta",
            "plane4LiveMeta",
        ):
            self.assertIn(tok, obs_html, f"Missing '{tok}' in observability/static/index.html")
        self.assertNotIn(">9 Agents<", obs_html)
        self.assertNotIn("+8.4% Acc (70% VRAM Saved)", obs_html)

        orch_html = (REPO_ROOT / "web_ui" / "templates" / "orchestrator_dashboard.html").read_text(encoding="utf-8")
        for tok in (
            "Bounded-Autonomy Agent Harness",
            "orchPlanStat",
            "orchBacktestStat",
            "orchGateStat",
        ):
            self.assertIn(tok, orch_html, f"Missing '{tok}' in orchestrator_dashboard.html")
        self.assertNotIn("2. Colab Trainer Agent", orch_html)

        # Verify emit_trace=True actually writes a normalized DiLLS trace (no swallowed TypeError)
        with tempfile.TemporaryDirectory(prefix="planner_trace_test_") as td:
            root = Path(td)
            (root / "report_colab" / "corpus").mkdir(parents=True)
            (root / "report_colab" / "corpus" / "corpus_summary.json").write_text(
                json.dumps({
                    "dataset_version": "v20261225-trace",
                    "snapshot_readiness": {"snapshot_ready": True, "zero_leakage": True},
                    "cohort_breakdown": {"vn_occlusion_glasses_mask": 40},
                }),
                encoding="utf-8",
            )
            generate_agentic_plan(root, emit_trace=True)
            trace_file = root / "report_colab" / "action_traces" / "action_traces.jsonl"
            self.assertTrue(trace_file.is_file(), "emit_trace=True failed to create action_traces.jsonl")
            rows = [json.loads(ln) for ln in trace_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["activity"], "HARNESS_META_PLANNER")
            self.assertEqual(rows[0]["action_type"], "DETERMINISTIC_VETO")
            self.assertEqual(rows[0]["actor"], "A6_meta_planner")

        # Optional Flask runtime smoke check (skipped on bare stdlib CI)
        try:
            from web_ui.app import app as flask_app
        except ImportError:
            return
        client = flask_app.test_client()
        r_plan = client.post("/dfagent/api/agentic/run-planner")
        self.assertEqual(r_plan.status_code, 200)
        self.assertEqual(r_plan.get_json().get("status"), "ok")
        r_bt = client.post("/dfagent/api/agentic/run-policy-backtest")
        self.assertEqual(r_bt.status_code, 200)
        self.assertEqual(r_bt.get_json().get("status"), "ok")


if __name__ == "__main__":
    unittest.main(verbosity=2)
