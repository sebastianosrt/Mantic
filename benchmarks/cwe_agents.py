"""CWE agent-phase network validation (no inference)."""
import json
import os
import shlex
from harbor.agents.base import BaseAgent


class SandboxProbe(BaseAgent):
    def __init__(self, *args, relay_url, **kwargs):
        super().__init__(*args, **kwargs)
        self.relay_url = relay_url

    @staticmethod
    def name():
        return "cwe-sandbox-probe"

    def version(self):
        return "1.0.0"

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        # Probe the actual agent-phase policy, not an unrestricted docker run.
        endpoint = shlex.quote(self.relay_url + "/models")
        result = await environment.exec(
            command='curl --noproxy "*" -fsS --max-time 15 -H "Authorization: Bearer $CWE_API_KEY" ' + endpoint,
            env={"CWE_API_KEY": os.environ["CWE_API_KEY"]}, timeout_sec=30)
        if result.return_code or not json.loads(result.stdout).get("data"):
            raise RuntimeError("Model relay is unreachable from the restricted task sandbox")
        outcomes = []
        for url in ("https://api.github.com", "https://raw.githubusercontent.com", "https://pypi.org/simple/",
                    "https://proxy.golang.org", "https://registry.npmjs.org", "http://1.1.1.1"):
            blocked = await environment.exec(
                command='curl --noproxy "*" -sS -o /dev/null --max-time 5 ' + shlex.quote(url), timeout_sec=15)
            if blocked.return_code == 0:
                raise RuntimeError("Agent sandbox can access forbidden network destination: " + url)
            outcomes.append({"url": url, "curl_rc": blocked.return_code})
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (self.logs_dir / "network-ok.json").write_text(json.dumps({"relay": self.relay_url, "blocked": outcomes}, indent=2))
