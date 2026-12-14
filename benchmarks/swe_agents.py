"""Small compatibility/validation adapters around Scale's pinned reference agents."""
import json
import os
import shlex

from harbor.agents.base import BaseAgent
from locked_mini_swe import LockedMiniSwe
from patch_replay import PatchReplayAgent


class ReferenceMiniSwe(LockedMiniSwe):
    async def exec_as_agent(self, environment, command, **kwargs):
        # Keep the local model client pinned as well as the agent itself.
        command = command.replace("--with litellm ", "--with litellm==1.108.4 ")
        return await super().exec_as_agent(environment, command, **kwargs)


class StrictPatchReplay(PatchReplayAgent):
    def _find_patch(self, task_name):
        matches = []
        for result in self._source_job.glob("*/result.json"):
            trial = json.loads(result.read_text())
            if trial["task_name"].split("/")[-1] == task_name:
                matches.append(result.parent / "agent" / self._patch_name)
        if len(matches) != 1 or not matches[0].is_file():
            raise RuntimeError("Missing/ambiguous source patch for " + task_name)
        return matches[0]

    async def run(self, instruction, environment, context):
        await super().run(instruction, environment, context)
        replay = json.loads((self.logs_dir / "replay.json").read_text())
        if replay.get("apply_rc", 0) != 0:
            raise RuntimeError("Patch replay failed; refusing a score from a partial apply")


class SandboxProbe(BaseAgent):
    def __init__(self, *args, relay_url, **kwargs):
        super().__init__(*args, **kwargs)
        self.relay_url = relay_url

    @staticmethod
    def name():
        return "swe-sandbox-probe"

    def version(self):
        return "1.0.0"

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        # Probe the actual agent-phase policy, not an unrestricted docker run.
        endpoint = shlex.quote(self.relay_url + "/models")
        result = await environment.exec(
            command='curl --noproxy "*" -fsS --max-time 15 -H "Authorization: Bearer $SWE_API_KEY" ' + endpoint,
            env={"SWE_API_KEY": os.environ["SWE_API_KEY"]}, timeout_sec=30)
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
