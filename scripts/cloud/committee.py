"""Check project profiles and exercise SDK dispatch without a provider."""
import tomllib
from pathlib import Path

import yaml
from agents import Agent, Model, ModelResponse, Runner, Usage, set_tracing_disabled
from openai.types.responses import ResponseOutputMessage, ResponseOutputText


class Probe(Model):
    async def get_response(self, *args, **kwargs):
        message = ResponseOutputMessage(
            id="msg_probe", type="message", role="assistant", status="completed",
            content=[ResponseOutputText(type="output_text", text="offline", annotations=[])],
        )
        return ModelResponse(output=[message], usage=Usage(), response_id=None)

    def stream_response(self, *args, **kwargs):
        raise NotImplementedError


def main():
    set_tracing_disabled(True)
    config = tomllib.loads(Path(".codex/config.toml").read_text())
    assert config["mcp_servers"]["alpaca"]["enabled"] is False
    skills = set()
    for path in Path(".agents/skills").glob("*/SKILL.md"):
        meta = yaml.safe_load(path.read_text().split("---", 2)[1])
        assert meta["name"] == path.parent.name and meta["description"]
        skills.add(meta["name"])
    assert {"desk", "learn", "backtest", "quiz", "critique", "explain"} <= skills
    print("Skills:", sorted(skills))
    roles = set()
    for path in sorted(Path(".codex/agents").glob("*.toml")):
        profile = tomllib.loads(path.read_text())
        assert profile["name"] == path.stem and profile["description"]
        assert profile["sandbox_mode"] == "read-only"
        agent = Agent(name=path.stem, instructions=profile["developer_instructions"], model=Probe())
        assert Runner.run_sync(agent, "Offline check").final_output == "offline"
        roles.add(path.stem)
        print("SDK probe OK:", path.stem)
    assert len(roles) >= 12


if __name__ == "__main__":
    main()
