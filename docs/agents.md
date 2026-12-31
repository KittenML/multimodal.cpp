# Use it from coding agents

`multimodal mcp` gives an agent your downloaded models as tools: `list_models`, `speak`, `transcribe`, `make_image` and `make_video`. The agent keeps its own chat model.

First [install Multimodal.cpp](install.md) and pull the models you want:

```sh
multimodal pull kokoro
multimodal pull whisper-turbo
```

Then add the server to your agent. If it does not find `multimodal`, write the full path.

| Agent | Add the server | A tool call stops after | For longer calls |
| --- | --- | --- | --- |
| [Claude Code](#claude-code) | `claude mcp add multimodal -- multimodal mcp` | No short limit | Nothing to set |
| [Codex CLI](#codex-cli) | `codex mcp add multimodal -- multimodal mcp` | 5 minutes | `tool_timeout_sec` |
| [OpenCode](#opencode) | `opencode.json` | No short limit | Nothing to set |
| [Hermes Agent](#hermes-agent) | `hermes mcp add multimodal -- multimodal mcp` | 5 minutes | `timeout` |
| [OpenClaw](#openclaw) | `openclaw mcp add multimodal --command multimodal --arg mcp` | 1 minute | `--timeout` |
| [Cursor](#cursor) | `.cursor/mcp.json` | - | - |
| [Cline](#cline) | `cline mcp install --yes multimodal -- multimodal mcp` | 1 minute | `timeout` |

Pictures, videos, long texts and long recordings can take longer than these limits, so raise them. The values below allow one hour.

Ask for a model by name, for example "Read notes.txt aloud with Kokoro".

## Claude Code

The plugin adds the tools and the [skill](#agent-skill):

```sh
claude plugin marketplace add KittenML/multimodal.cpp
claude plugin install multimodal@multimodal-cpp
```

For the tools alone, use the command in the table.

## Codex CLI

Run the command in the table, then add the last line in `~/.codex/config.toml`:

```toml
[mcp_servers.multimodal]
command = "multimodal"
args = ["mcp"]
tool_timeout_sec = 3600
```

`codex exec` cannot ask before it calls a tool. To allow these tools there, also add `default_tools_approval_mode = "approve"`.

## OpenCode

Add this to `opencode.json` in your project, or to `~/.config/opencode/opencode.json`:

```json
{
  "mcp": {
    "multimodal": { "type": "local", "command": ["multimodal", "mcp"] }
  }
}
```

## Hermes Agent

Run the command in the table, then add `timeout` in `~/.hermes/config.yaml`:

```yaml
mcp_servers:
  multimodal:
    command: multimodal
    args:
      - mcp
    enabled: true
    timeout: 3600
```

Hermes can also use `multimodal serve` for its own voice and pictures. Set this in the same file, and `MULTIMODAL_API_KEY=local` in `~/.hermes/.env`:

```yaml
tts:
  provider: openai
  openai:
    base_url: http://127.0.0.1:8000/v1
    api_key: local
    model: kokoro
    voice: af_heart
stt:
  provider: openai
  openai:
    base_url: http://127.0.0.1:8000/v1
    api_key: local
    model: whisper-turbo
image_gen:
  provider: openai
  openai:
    base_url: http://127.0.0.1:8000/v1
    model: flux-3-image-klein:q4_k
    key_env: MULTIMODAL_API_KEY
```

Pull `flux-3-image-klein:q4_k` for pictures.

## OpenClaw

```sh
openclaw mcp add multimodal --command multimodal --arg mcp
openclaw mcp configure multimodal --timeout 3600
```

## Cursor

Add this to `.cursor/mcp.json` in your project, or to `~/.cursor/mcp.json`:

```json
{"mcpServers": {"multimodal": {"command": "multimodal", "args": ["mcp"]}}}
```

In the Cursor CLI, approve it once with `cursor-agent mcp enable multimodal`.

## Cline

Run the command in the table, then add `timeout` in `~/.cline/data/settings/cline_mcp_settings.json`:

```json
{
  "mcpServers": {
    "multimodal": {
      "transport": { "type": "stdio", "command": "multimodal", "args": ["mcp"] },
      "timeout": 3600
    }
  }
}
```

## Agent skill

The [skill](../plugins/multimodal/skills/multimodal/SKILL.md) teaches an agent the `multimodal` commands. The Claude Code plugin includes it. For Codex CLI, OpenCode, OpenClaw and Cline, save it in `~/.agents/skills`:

```sh
mkdir -p ~/.agents/skills/multimodal
curl -fsSL https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/plugins/multimodal/skills/multimodal/SKILL.md -o ~/.agents/skills/multimodal/SKILL.md
```

For Hermes Agent, use `~/.hermes/skills/multimodal` in its place.
