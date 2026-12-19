# Configs (Maxim)

This folder contains **version-controlled config templates** and quick reference notes.

## Runtime Locations

Most runtime-editable files live under `data/`:
- Run artifacts (recordings + logs): `data/audio/`, `data/videos/`, `data/images/`, `data/transcript/`, `data/logs/`
- Training sample logs: `data/training/` (e.g., `motor_training_set.jsonl`)
- Motion presets: `data/motion/default_actions.json`
- Default head poses: `data/motion/default_poses.json` (e.g., `centered`)
- Key bindings: `<data home>/util/key_responses.json`, default `~/.maxim/util/` (override via `$MAXIM_KEY_RESPONSES`);
  voice phrases in `phrase_responses.json` and transcription settings in `whisper.json` beside it. Never read from the
  directory Maxim was started in (#1825); a source checkout also reads its own `data/util/` copies.
- Optional local LLM config: `<data home>/config/llm.json` (override via `$MAXIM_LLM_CONFIG`); includes `contemplation`
  key for plan quality settings. Never read from the launch directory (#1806).
- Model artifacts (weights/checkpoints): `data/models/`
- Agent/credential files (optional): `data/agents/`, `data/credentials/`
- Agentic runtime state (one file per loop run, under the data home, not `data/`):
  `<data home>/runtime_state/<AGENT_NAME>/state_<run_id>_<token>.json` (#1264)

## Templates

Copy templates from `src/configs/templates/` into the data home (`~/.maxim/util/` for key bindings, `~/.maxim/config/`
for `llm.json`), or point env vars to them, if you want a known-good starting point:
- `src/configs/templates/key_responses.json`
- `src/configs/templates/llm.json`
- `src/configs/templates/default_actions.json`
- `src/configs/templates/default_poses.json`
- `src/configs/templates/motor_cortex.json`
- `src/configs/templates/env.example`
