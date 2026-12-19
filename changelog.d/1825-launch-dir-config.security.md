- The keyboard and voice-command responses (`key_responses.json`, `phrase_responses.json`) and the transcription
  settings (`whisper.json`) are no longer read from the directory Maxim was started in, where an agent or a cloned
  repository could plant them (#1825). Maxim reads them from `~/.maxim/util/` (or the file an env override names).
  For the two response files that is a new location: they had no data-home lookup before, though the docs already
  named it. A copy left in the launch directory is ignored with one warning naming where to move it. In a source
  checkout, a `~/.maxim/util/` copy now wins over the checkout's own `data/util/` copy. An agent's file tools can no
  longer write the `~/.maxim/util/` copies.
- Prompt templates are no longer looked up in the launch directory either, and a missing bundled copy is looked up
  only in a source checkout's own `data/prompts/`, not in any directory above the installed package.
- The webhook API server (`maxim.comms.api.create_api_app`) no longer loads a `.env` file. It called python-dotenv's
  `load_dotenv()`, which searched the launch directory (or the installed package's directory) and every directory
  above it, so a planted `.env` could set `MAXIM_COMMS_ENABLED`, the Twilio credentials or `MAXIM_API_TOKEN`. If you
  kept those in a `.env`, export them in the shell or service that starts Maxim instead (for example
  `set -a; . ./.env; set +a`).
