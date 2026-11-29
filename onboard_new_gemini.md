# Onboarding a New Gemini Agent (Headless Linux / RSI)

This runbook captures the exact, working path to mint and run a headless Gemini agent (such as Gemini 4 Neon) on a Linux orchestrator host, avoiding the pitfalls encountered during initial bring-up.

## 1. Use Antigravity CLI (`agy`), NOT `@google/gemini-cli`

**Pitfall:** Installing `@google/gemini-cli` via npm requires Node `>= 20` (often newer than distro Node), does not expose Gemini 4 Neon model IDs (`gemini --list-models` only lists older models), and Google rejects individual Google OAuth on `gemini-cli` with:

> `This client is no longer supported for Gemini Code Assist for individuals. To continue using Gemini, please migrate to the Antigravity suite of products: https://antigravity.google`

**Fix:** Install the native **Antigravity CLI (`agy`)** binary directly instead:

```bash
curl -fsSL https://antigravity.google/cli/install.sh | bash
export PATH="$HOME/.local/bin:$PATH"
agy --version
```

No Node runtime upgrade is needed; `agy` installs a standalone binary to `$HOME/.local/bin/agy`.

## 2. One-Time Headless OAuth Sign-In (in `tmux`)

Start `agy` inside a wide `tmux` session so the OAuth URL does not get truncated:

```bash
tmux new-session -d -s <lane>-login -x 160 -y 45 \
  'export PATH="$HOME/.local/bin:$PATH"; NO_BROWSER=true agy'
```

1. Wait ~4 s, then press `Enter` to select `1. Google OAuth`:
   ```bash
   tmux send-keys -t <lane>-login Enter
   ```
2. Capture the full URL with line-joining (`-J`) so line wraps do not break query parameters:
   ```bash
   tmux capture-pane -t <lane>-login -p -J -S -50
   ```
3. Give the URL to the user. Complete authorization within ~5 minutes (the OAuth prompt times out if left idle).
4. Submit the pasted authorization code literally (`-l`) followed by `Enter`:
   ```bash
   tmux send-keys -t <lane>-login -l '<AUTH_CODE>'
   tmux send-keys -t <lane>-login Enter
   ```
5. Wait ~6 s, confirm the TUI advances past sign-in, then kill the temporary `tmux` session:
   ```bash
   tmux kill-session -t <lane>-login
   ```

## 3. Discover and Pin the Exact Model ID (Never Guess)

List available models after signing in:

```bash
agy models
```

Pick the exact model ID returned (for example `gemini-4-neon-high`) and pin it in `$HOME/.gemini/antigravity-cli/settings.json`:

```json
{
  "model": "gemini-4-neon-high"
}
```

## 4. Verify Headless Execution Before Doing Anything Else

Always run a 1-turn JSON smoke test to confirm auth, model access, and structured usage output:

```bash
NO_BROWSER=true agy \
  --model gemini-4-neon-high \
  --dangerously-skip-permissions \
  -p "Reply with ONLY the word OK" \
  --output-format json
```

Confirm `"status": "SUCCESS"` and non-zero `usage` token fields before enabling any timer.

## 5. Back Up Credentials Immediately

`agy` stores its OAuth token at `$HOME/.gemini/antigravity-cli/antigravity-oauth-token` (mode `0600`). Back up both token and settings to the vault right away so no human ever has to log in again:

```bash
keys add \
  "$HOME/.gemini/antigravity-cli/antigravity-oauth-token" \
  "$HOME/.gemini/antigravity-cli/settings.json"
```

**Never** print, commit, or log token file contents.

## 6. Headless Keepalive + Token Usage Tracking

**Pitfalls to avoid:**
- **Systemd killing the wrapper before usage logging runs:** If `TimeoutStartSec` is shorter than an agent turn, systemd sends `SIGTERM` before post-run usage logging executes. Always pass `--print-timeout` to `agy` *strictly less than* `TimeoutStartSec` (e.g., `--print-timeout 20m` with `TimeoutStartSec=25min`).
- **Overlapping runs:** Guard the wrapper with `flock -n` on a lockfile so only one run executes at a time.
- **`tracedb put` argument syntax:** `tracedb put` takes `--prefix "<prefix>/" <local_path>` (not two positional args), and writes should be serialized with the ingest lock.

Minimal keepalive pattern:

```bash
#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
exec 9>"$LOGDIR/<lane>.lock"
flock -n 9 || exit 0

NO_BROWSER=true agy \
  --model gemini-4-neon-high \
  --dangerously-skip-permissions \
  --print-timeout 20m \
  -p "$(cat "$PROMPT_FILE")" \
  --output-format json >"$LOG_JSON" 2>"$LOG_ERR" || RC=$?
```

Parse the final JSON object's `usage` (`input_tokens`, `output_tokens`, `thinking_tokens`, `cache_read_tokens`, `total_tokens`), `duration_seconds`, `num_turns`, `status`, and `conversation_id` into a per-lane `usage.jsonl`, and sync to traceDB via `tracedb put --prefix "rsi/usage-<lane>/" "$LOGDIR/usage.jsonl"`.

## 7. Quick Checklist for a New Gemini Lane

- [ ] `agy` installed at `$HOME/.local/bin/agy` (skip `@google/gemini-cli`).
- [ ] One-time `NO_BROWSER=true agy` OAuth login completed in `tmux`.
- [ ] Exact model ID verified via `agy models` and pinned in `$HOME/.gemini/antigravity-cli/settings.json`.
- [ ] Headless `agy -p ... --output-format json` smoke test returns `"status": "SUCCESS"`.
- [ ] Token + settings backed up with `keys add` (never printed or committed).
- [ ] Systemd user timer + `flock`-guarded wrapper active with `--print-timeout < TimeoutStartSec`.
- [ ] Usage JSONL parsed and pushed via `tracedb put --prefix`.
- [ ] Ops page written and lane registered.
