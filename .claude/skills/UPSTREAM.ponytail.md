# Vendored: ponytail

`ponytail/`, `ponytail-review/`, `ponytail-audit/` and `ponytail-debt/` are
byte-for-byte copies of the `skills/` directory of
[DietrichGebert/ponytail](https://github.com/DietrichGebert/ponytail), pinned at
commit `96608e078b2d5ea607c5c3b8b5a54d1c1fba6846` (2026-10-29, plugin version
5.3.3). MIT licensed; the notice is in `LICENSE.ponytail`.

They are vendored rather than installed as a plugin
(`/plugin marketplace add DietrichGebert/ponytail`) so that every contributor
and every agent run in this repo gets the same rules without per-machine setup,
and so the text we review against is pinned in git.

`.agents/rules/ponytail.md` is the same prompt in the form read by agents that
load a rules file instead of skills (Cursor, Copilot, Codex, Gemini, …) — it is
upstream's `.agents/rules/ponytail.md` unchanged.

Not vendored: upstream's Node hooks (`hooks/`), the status band, and the
`ponytail-gain`/`ponytail-help` skills. The hooks exist to auto-activate the
mode and to write a per-turn cost/token row to `~/.config/ponytail/band/` or an
optional webhook; we do not want per-turn telemetry in a shared research repo,
and CLAUDE.md turning the mode on is enough.

## Updating

```bash
B=https://raw.githubusercontent.com/DietrichGebert/ponytail/main
for s in ponytail ponytail-review ponytail-audit ponytail-debt; do
  curl -sS -o ".claude/skills/$s/SKILL.md" "$B/skills/$s/SKILL.md"
done
curl -sS -o .agents/rules/ponytail.md "$B/.agents/rules/ponytail.md"
```

Then bump the commit above, and re-read the diff: these files are the review
contract, so an upstream change is a change to our standards, not a dependency
bump.
