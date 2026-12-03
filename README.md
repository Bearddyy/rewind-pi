# rewind

Lets the [pi](https://github.com/earendil-works/pi) agent cut finished detours and useless
output out of its own context, leaving a short summary behind.

```
you:    generate a cat image
agent:  Running image generation.  -> fails, venv missing
agent:  ...sets up venv, fixes an import...
agent:  rewind()                    -> list of points
agent:  rewind(to="3fa9c1d2", summary="Set up .venv, fixed an import. Next: generate.")
```

The model's context is now:

```
you:    generate a cat image
note:   what was done, files edited, what to do next
agent:  <runs image generation>
```

## Install

Needs pi (tested on 1.7.0) and Python 3.11+ on your PATH. Keep this folder somewhere
permanent, because pi loads it from where it is.

```bash
pi install /path/to/rewind      # all projects
pi install -l /path/to/rewind   # this project only
```

If your Python is not `python3` (`python` on Windows), set `PI_REWIND_PYTHON`.
If you start pi with a `--tools` allowlist, include `rewind` in it.

### From a checkout

pi loads a package straight out of a folder, so cloning is a fine install too, and keeps
`git pull` as your upgrade path.

```bash
git clone git@github.com:Bearddyy/rewind-pi ~/repos/rewind-pi
pi install ~/repos/rewind-pi
```

Or add the folder to `packages` in `~/.pi/agent/settings.json` instead of running
`pi install`:

```json
{
  "packages": ["../../repos/rewind-pi"]
}
```

`packages` entries resolve relative to `~/.pi/agent`; absolute paths work too. Restart pi,
or run `/reload`, after cloning or pulling.

### Check it worked

Start pi and ask it to `rewind()`. It should answer with a list of points it can go back to.
For a closer look, set `"debug": true` and read the Markdown each rewind writes to
`.pi/rewind-debug/`.

## What the agent can do

| Call | Effect |
|---|---|
| `rewind()` | List the points it can go back to, with sizes |
| `rewind(to=ID, summary=...)` | Go back to that point: it stays, everything after it goes |
| `rewind(to="drop_work", summary=...)` | Remove everything after your latest message, without listing first |
| `rewind(to="drop_last", summary=...)` | Remove just the latest tool step, without listing first |
| `rewind(to="cancel")` | Close the list without rewinding |
| `rewind(to="list_all")` | List every point, including older ones |

The chosen point stays, along with its results if it is a tool step. To remove a step or
message as well, the agent picks the point above it.

`drop_last` is refused if a reply, a message from you or a rewind note came after that step.

It is pushed to use this often, including after work that went well, by rules in the system
prompt and by hints added to tool results:

- after one large output;
- after a successful call, once enough tool work has piled up since your last message or the
  last rewind, then again after as much more (at most once per step);
- after a failed call.

With `"aggressive": true`, every tool step instead ends with
`[rewind] 48.2k context (3.4k this turn). Consider rewinding.` (one per step). The first
number is how full the context is, taken from pi, which anchors it on the last real API
response; if pi has no count yet (just after a compaction) it is estimated from the entries
instead, so it misses the system prompt and the tools. The bracket is a rough count of the
work since your last message or the last rewind, whichever was later. It is what has piled up
this turn, not what a rewind is limited to: any older point can be rewound past, up to all of
the context. Each line is roughly 15 tokens and goes when the step is rewound. It replaces the
second hint above; a step that gets one of the other two does not get the line as well.

The `rewind` skill holds longer guidance.

## Settings

Optional. Copy `rewind.example.json` to `~/.pi/agent/rewind.json`, or to `.pi/rewind.json`
in a project (project values win). A project file is read when pi trusts the project. Note
that pi trusts a folder **without asking** if `.pi/rewind.json` is the only thing in it that
could need trust, so check for that file in repositories you did not write.

| Key | Default | Meaning |
|---|---|---|
| `user_messages` | `"remove"` | `"remove"`: your messages inside a rewound stretch go too, and the agent summarises what matters. `"ask"`: pi asks you first |
| `ask_timeout_seconds` | `60` | In `ask` mode, no answer means rewind but keep your messages. `0` waits forever |
| `large_output_tokens` | `4000` | Size of output that gets a hint. `0` turns it off |
| `success_hint_tokens` | `3000` | Tool work that triggers the hint after a successful call. `0` turns it off |
| `aggressive` | `false` | A short nudge after every tool step. `success_hint_tokens` is then ignored |
| `error_hint` | `true` | Hint after a failed tool call, once per message from you |
| `menu_limit` | `60` | Newest points listed. `0` lists all |
| `branch` | `"off"` | `"bookmark"` or `"fork"`, see below |
| `debug` | `false` | Write a file for each rewind, see below |

In `ask` mode, saying no (or pressing Escape) cancels the whole rewind. Scripted runs
(`pi -p`) do not wait; they keep your messages.

## Keeping the detour as a branch

- `"off"`: entries are hidden from the model in place.
- `"bookmark"`: the same, plus a label in `/tree` (`rewind 14:05: ...`) on the last step of
  the detour. Select it to go back to the full, unhidden history. Uses pi's public API.
- `"fork"`: the same label, and the agent continues on a **new branch** that starts just
  after the rewind point, with the note on it. The detour stays on the old branch.

`"fork"` calls `sessionManager.branch()`, which pi does not offer to extensions as part of its
API, so a pi update could break it. It rewinds in place instead, with a warning, if pi no
longer has that function, or if a fork would not match an in-place rewind: after the rewind
point there is a compaction, model or thinking-level change, branch summary or `!` command,
or an earlier edit to older history. It does the same if another extension is changing the
session in that turn.

## Debug files

With `"debug": true`, each completed rewind writes a Markdown file to `.pi/rewind-debug/` in
the project: the message before the rewind point, the point itself, everything removed, and
the note that replaced it. Nothing is trimmed; images show as `[image]`. Each file ends with the context
length before and after, in tokens and as a share of the model's window, plus the saving.
"Before" is pi's count; "after" is an estimate. The folder gets its own
`.gitignore`, because the files can contain anything the agent saw, secrets included.
Listing, cancelled and refused calls write nothing.

## Things to know

- **Only context is rewound.** Files, installed packages, processes and git are untouched.
- **Nothing is deleted.** The session file keeps everything. To undo a rewind, use `/tree`
  and continue from an entry before it (`"bookmark"` labels one for you).
- **The list is estimated** at four characters per token.
- **File list:** edits made with `edit` and `write` are added to the note automatically.
  Changes made through `bash` are only there if the agent mentions them.
- **Cost:** each `rewind` call is a model request. `drop_work` and `drop_last` take one;
  any other point takes at least two (list, then go back). History up to the rewind point is
  unchanged, so it can stay in the provider's prompt cache. Small rewinds may not pay off.
- **Always kept:** your first message (there is nothing before it to go back to), compaction
  summaries, `!` shell commands and other extensions' messages.
- The name differs from the existing `pi-rewind` package, which restores files. This one
  does not register a `/rewind` command, so they should not clash.

## Editing it

`extensions/rewind.py` holds all behaviour, settings defaults and every word the model sees.
`extensions/rewind.ts` is only the bridge pi requires. After a change, run
`python3 -m unittest discover tests`, then `/reload` in pi.

Type check the Python with `mypy` from this folder (`pip install mypy`; settings in `mypy.ini`,
strict, no explicit `Any`).
