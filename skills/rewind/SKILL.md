---
name: rewind
description: How to use the rewind tool to cut finished work, detours, dead ends and bulky output out of your context. Use when a sub-task has finished (even one that went well) and its result fits in a sentence or two, when a task has hit a side quest (environment setup, unrelated bug, long search), after reading something large or useless, or when context is filling up.
---

# Rewind

`rewind` removes part of your own context and leaves a short summary in its place. It does not
undo anything in the world: files, installs, processes and git state stay as they are.

## When

Ask this before you reply: **can I state what this tool work produced in a sentence or two?**
If so, rewind past it, unless you can name the exact text you still need (a line number, an id,
an error message, a file you are about to edit).

This is not only for things that went wrong:

- A sub-task finished, even first time. Keep the result, drop the steps that produced it.
- A detour is finished. You tried to do X, something was broken, you fixed it. Go back to the
  last point before the first attempt at X, then do X.
- A result was a dead end. A big file, a search or a log did not contain what you wanted.
- Debugging converged. Ten attempts failed and one worked: keep the answer, drop the attempts.

Leave it alone when what you would remove is just a few lines: the note that replaces it would
be bigger.

Rewind **before** you reply, and put every fact you are going to report into the summary. After
the rewind the summary is all you have to answer from.

## How

- All your work since the user's latest message: `rewind(to="drop_work", summary="...")`. No
  listing needed. The message stays. Earlier rewind notes after it go too, so carry over what
  still matters.
- Only your latest tool step: `rewind(to="drop_last", summary="...")`. No listing needed. It is
  refused if a reply, a message or a rewind note came after that step.
- Anything else: `rewind()` lists points with ids and sizes (`to="list_all"` shows older
  ones). Take as many turns as you need; they are removed by the rewind too. Then
  `rewind(to="<id>", summary="...")`.
- Changed your mind after listing: `rewind(to="cancel")`.

**The point you pick stays**, and so do its results if it is a tool step. Everything after it
goes. To remove a step or a message as well, pick the point above it. Call `rewind` on its own.

After a rewind you will see a note but not your `rewind` call. That is expected: the call was
removed with the rest, and the summary in the note is yours.

## Writing the summary

It is all you will know about what was removed. Include:

- what happened and what you learned, including what did NOT work
- what changed: files, packages, environment, running processes, ports
- every fact you are about to report to the user
- exact values you will need: paths, commands, versions, error text
- anything the user said in that stretch that still applies, in their words if precise
- what still matters from any earlier rewind note you are removing
- what to do next

Edits made with `edit` and `write` are listed for you. Changes made through `bash` are not, so
name them yourself.

## Examples

Venv detour:

> `.venv` was missing. Created it with `python3 -m venv .venv` and installed
> `requirements.txt`. Fixed a wrong import in `gen/utils.py`. Next: run
> `.venv/bin/python generate.py --prompt "a cat"`.

Useless file:

> `logs/server.log` has only startup messages, nothing about the 500 error. Next: look at the
> proxy logs.
