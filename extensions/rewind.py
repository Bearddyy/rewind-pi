#!/usr/bin/env python3
"""rewind: lets a pi agent cut detours and dead ends out of its own context.

All behaviour, and every word the model sees, is in this file. rewind.ts only
forwards pi events here, because pi extensions have to be TypeScript.

Protocol: `rewind.py <command>`, one JSON object on stdin, one on stdout.
  spec         the tool definition
  check        problems in rewind.json, shown when a session starts
  call         the model called rewind: list points, ask the user, or accept
  turn_end     which context entries to hide, and the note that replaces them
  tool_result  a short hint to append to another tool's output

An "entry" is one item of the model's current context:
  {"id", "type", "customType", "details", "messages": [pi message, ...]}

Invariant: a rewind only ever cuts the END of the context. No assistant message
that is kept comes after a removed one, so providers that check reasoning blocks
against earlier history have nothing to object to.

By default a rewind hides entries with pi's context edits. With "branch": "fork"
it instead starts a new session branch at the rewind point.

Needs Python 3.11+ and only the standard library. Type check with `mypy` from the
package folder (settings in mypy.ini). The TypedDicts describe the JSON shapes; they
are not checked at run time.
"""
import sys

if sys.version_info < (3, 11):
    sys.exit("rewind needs Python 3.11 or newer. Set PI_REWIND_PYTHON to one.")

import json
import os
import re
import time
from collections.abc import Set
from typing import Literal, NotRequired, TypedDict, cast

TOOL = "rewind"
NOTE_TYPE = "rewind-note"
KEPT_TYPE = "rewind-kept-user"  # your message, copied onto a forked branch

# --------------------------------------------------------------------------
# Shapes of the JSON exchanged with rewind.ts
# --------------------------------------------------------------------------
UserMessages = Literal["remove", "ask"]
BranchMode = Literal["off", "bookmark", "fork"]
CallKey = tuple[str | None, str | None]  # (assistant entry id, tool call id)


class Config(TypedDict):
    """The settings, after rewind.json files are applied over the defaults."""

    user_messages: UserMessages
    ask_timeout_seconds: int
    large_output_tokens: int
    success_hint_tokens: int
    aggressive: bool
    error_hint: bool
    menu_limit: int
    branch: BranchMode
    debug: bool


class Block(TypedDict, total=False):
    """One content block of a pi message."""

    type: str
    text: str
    thinking: str
    id: str
    name: str
    arguments: dict[str, object]


class NestedCall(TypedDict, total=False):
    """A tool call made from inside another tool, such as a codemode script."""

    name: str
    arguments: dict[str, object]
    status: str


class NestedCalls(TypedDict, total=False):
    """The nested calls recorded on a tool result."""

    calls: list[NestedCall]


class Request(TypedDict):
    """An accepted rewind, carried from the tool call to the end of the turn."""

    to: str
    summary: str
    keepUserMessages: NotRequired[bool]


class ToolDetails(TypedDict, total=False):
    """The details of a rewind tool result. Only read when the tool is rewind."""

    cancel: bool
    rewind: Request


class Message(TypedDict, total=False):
    """A pi message. Which keys are present depends on the role."""

    role: str
    content: str | list[Block] | None
    toolName: str
    toolCallId: str
    isError: bool
    details: ToolDetails | None
    nestedCalls: NestedCalls
    command: str
    output: str
    summary: str


class NoteDetails(TypedDict, total=False):
    """What a rewind note records about its rewind."""

    key: str
    files: list[str]
    freedTokens: int
    repeats: int  # rewinds so far that removed the same step
    cancelled: bool


class Entry(TypedDict):
    """One item of the model's current context."""

    id: str
    type: str
    customType: NotRequired[str]
    details: NotRequired[NoteDetails | None]
    messages: NotRequired[list[Message]]


class PathItem(TypedDict):
    """One entry of the raw session branch, without its content."""

    id: str
    type: str
    customType: NotRequired[str]
    parentId: NotRequired[str | None]
    targetId: NotRequired[str]
    role: NotRequired[str | None]


class Usage(TypedDict, total=False):
    """pi's measure of how full the context is."""

    tokens: int | None
    contextWindow: int | None
    percent: float | None


class Folders(TypedDict, total=False):
    """Where to look for rewind.json. Every command that reads settings gets these."""

    agentDir: str | None
    projectConfigDir: str | None


class CallPayload(Folders, total=False):
    """Input of `call`."""

    toolCallId: str
    params: dict[str, object] | None
    entries: list[Entry]
    answer: str | None  # to an earlier "ask": "remove", "decline" or "none"


class TurnEndPayload(Folders, total=False):
    """Input of `turn_end`."""

    outcome: str
    toolResultEntryIds: list[str]
    entries: list[Entry]
    path: list[PathItem]
    canFork: bool
    otherDrafts: int
    debugDir: str
    sessionFile: str | None
    usage: Usage | None


class ToolResultPayload(Folders, total=False):
    """Input of `tool_result`."""

    toolCallId: str
    toolName: str
    isError: bool
    chars: int
    entries: list[Entry]
    usage: Usage | None


class Spec(TypedDict):
    """The tool definition that pi registers."""

    name: str
    label: str
    description: str
    promptSnippet: str
    promptGuidelines: list[str]
    parameters: dict[str, object]  # JSON Schema


class CheckResult(TypedDict):
    """Output of `check`."""

    warnings: list[str]


class Ask(TypedDict):
    """A question for rewind.ts to put to the user."""

    title: str
    options: list[str]
    timeoutSeconds: int


class CallResult(TypedDict, total=False):
    """Output of `call`: either a tool result (text, details, isError) or a question."""

    text: str
    details: ToolDetails
    isError: bool
    ask: Ask


# An entry to copy onto a forked branch. Written this way because "as" is a keyword.
Carry = TypedDict("Carry", {"id": str, "as": Literal["user", "message", "state"]})


class Fork(TypedDict):
    """How to continue on a new branch."""

    parentId: str
    carry: list[Carry]


class Label(TypedDict):
    """A /tree label to set."""

    id: str
    text: str


class Plan(TypedDict, total=False):
    """Output of `turn_end`. Empty when there is nothing to do."""

    drop: list[str]
    note: str
    details: NoteDetails
    fork: Fork
    label: Label
    debugFile: str
    warnings: list[str]


class Hint(TypedDict, total=False):
    """Output of `tool_result`. Empty when there is no hint."""

    append: str


# --------------------------------------------------------------------------
# Settings. Override in ~/.pi/agent/rewind.json, or per project in
# .pi/rewind.json (read only when pi trusts the project).
# --------------------------------------------------------------------------
DEFAULTS: Config = {
    "user_messages": "remove",    # "remove": no safeguard. "ask": ask you first.
    "ask_timeout_seconds": 60,    # "ask": no answer keeps your messages. 0 waits.
    "large_output_tokens": 4000,  # hint after tool output this big. 0 turns it off.
    "success_hint_tokens": 3000,  # hint each time this much work piles up. 0 turns it off.
    "aggressive": False,          # nudge after every tool step, not every so many tokens.
    "error_hint": True,           # hint after a failed tool call
    "menu_limit": 60,             # newest points listed by rewind(). 0 lists all.
    "branch": "off",              # "bookmark": label the detour in /tree.
                                  # "fork": also continue on a new branch.
    "debug": False,               # write each rewind to .pi/rewind-debug/
}
CHOICES: dict[str, tuple[str, ...]] = {"user_messages": ("remove", "ask"), "branch": ("off", "bookmark", "fork")}

# --------------------------------------------------------------------------
# Text the model sees
# --------------------------------------------------------------------------
DESCRIPTION = (
    "Remove finished work, detours and unneeded output from your own context, leaving a short "
    "summary in their place. Two forms need one call only: rewind(to=\"drop_work\", "
    "summary=...) keeps the user's latest message and removes everything after it, and "
    "rewind(to=\"drop_last\", summary=...) removes just your latest tool step. For anything "
    "else, rewind() lists the points you can go back to, and "
    "rewind(to=ID, summary=...) goes back to that point: the point itself stays (a tool step "
    "keeps its results) and everything after it is removed: your steps, tool results and "
    "messages from the user. To remove a step or message as well, pick the point above it. "
    "rewind(to=\"cancel\") closes the list. Only your memory changes: files, installed "
    "packages and running processes stay as they are. Call rewind alone, with no other tool "
    "call in the same response."
)

GUIDELINES: list[str] = [
    "Rewind without being asked. When tool work has produced a result you can state in a "
    "sentence or two, rewind past it before replying, unless you can name the exact text you "
    "still need. rewind(to=\"drop_work\", summary=...) removes all your work since the user's "
    "latest message in one call. This applies to work that went well, not only to detours and "
    "dead ends.",
    "Call rewind after any finished detour (setting up an environment, installing packages, "
    "fixing an unrelated bug, hunting for something): go back to the last point before the "
    "detour and carry on with the original task.",
    "Call rewind(to=\"drop_last\", summary=...) when only your latest tool step needs to go, "
    "such as a large file that turned out to be irrelevant or noisy command output. Call "
    "rewind() to list points when you need to keep part of your work.",
    "Before starting the next sub-task, use rewind to remove dead ends left by the last one.",
    "A rewind summary is your only memory of what rewind removes: state what you did and "
    "learned, every fact you are going to report, what changed on disk or in the environment, "
    "anything the user said that still matters, and what to do next.",
    "Skip rewind only when you can name the exact text you will need again, or when what it "
    "would remove is just a few lines, because the note that replaces it would be bigger.",
]

PARAMETERS: dict[str, object] = {
    "type": "object",
    "properties": {
        "to": {
            "type": "string",
            "description": "The id of the point to go back to (it stays), "
                           "\"drop_work\" (remove everything after the user's latest message), "
                           "\"drop_last\" (remove just your latest tool step), \"list_all\" "
                           "(list every point) or \"cancel\". Omit to list the points.",
        },
        "summary": {
            "type": "string",
            "description": "Required with an id, drop_work or drop_last. Short. What you did "
                           "and learned, what changed on disk or in the environment, anything "
                           "the user said that still matters, and what to do next.",
        },
    },
}

MENU_FOOTER = (
    "Next: rewind(to=\"<id>\", summary=\"...\"). The point you pick stays (a tool step keeps "
    "its results). To remove a step or message as well, pick the point above it. You may think "
    "or check things first; those turns are removed by the rewind too. User messages and "
    "earlier rewind notes below your point are removed, so copy what still matters into the "
    "summary. rewind(to=\"cancel\") closes this list without rewinding."
)

ERROR_HINT = (
    "[rewind hint] If fixing this becomes a detour, call rewind() once it is fixed and go "
    "back to the last point before the detour."
)
LARGE_HINT = (
    "[rewind hint] About {size} tokens of output. If you do not need most of it, make your "
    "next call rewind(to=\"drop_last\", summary=\"what mattered\")."
)
SUCCESS_HINT = (
    "[rewind hint] Tool work since your last rewind or the user's last message: about {size} "
    "tokens. If part of it is finished and you can sum it up, rewind past it before replying."
)
# Added after every tool step when "aggressive" is on. Kept short: it is repeated often.
# The first number is how full the context is, the bracket how much of it is this turn.
# Not "clearable": a rewind is not capped at that much, it can go back further.
NUDGE = "[rewind] {context} context ({size} this turn). Consider rewinding."
# How hints that report a size begin, so that earlier ones can be found in the context.
SIZE_HINT_STARTS = (LARGE_HINT.split("{size}")[0], SUCCESS_HINT.split("{size}")[0])


# --------------------------------------------------------------------------
# Reading entries
# --------------------------------------------------------------------------
def message(entry: Entry) -> Message:
    """The entry's first message, or an empty one."""
    messages = entry.get("messages") or []
    return messages[0] if messages else {}


def role(entry: Entry) -> str | None:
    """user, assistant or toolResult for conversation messages, otherwise None."""
    if entry.get("type") == "custom_message" and entry.get("customType") == KEPT_TYPE \
            and entry.get("messages"):
        return "user"
    return message(entry).get("role") if entry.get("type") == "message" else None


def blocks(msg: Message) -> list[Block]:
    """A message's content as a list of blocks."""
    content = msg.get("content")
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return content or []


def text_of(msg: Message) -> str:
    """The visible text of a message, on one line."""
    return " ".join(b.get("text", "") for b in blocks(msg) if b.get("type") == "text")


def tool_calls(entry: Entry) -> list[Block]:
    """The tool calls in an assistant entry."""
    if role(entry) != "assistant":
        return []
    return [b for b in blocks(message(entry)) if b.get("type") == "toolCall"]


def is_rewind_step(entry: Entry) -> bool:
    """An assistant message that did nothing but call rewind."""
    calls = tool_calls(entry)
    return bool(calls) and all(c.get("name") == TOOL for c in calls)


def is_note(entry: Entry) -> bool:
    """Whether the entry is a note left by an earlier rewind."""
    return (entry.get("type") == "custom_message" and entry.get("customType") == NOTE_TYPE
            and bool(entry.get("messages")))


def is_rewind_note(entry: Entry) -> bool:
    """A note from a rewind that removed something, not from closing the list."""
    return is_note(entry) and not (entry.get("details") or {}).get("cancelled")


def is_summary(entry: Entry) -> bool:
    """Whether the entry is pi's summary of compacted history."""
    return entry.get("type") == "compaction" and bool(entry.get("messages"))


def removable(entry: Entry) -> bool:
    """Whether a rewind may remove the entry.

    System messages, summaries and other extensions' messages are never touched.
    """
    return role(entry) in ("user", "assistant", "toolResult") or is_note(entry)


def is_rewind_traffic(entry: Entry) -> bool:
    """rewind calls and their results, as opposed to the agent's actual work."""
    return is_rewind_step(entry) or (
        role(entry) == "toolResult" and message(entry).get("toolName") == TOOL)


def last_user_index(entries: list[Entry]) -> int:
    """Index of the latest user message, or 0 if there is none."""
    return max((i for i, e in enumerate(entries) if role(e) == "user"), default=0)


def failed_calls(entries: list[Entry]) -> set[CallKey]:
    """(assistant entry id, call id) of failed calls. Some servers reuse call ids."""
    failed: set[CallKey] = set()
    owner: dict[str | None, str] = {}
    for entry in entries:
        for c in tool_calls(entry):
            owner[c.get("id")] = entry["id"]
        if role(entry) == "toolResult" and message(entry).get("isError"):
            call_id = message(entry).get("toolCallId")
            failed.add((owner.get(call_id), call_id))
    return failed


def tokens(entry: Entry) -> int:
    """Rough size: four characters per token."""
    total = 0
    for msg in entry.get("messages") or []:
        for block in blocks(msg):
            if block.get("type") == "image":
                total += 1200
            elif block.get("type") == "toolCall":
                total += len(json.dumps(block.get("arguments"))) // 4
            else:
                total += len(block.get("text") or block.get("thinking") or "") // 4
    return total


def human(count: int) -> str:
    """A token count for people, such as 950 or 4.2k."""
    return str(count) if count < 1000 else f"{count / 1000:.1f}k"


def short(text: str, limit: int = 70) -> str:
    """The text on one line, cut to at most `limit` characters."""
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def describe_call(call: Block) -> str:
    """A tool call in a few words, such as "bash: ls"."""
    args = call.get("arguments") or {}
    preferred = [args.get(k) for k in ("command", "path", "file_path", "pattern", "query")]
    value = next((v for v in preferred + list(args.values()) if isinstance(v, str) and v), "")
    return f"{call.get('name')}: {short(value)}" if value else str(call.get("name"))


def describe(entry: Entry, failed: Set[CallKey] = frozenset()) -> str:
    """An entry in one line, for the list of points and for notes."""
    said = text_of(message(entry))
    if is_note(entry):
        return f'earlier rewind note: "{short(said.partition("Summary:")[2].strip() or said)}"'
    if is_summary(entry):
        return "compaction summary"
    if role(entry) == "user":
        return f'user message: "{short(said)}"'
    calls = tool_calls(entry)
    if not calls:
        return f'your reply: "{short(said)}"'
    done = "; ".join(
        describe_call(c) + (" [failed]" if (entry["id"], c.get("id")) in failed else "")
        for c in calls)
    return f'"{short(said, 40)}" -> {done}' if said.strip() else done


# --------------------------------------------------------------------------
# Choosing a point
# --------------------------------------------------------------------------
def end_of(entries: list[Entry], index: int) -> int:
    """The index just after the point at `index`. A tool step includes its results."""
    end = index + 1
    if tool_calls(entries[index]):
        for later in range(index + 1, len(entries)):
            if role(entries[later]) in ("user", "assistant"):
                break
            if role(entries[later]) == "toolResult":
                end = later + 1
    return end


def rewind_points(entries: list[Entry]) -> list[int]:
    """Indexes of entries that can be gone back to: each stays and what follows is removed.

    Points are user messages, replies, tool steps, earlier rewind notes and compaction
    summaries. A point is only offered if a message or some real work follows it.
    """
    newest = max((i for i, e in enumerate(entries)
                  if removable(e) and not is_rewind_traffic(e) and not is_note(e)), default=-1)
    return [i for i, e in enumerate(entries)
            if (is_note(e) or is_summary(e) or role(e) == "user"
                or (role(e) == "assistant" and not is_rewind_step(e)))
            and end_of(entries, i) <= newest]


def removed_from(entries: list[Entry], index: int,
                 keep_user_messages: bool = False) -> list[Entry]:
    """The entries a rewind to the point at `index` would remove: what follows the point."""
    return [e for e in entries[end_of(entries, index):]
            if removable(e) and not (keep_user_messages and role(e) == "user")]


def menu(entries: list[Entry], limit: int) -> str:
    """The list of rewind points. A `limit` of 0 shows them all."""
    points = rewind_points(entries)
    if not points:
        return "Nothing to rewind yet."
    shown = points[-limit:] if limit else points
    failed = failed_calls(entries)
    lines = ["Rewind points, oldest first. Going back to one keeps it and removes everything "
             "below it.",
             "id | frees about | the point (it stays)"]
    if len(shown) < len(points):
        lines.append(f'({len(points) - len(shown)} older points hidden; rewind(to="list_all") '
                     "lists them)")
    for i in shown:
        size = sum(tokens(e) for e in removed_from(entries, i))
        lines.append(f"{entries[i]['id']} | {human(size)} | {describe(entries[i], failed)}")
    lines.append(MENU_FOOTER)
    return "\n".join(lines)


def point_above_last_step(
        entries: list[Entry], points: list[int]) -> tuple[int, None] | tuple[None, str]:
    """For drop_last: the point to go back to so that only the latest tool step is removed."""
    steps = [i for i, e in enumerate(entries) if tool_calls(e) and not is_rewind_step(e)]
    if not steps:
        return None, "There is no tool step to drop."
    later = entries[steps[-1] + 1:]
    if any(role(e) == "user" or is_rewind_note(e)
           or (role(e) == "assistant" and not is_rewind_step(e)) for e in later):
        return None, ("A reply, a user message or a rewind note came after your latest tool "
                      "step, so drop_last is not safe here. Call rewind() and pick an id.")
    above = [i for i in points if i < steps[-1]]
    if not above:
        return None, "There is nothing before your latest tool step to go back to."
    return above[-1], None


def latest_request(
        entries: list[Entry], points: list[int]) -> tuple[int, None] | tuple[None, str]:
    """For drop_work: the user's latest message, if there is work after it."""
    index = last_user_index(entries)
    if index not in points or role(entries[index]) != "user":
        return None, ("There is no work since the user's latest message to remove. Call "
                      "rewind() to go further back.")
    return index, None


def resolve(entries: list[Entry], to: str) -> tuple[int, None] | tuple[None, str]:
    """Return (index, None) or (None, problem)."""
    points = rewind_points(entries)
    if to == "drop_work":
        return latest_request(entries, points)
    if to == "all":  # models read this as "remove everything"
        return None, ('"all" is not an option, and nothing was removed. rewind(to="drop_work", '
                      "summary=...) removes all your work since the user's latest message. "
                      'rewind(to="list_all") lists every point.')
    if to == "drop_last":
        return point_above_last_step(entries, points)
    matches = [i for i in points if entries[i]["id"] == to]
    if not matches and len(to) >= 4:
        matches = [i for i in points if entries[i]["id"].startswith(to)]
    if len(matches) != 1:
        return None, f'"{to}" is not a rewind point. Call rewind() to list them.'
    return matches[0], None


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------
def load_config(payload: Folders) -> tuple[Config, list[str]]:
    """The settings and any problems found in them. Project settings win."""
    defaults: dict[str, object] = dict(DEFAULTS)
    config: dict[str, object] = dict(DEFAULTS)
    warnings: list[str] = []
    for folder in (payload.get("agentDir"), payload.get("projectConfigDir")):
        if not folder:
            continue
        path = os.path.join(folder, "rewind.json")
        try:
            with open(path, encoding="utf-8-sig") as handle:
                data: object = json.load(handle)
            if not isinstance(data, dict):
                raise ValueError("expected a JSON object")
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as error:
            warnings.append(f"rewind: ignoring {path}: {error}")
            continue
        for key, value in cast("dict[str, object]", data).items():
            if key not in defaults:
                valid = False
            elif key in CHOICES:
                valid = value in CHOICES[key]
            elif isinstance(defaults[key], bool):
                valid = isinstance(value, bool)
            else:
                valid = type(value) is int and value >= 0
            if valid:
                config[key] = value
            else:
                warnings.append(f"rewind: ignoring {key!r}: {value!r} in {path}")
    return cast(Config, config), warnings  # every value was validated above


def spec() -> Spec:
    """The tool definition."""
    return {
        "name": TOOL,
        "label": "Rewind",
        "description": DESCRIPTION,
        "promptSnippet": "Cut detours and unneeded output out of your own context",
        "promptGuidelines": GUIDELINES,
        "parameters": PARAMETERS,
    }


def check(payload: Folders) -> CheckResult:
    """Problems in rewind.json."""
    return {"warnings": load_config(payload)[1]}


def reply(text: str, details: ToolDetails | None = None,
          is_error: bool = False) -> CallResult:
    """A rewind tool result."""
    return {"text": text, "details": details or {}, "isError": is_error}


def call(payload: CallPayload) -> CallResult:
    """Handle the model calling rewind: list points, ask the user, or accept."""
    entries = payload.get("entries") or []
    config, _ = load_config(payload)
    params = payload.get("params") or {}
    to = str(params.get("to") or "").strip()
    summary = str(params.get("summary") or "").strip()

    for entry in reversed(entries):  # the newest message holding this call id
        calls = tool_calls(entry)
        if not any(c.get("id") == payload.get("toolCallId") for c in calls):
            continue
        if len(calls) > 1:
            return reply("rewind must be the only tool call in your response. Nothing was "
                         "removed.", is_error=True)
        break

    if to in ("", "list_all"):
        return reply(menu(entries, 0 if to == "list_all" else config["menu_limit"]))
    if to == "cancel":
        return reply("Closing the rewind list.", {"cancel": True})

    index, problem = resolve(entries, to)
    if index is None:
        return reply(str(problem), is_error=True)
    if not summary:
        return reply("Give a summary: it is all you will remember of what is removed.",
                     is_error=True)

    keep = False
    said = [e for e in removed_from(entries, index) if role(e) == "user"]
    if said and config["user_messages"] == "ask":
        answer = payload.get("answer")  # None, then "remove", "decline" or "none"
        if answer is None:
            quoted = "\n".join(f'  - "{short(text_of(message(e)), 100)}"' for e in said)
            wait = config["ask_timeout_seconds"]
            footer = f"\n(No answer in {wait}s rewinds but keeps them.)" if wait else ""
            return {"ask": {
                "title": f"Rewind wants to remove your message(s) from context:\n{quoted}{footer}",
                "options": ["Remove them", "No, cancel the rewind"],
                "timeoutSeconds": wait,
            }}
        if answer == "decline":
            return reply("The user declined, so nothing was removed. They want those messages "
                         "kept: from now on, only rewind to the latest of them or to a point "
                         "below it.")
        keep = answer != "remove"

    return reply("Rewind accepted.", {"rewind": {
        "to": entries[index]["id"], "summary": summary, "keepUserMessages": keep}})


def edited_files(removed: list[Entry], failed: set[CallKey]) -> list[str]:
    """Files successfully changed with edit or write in the removed entries."""
    files: list[str] = []

    def add(name: str | None, args: dict[str, object] | None) -> None:
        """Record the file, if this call changed one."""
        path = (args or {}).get("path")
        if name in ("edit", "write") and isinstance(path, str):
            files.append(path)

    for entry in removed:
        if is_note(entry):  # carry forward what an earlier rewind recorded
            files += (entry.get("details") or {}).get("files", [])
        for c in tool_calls(entry):
            if (entry["id"], c.get("id")) not in failed:
                add(c.get("name"), c.get("arguments"))
        # Calls made from inside another tool, such as a codemode script.
        for nested in (message(entry).get("nestedCalls") or {}).get("calls", []):
            if nested.get("status") == "ok":
                add(nested.get("name"), nested.get("arguments"))
    return list(dict.fromkeys(files))


def wrap(body: str) -> str:
    """Mark text as a rewind note."""
    return f"<{NOTE_TYPE}>\n{body}\n</{NOTE_TYPE}>"


def apply_rewind(entries: list[Entry], request: Request) -> Plan:
    """What to hide and what to say instead. Empty if the point is gone."""
    index = next((i for i, e in enumerate(entries) if e["id"] == request["to"]), None)
    if index is None:
        return {}
    keep = request.get("keepUserMessages", False)
    removed = removed_from(entries, index, keep)
    anchor = entries[index]
    work = [e for e in removed if role(e) == "assistant" and not is_rewind_step(e)]
    # Identifies "the same step again", ignoring whatever the model said around it.
    step = "; ".join(describe_call(c) for c in tool_calls(work[0])) if work else ""
    key = step or describe(anchor)
    # An earlier note may be removed by this rewind, so each one carries the count forward.
    notes = [e.get("details") or {} for e in entries if is_note(e)]
    repeats = 1 + max((d.get("repeats", 1) for d in notes if d.get("key") == key), default=0)
    files = edited_files(removed, failed_calls(entries))
    steps = len(work)
    users = sum(1 for e in removed if role(e) == "user")
    freed = sum(tokens(e) for e in removed)
    counted = f"{steps} step{'s' * (steps != 1)}"
    if users:
        counted += f", {users} user message{'s' * (users != 1)}"

    lines = [
        "You called rewind, and this is the result. Your rewind call was removed along with the "
        "rest, so it is expected that you cannot see it above. This is not a message from the "
        "user: the summary below is what you wrote.",
        f"You went back to: {describe(anchor)}\nRemoved about {human(freed)} tokens ({counted}) "
        "that came after it.",
        f"Summary:\n{request['summary']}",
    ]
    if files:
        more = f" (+{len(files) - 30} more)" if len(files) > 30 else ""
        lines.append("Files changed there with edit/write (read one only if you need its text): "
                     + ", ".join(files[:30]) + more)
    if keep and any(role(e) == "user" for e in entries[end_of(entries, index):]):
        lines.append("The user's messages from that part are kept above.")
    if repeats >= 3 and step:
        lines.append(f"Warning: you have now removed this same step {repeats} times ({step}). "
                     "Do not repeat it unless something has changed.")
    lines.append("Only your context was rewound; files, installs and processes are unchanged. "
                 "Trust this summary fully; do not check or redo it unless something new "
                 "contradicts it. Carry on from here.")
    return {
        "drop": [e["id"] for e in removed],
        "note": wrap("\n".join(lines)),
        "details": {"key": key, "files": files, "freedTokens": freed, "repeats": repeats},
    }


def close_list(entries: list[Entry]) -> Plan:
    """Remove the trailing run of rewind-only steps and their results."""
    drop: list[str] = []
    for entry in reversed(entries):
        if is_rewind_traffic(entry):
            drop.append(entry["id"])
        elif removable(entry):
            break
    return {"drop": drop[::-1],
            "note": wrap("You opened the rewind list, then closed it without rewinding. Those "
                         "calls were removed, so it is expected that you cannot see them. This is "
                         "not a message from the user. Carry on."),
            "details": {"cancelled": True}}


# --------------------------------------------------------------------------
# Optional: keeping the detour as its own branch
# --------------------------------------------------------------------------
def detour_tail(entries: list[Entry]) -> str | None:
    """The last entry of real work, which is where the /tree label goes."""
    return next((e["id"] for e in reversed(entries)
                 if removable(e) and not is_rewind_traffic(e)), None)


def plan_fork(payload: TurnEndPayload, entries: list[Entry],
              request: Request) -> tuple[Fork, None] | tuple[None, str]:
    """Return (fork, None), or (None, why a fork would not match an in-place rewind).

    "path" is the raw session branch, oldest first. Everything after the rewind point is
    left behind, so whatever an in-place rewind would keep has to be copied across.
    """
    path = payload.get("path") or []
    point = next((i for i, e in enumerate(entries) if e["id"] == request["to"]), None)
    gone = [] if point is None else removed_from(entries, point)
    start = gone[0]["id"] if gone else None  # the first entry to leave behind
    index = next((i for i, p in enumerate(path) if p["id"] == start), None)
    if not payload.get("canFork"):
        return None, "this pi version does not allow it"
    if payload.get("otherDrafts"):
        return None, "another extension is changing the session this turn"
    parent = None if index is None else path[index].get("parentId")
    if index is None or not parent:
        return None, "the start of the removed part is not on this branch"
    earlier = {p["id"] for p in path[:index]}
    shown = {e["id"]: e for e in entries}
    carry: list[Carry] = []
    for item in path[index:]:
        kind = item.get("type")
        if kind in ("compaction", "branch_summary", "model_change", "thinking_level_change"):
            return None, f"there is a {kind} entry after the rewind point"
        if kind == "context_edit" and item.get("targetId") in earlier:
            return None, "an earlier edit to older history would be lost"
        if kind == "message" and item.get("role") not in (
                "user", "assistant", "toolResult", "system"):
            return None, "a ! command was run after the rewind point"
        entry = shown.get(item["id"])
        from_user = entry is not None and role(entry) == "user"
        if from_user:
            if request.get("keepUserMessages"):
                carry.append({"id": item["id"], "as": "user"})
        elif kind == "custom":  # other extensions' saved state
            carry.append({"id": item["id"], "as": "state"})
        elif kind == "custom_message" and item.get("customType") != NOTE_TYPE \
                and entry and entry.get("messages"):
            carry.append({"id": item["id"], "as": "message"})
    fork: Fork = {"parentId": parent, "carry": carry}
    return fork, None


# --------------------------------------------------------------------------
# Optional: debug files
# --------------------------------------------------------------------------
def fence(text: str, language: str = "") -> str:
    """The text as a Markdown code block that its own backticks cannot close."""
    longest = max((len(run) for run in re.findall("`+", text)), default=0)
    ticks = "`" * max(3, longest + 1)
    return f"{ticks}{language}\n{text}\n{ticks}"


def render(entry: Entry, tag: str = "") -> str:
    """An entry's messages as Markdown, in full."""
    parts: list[str] = []
    for msg in entry.get("messages") or []:
        who = msg.get("role")
        if who == "system":
            continue
        if who == "toolResult":
            who = f"tool result: {msg.get('toolName')}" + (
                " (error)" if msg.get("isError") else "")
        elif who == "custom":
            who = f"extension message: {entry.get('customType')}"
        parts.append(f"### {who}{tag} `{entry['id']}`")
        for block in blocks(msg):
            kind = block.get("type")
            if kind == "text":
                parts.append(fence(block.get("text", "")))
            elif kind == "thinking":
                parts.append("*thinking*\n\n" + fence(block.get("thinking", "")))
            elif kind == "toolCall":
                args = json.dumps(block.get("arguments"), indent=2, ensure_ascii=False)
                parts.append(f"*call: {block.get('name')}*\n\n" + fence(args, "json"))
            elif kind == "image":
                parts.append("*[image]*")
        # ! commands and pi's summaries carry their text outside content blocks.
        extra = (msg.get("command"), msg.get("output"), msg.get("summary"))
        parts += [fence(value) for value in extra if isinstance(value, str)]
    return "\n\n".join(parts)


def previous_step(entries: list[Entry], index: int) -> list[Entry]:
    """What sits just before the rewind point: one message, or a call with its results."""
    def visible(entry: Entry) -> bool:
        """Whether the entry shows the model a non-system message."""
        return bool(entry.get("messages")) and message(entry).get("role") != "system"

    end = index
    while end > 0 and not visible(entries[end - 1]):
        end -= 1
    start = end - 1
    while start > 0 and (message(entries[start]).get("role") == "toolResult"
                         or not visible(entries[start])):
        start -= 1
    return [e for e in entries[max(start, 0):end] if visible(e)]


def context_now(usage: Usage | None, entries: list[Entry]) -> int:
    """How full the context is: pi's count when it has one, otherwise our own estimate.

    pi has no count straight after a compaction. Ours covers the conversation only, without
    the system prompt or the tool definitions.
    """
    count = (usage or {}).get("tokens")
    return count if count else sum(tokens(entry) for entry in entries)


def context_size(payload: TurnEndPayload, entries: list[Entry], plan: Plan) -> list[str]:
    """Context length before and after the rewind, as lines for the debug file."""
    usage = payload.get("usage") or {}
    window = usage.get("contextWindow") or 0
    before = usage.get("tokens")
    if before is None:
        before = context_now(usage, entries)
        source = ("pi had no count, so Before is a rough estimate of the conversation only, "
                  "without the system prompt or tool definitions")
    else:
        source = "Before is pi's count at the time of the rewind"
    after = max(before - plan["details"]["freedTokens"], 0) + len(plan["note"]) // 4

    def row(label: str, count: int) -> str:
        """One line of the table."""
        size = ("-" if count < 0 else "") + human(abs(count))
        return f"| {label} | {size} | {f'{count / window:.1%}' if window else 'unknown'} |"

    table = "\n".join([
        "| | Tokens | Of window |",
        "|---|---|---|",
        row("Before", before),
        row("After (estimate)", after),
        row("Saved (estimate)", before - after),
    ])
    return [
        "## Context length",
        table,
        (f"Window: {human(window)} tokens. " if window else "") + source + ". After is Before "
        "minus a rough estimate (4 characters per token) of what was removed, plus the note.",
    ]


def write_debug(payload: TurnEndPayload, entries: list[Entry], index: int, plan: Plan,
                branch: str) -> str:
    """Write the debug file for one rewind and return its path."""
    removed = set(plan["drop"])
    fork = plan.get("fork")
    carried = {c["id"] for c in fork["carry"]} if fork else set()

    def tag(entry: Entry) -> str:
        """What happened to an entry that is not simply removed."""
        if "fork" in plan:
            return " (copied to the new branch)" if entry["id"] in carried else ""
        return "" if entry["id"] in removed else " (kept)"

    stamp = time.localtime()
    header = [
        f"# rewind {time.strftime('%Y-%m-%d %H:%M:%S', stamp)}",
        "\n".join([
            f"- session: {payload.get('sessionFile') or 'not saved'}",
            f"- rewound to: `{entries[index]['id']}` {describe(entries[index])}",
            f"- removed: about {human(plan['details']['freedTokens'])} tokens",
            f"- files edited there: {', '.join(plan['details']['files']) or 'none'}",
            f"- branch: {branch}",
        ]),
    ]
    end = end_of(entries, index)
    before = [render(e) for e in previous_step(entries, index)]
    point = [render(e) for e in entries[index:end]]
    after = [render(e, tag(e)) for e in entries[end:]]
    text = "\n\n".join(
        header
        + ["## Before the rewind point (unchanged)"] + before
        + ["## Rewind point (kept)"] + point
        + ["## Removed"] + [part for part in after if part]
        + ["## Replaced by", fence(plan["note"])]
        + context_size(payload, entries, plan)) + "\n"

    folder = payload["debugDir"]
    os.makedirs(folder, exist_ok=True)
    ignore = os.path.join(folder, ".gitignore")
    if not os.path.exists(ignore):  # these files hold full context: keep them out of git
        with open(ignore, "w", encoding="utf-8") as handle:
            handle.write("*\n")
    name = f"{time.strftime('%Y%m%d-%H%M%S', stamp)}-{entries[index]['id']}"
    for attempt in range(1, 100):
        path = os.path.join(folder, f"{name}{f'-{attempt}' if attempt > 1 else ''}.md")
        try:
            with open(path, "x", encoding="utf-8", errors="replace") as handle:
                handle.write(text)
            return path
        except FileExistsError:
            continue
    raise OSError(f"too many debug files named {name}")


def finish(payload: TurnEndPayload, entries: list[Entry], request: Request) -> Plan:
    """The rewind itself, plus whatever the branch and debug settings add."""
    plan = apply_rewind(entries, request)
    if not plan:
        return {}
    config, _ = load_config(payload)
    index = next(i for i, e in enumerate(entries) if e["id"] == request["to"])
    warnings: list[str] = []
    mode = config["branch"]
    branch: str = mode  # as described in the debug file
    if mode == "fork":
        fork, reason = plan_fork(payload, entries, request)
        if fork:
            plan["fork"] = fork
        else:
            branch = f"fork requested, rewound in place because {reason}"
            warnings.append(f"rewind: rewound in place instead of forking: {reason}.")
    tail = detour_tail(entries)
    gone = removed_from(entries, index)
    if mode != "off" and tail and gone:
        what = short(describe(gone[0]), 40)  # where the detour starts
        plan["label"] = {"id": tail, "text": f"rewind {time.strftime('%H:%M')}: {what}"}
    if config["debug"] and payload.get("debugDir"):
        try:
            plan["debugFile"] = write_debug(payload, entries, index, plan, branch)
        except OSError as error:
            warnings.append(f"rewind: could not write the debug file: {error}")
    plan["warnings"] = warnings
    return plan


def turn_end(payload: TurnEndPayload) -> Plan:
    """Apply the rewind accepted during this turn, if any."""
    if payload.get("outcome") != "completed":
        return {}  # aborted or failed turns leave the context alone
    entries = payload.get("entries") or []
    new = set(payload.get("toolResultEntryIds") or [])
    for entry in entries:
        msg = message(entry)
        if entry["id"] not in new or msg.get("toolName") != TOOL or msg.get("isError"):
            continue
        details = msg.get("details") or {}
        if details.get("cancel"):
            return close_list(entries)
        if details.get("rewind"):
            return finish(payload, entries, details["rewind"])
    return {}


def work_since_checkpoint(entries: list[Entry]) -> tuple[int, int]:
    """Tokens of work since the user last spoke or the last rewind.

    Also returns how many of those there were at the latest hint that reported a size, so
    that the next hint waits for as much again.
    """
    start = max((i + 1 for i, e in enumerate(entries)
                 if role(e) == "user" or is_rewind_note(e)), default=0)
    total = hinted = 0
    for entry in entries[start:]:
        if is_rewind_traffic(entry):
            continue
        total += tokens(entry)
        if role(entry) == "toolResult" and any(
                b.get("text", "").startswith(SIZE_HINT_STARTS) for b in blocks(message(entry))):
            hinted = total
    return total, hinted


def is_last_call(entries: list[Entry], call_id: str | None) -> bool:
    """Whether this is the final call of its step, so a step gets one size hint at most.

    Results of parallel calls cannot see each other, so each would otherwise get its own.
    """
    for entry in reversed(entries):
        ids = [c.get("id") for c in tool_calls(entry)]
        if call_id in ids:
            return ids[-1] == call_id
    return True


def error_hinted(entries: list[Entry]) -> bool:
    """Whether the error hint is already in the context since the user's latest message."""
    return any(b.get("text") == ERROR_HINT
               for e in entries[last_user_index(entries):] if role(e) == "toolResult"
               for b in blocks(message(e)))


def tool_result(payload: ToolResultPayload) -> Hint:
    """A hint to append to another tool's output, if one is due."""
    if payload.get("toolName") == TOOL:
        return {}
    config, _ = load_config(payload)
    size = payload.get("chars", 0) // 4
    if config["large_output_tokens"] and size >= config["large_output_tokens"]:
        return {"append": LARGE_HINT.format(size=human(size))}
    entries = payload.get("entries") or []
    failed = payload.get("isError", False)
    if failed and config["error_hint"] and not error_hinted(entries):
        return {"append": ERROR_HINT}
    every = 0 if failed else config["success_hint_tokens"]
    if not (config["aggressive"] or every):
        return {}
    if not is_last_call(entries, payload.get("toolCallId")):
        return {}
    total, at_last_hint = work_since_checkpoint(entries)
    total += size  # the result being hinted is not in the context yet
    if config["aggressive"]:
        return {"append": NUDGE.format(
            context=human(context_now(payload.get("usage"), entries)), size=human(total))}
    if total - at_last_hint >= every:
        return {"append": SUCCESS_HINT.format(size=human(total))}
    return {}


def run(command: str, data: object) -> object:
    """Run one command on its decoded JSON input, returning what to send back."""
    if command == "spec":
        return spec()
    if command == "check":
        return check(cast(Folders, data))
    if command == "call":
        return call(cast(CallPayload, data))
    if command == "turn_end":
        return turn_end(cast(TurnEndPayload, data))
    if command == "tool_result":
        return tool_result(cast(ToolResultPayload, data))
    raise ValueError(f"unknown command {command!r}")


def main() -> None:
    """Read JSON from stdin, run the command named on the command line, write JSON."""
    data: object = json.loads(sys.stdin.buffer.read().decode("utf-8", "replace") or "{}")
    json.dump(run(sys.argv[1], data), sys.stdout)


if __name__ == "__main__":
    main()
