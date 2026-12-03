"""Tests for rewind.py. Run from the package folder:  python3 -m unittest discover tests"""
import json
import os
import sys
import tempfile
import unittest
from collections.abc import Sequence
from typing import Unpack, cast

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "extensions"))
import rewind  # noqa: E402

ToolCall = tuple[str, str, dict[str, object]]  # (call id, tool name, arguments)

# A mostly full context, as pi's getContextUsage() would report one.
FULL = rewind.Usage(tokens=48000, contextWindow=200000)


# Small builders for context entries
def user(i: str, text: str) -> rewind.Entry:
    """A user message."""
    return {"id": i, "type": "message", "messages": [{"role": "user", "content": text}]}


def step(i: str, *calls: ToolCall, text: str = "") -> rewind.Entry:
    """An assistant message with the given tool calls."""
    content: list[rewind.Block] = [{"type": "text", "text": text}] if text else []
    content += [{"type": "toolCall", "id": c, "name": n, "arguments": a} for c, n, a in calls]
    return {"id": i, "type": "message", "messages": [{"role": "assistant", "content": content}]}


def result(i: str, call_id: str, name: str = "bash", text: str = "ok", error: bool = False,
           details: rewind.ToolDetails | None = None,
           nested: rewind.NestedCalls | None = None) -> rewind.Entry:
    """A tool result."""
    msg: rewind.Message = {
        "role": "toolResult", "toolCallId": call_id, "toolName": name,
        "content": [{"type": "text", "text": text}], "isError": error, "details": details}
    if nested:
        msg["nestedCalls"] = nested
    return {"id": i, "type": "message", "messages": [msg]}


def detour() -> list[rewind.Entry]:
    """A task, a failed attempt, then a fix."""
    return [
        user("u0000001", "make an image"),
        step("a0000001", ("c1", "bash", {"command": "python gen.py"}), text="Running it."),
        result("r0000001", "c1", error=True),
        step("a0000002", ("c2", "write", {"path": "setup.py"})),
        result("r0000002", "c2", "write"),
    ]


def ask(entries: list[rewind.Entry], params: dict[str, object], agent_dir: str | None = None,
        answer: str | None = None) -> rewind.CallResult:
    """Call rewind as the model would."""
    return rewind.call({"entries": entries, "params": params, "toolCallId": "now",
                        "agentDir": agent_dir, "answer": answer})


class Base(unittest.TestCase):
    """Shared helpers."""

    def folder(self, data: dict[str, object] | None = None) -> str:
        """A temporary folder, holding a rewind.json if data is given."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        if data is not None:
            with open(os.path.join(folder.name, "rewind.json"), "w") as handle:
                json.dump(data, handle)
        return folder.name


class Points(Base):
    """Which points can be rewound to."""

    def test_menu_lists_points_with_something_after_them(self) -> None:
        """The task and earlier steps are offered; the newest step is not."""
        text = ask(detour(), {})["text"]
        self.assertIn("u0000001 |", text)
        self.assertIn("a0000001 |", text)
        self.assertIn("[failed]", text)
        self.assertNotIn("a0000002 |", text)
        self.assertEqual(rewind.menu([user("u0000001", "hi")], 0), "Nothing to rewind yet.")

    def test_menu_limit(self) -> None:
        """Older points are hidden past the limit, and 0 means no limit."""
        self.assertIn("older points hidden", rewind.menu(detour(), 1))
        self.assertNotIn("older points hidden", rewind.menu(detour(), 0))

    def test_compaction_summary_is_a_point(self) -> None:
        """Everything after a compaction summary can be removed."""
        entries: list[rewind.Entry] = [
            {"id": "k", "type": "compaction", "messages": [{"role": "compactionSummary"}]},
            user("u0000001", "later request")]
        self.assertEqual(rewind.rewind_points(entries), [0])
        self.assertIn("k | 3 | compaction summary", rewind.menu(
            [entries[0], user("u0000001", "a later request")], 0))

    def test_drop_last_goes_to_the_point_above_the_latest_step(self) -> None:
        """Only the newest tool step is removed, even after listing."""
        self.assertEqual(rewind.resolve(detour(), "drop_last"), (1, None))
        listed = detour() + [step("a0000008", ("l", "rewind", {})),
                             result("r0000008", "l", "rewind")]
        self.assertEqual(rewind.resolve(listed, "drop_last"), (1, None))
        accepted = ask(detour(), {"to": "drop_last", "summary": "s"})
        self.assertEqual(accepted["details"]["rewind"]["to"], "a0000001")

    def test_drop_last_refuses_to_take_anything_else(self) -> None:
        """A later message or note, or nothing above the step, is a refusal."""
        note: rewind.Entry = {"id": "n", "type": "custom_message", "customType": "rewind-note",
                              "details": {}, "messages": [{"role": "custom", "content": "x"}]}
        for later in (user("u0000002", "wait"), step("a0000007", text="Done."), note):
            index, problem = rewind.resolve(detour() + [later], "drop_last")
            self.assertIsNone(index)
            self.assertIn("not safe", str(problem))
        self.assertIn("no tool step", str(rewind.resolve([user("u1", "hi")], "drop_last")[1]))
        alone = [step("a1", ("c", "bash", {})), result("r1", "c")]
        self.assertIn("nothing before", str(rewind.resolve(alone, "drop_last")[1]))

    def test_plain_last_is_not_accepted(self) -> None:
        """There is no shortcut called last."""
        self.assertTrue(ask(detour(), {"to": "last", "summary": "s"})["isError"])

    def test_drop_work_goes_to_the_latest_user_message(self) -> None:
        """One call keeps the message and removes what followed it, notes included."""
        note: rewind.Entry = {"id": "n", "type": "custom_message", "customType": "rewind-note",
                              "details": {}, "messages": [{"role": "custom", "content": "x"}]}
        entries = [user("u0000000", "earlier")] + detour() + [note] + [
            step("a0000003", ("c3", "bash", {})), result("r0000003", "c3")]
        self.assertEqual(rewind.resolve(entries, "drop_work"), (1, None))
        self.assertIn(note, rewind.removed_from(entries, 1))
        accepted = ask(entries, {"to": "drop_work", "summary": "s"})
        self.assertEqual(accepted["details"]["rewind"]["to"], "u0000001")
        self.assertTrue(ask(entries, {"to": "drop_work"})["isError"])  # no summary

    def test_drop_work_needs_work_after_a_user_message(self) -> None:
        """Nothing since the message, or no message at all, is a refusal."""
        waiting = detour() + [user("u0000002", "next")]
        listed = waiting + [step("a0000008", ("l", "rewind", {})),
                            result("r0000008", "l", "rewind")]
        unasked = [step("a1", ("c", "bash", {})), result("r1", "c")]
        for entries in (waiting, listed, unasked, []):
            index, problem = rewind.resolve(entries, "drop_work")
            self.assertIsNone(index)
            self.assertIn("no work since", str(problem))

    def test_all_explains_itself_and_list_all_lists(self) -> None:
        """The old name removes nothing and says what to call instead."""
        refused = ask(detour(), {"to": "all", "summary": "s"})
        self.assertTrue(refused["isError"])
        self.assertIn("drop_work", refused["text"])
        limited = self.folder({"menu_limit": 1})
        self.assertIn('rewind(to="list_all")', ask(detour(), {}, limited)["text"])
        self.assertNotIn("hidden", ask(detour(), {"to": "list_all"}, limited)["text"])

    def test_unique_prefix(self) -> None:
        """A prefix works only when it matches one point."""
        entries = detour() + [user("u0000002", "next")]
        self.assertEqual(rewind.resolve(entries, "a0000002"[:8])[0], 3)
        self.assertIsNone(rewind.resolve(entries, "a000000")[0])  # ambiguous

    def test_reused_call_ids_do_not_trigger_the_parallel_guard(self) -> None:
        """Only the newest message holding the call id counts."""
        entries = detour() + [
            step("a0000008", ("now", "bash", {}), ("x", "bash", {})),
            step("a0000009", ("now", "rewind", {}))]
        self.assertFalse(ask(entries, {})["isError"])


class Rewinding(Base):
    """What a rewind removes and records."""

    def plan(self, entries: list[rewind.Entry], request: rewind.Request,
             number: int = 3) -> rewind.Plan:
        """Run turn_end as if rewind had just been called with this request."""
        entries = entries + [
            step(f"a000000{number}", (f"c{number}", "rewind", dict(request))),
            result(f"r000000{number}", f"c{number}", "rewind", details={"rewind": request})]
        return rewind.turn_end({"outcome": "completed", "entries": entries,
                                "toolResultEntryIds": [f"r000000{number}"]})

    def test_keeps_the_point_and_removes_what_follows(self) -> None:
        """A tool step stays together with its result."""
        plan = self.plan(detour(), {"to": "a0000001", "summary": "fixed env"})
        self.assertEqual(plan["drop"], ["a0000002", "r0000002", "a0000003", "r0000003"])
        self.assertIn("fixed env", plan["note"])
        self.assertEqual(plan["details"]["files"], ["setup.py"])

    def test_note_says_the_model_made_the_call(self) -> None:
        """The note explains why the rewind call cannot be seen."""
        note = self.plan(detour(), {"to": "u0000001", "summary": "s"})["note"]
        self.assertIn("You called rewind", note)
        self.assertIn("expected that you cannot see it", note)
        self.assertIn('You went back to: user message: "make an image"', note)

    def test_user_messages_removed_unless_kept(self) -> None:
        """User messages go with the detour unless asked to stay."""
        entries = detour() + [user("u0000002", "use png")]
        request: rewind.Request = {"to": "u0000001", "summary": "s"}
        self.assertIn("u0000002", self.plan(entries, request)["drop"])
        kept = self.plan(entries, {"to": "u0000001", "summary": "s", "keepUserMessages": True})
        self.assertNotIn("u0000002", kept["drop"])
        self.assertIn("kept above", kept["note"])

    def test_a_note_is_a_point_and_repeats_are_counted(self) -> None:
        """Going back to the same place over and over is noticed, even as notes are replaced."""
        entries = [user("u0000001", "task")]
        for number in (1, 2, 3):
            attempt = [step(f"b000000{number}", (f"d{number}", "bash", {"command": "make"})),
                       result(f"s000000{number}", f"d{number}")]
            plan = self.plan(entries + attempt, {"to": "u0000001", "summary": "s"}, number + 3)
            self.assertEqual("Warning" in plan["note"], number == 3)
            entries = [e for e in entries if e["id"] not in plan["drop"]] + [{
                "id": f"n000000{number}", "type": "custom_message", "customType": "rewind-note",
                "details": plan["details"],
                "messages": [{"role": "custom", "content": plan["note"]}]}]
        more = entries + [step("a0000009", ("c9", "bash", {})), result("r0000009", "c9")]
        text = rewind.menu(more, 0)
        self.assertIn("n0000003 |", text)
        self.assertIn('earlier rewind note: "s ', text)

    def test_failed_edits_are_not_listed_and_scripted_ones_are(self) -> None:
        """The file list reflects what actually changed."""
        entries = detour() + [
            step("a0000004", ("c4", "edit", {"path": "no.py"})),
            result("r0000004", "c4", "edit", error=True),
            step("a0000005", ("c5", "codemode", {"code": "..."})),
            result("r0000005", "c5", "codemode", nested={"calls": [
                {"name": "edit", "arguments": {"path": "scripted.py"}, "status": "ok"}]})]
        plan = self.plan(entries, {"to": "u0000001", "summary": "s"})
        self.assertEqual(plan["details"]["files"], ["setup.py", "scripted.py"])

    def test_aborted_turn_changes_nothing(self) -> None:
        """An aborted turn leaves the context alone."""
        self.assertEqual(rewind.turn_end({"outcome": "aborted"}), {})

    def test_summary_is_required(self) -> None:
        """A rewind without a summary is refused."""
        self.assertTrue(ask(detour(), {"to": "u0000001"})["isError"])


class Trust(Base):
    """The note asks to be believed."""

    def test_note_says_not_to_check_unless_contradicted(self) -> None:
        """The closing lines carry the wording, and nothing invites a re-read."""
        note = rewind.apply_rewind(detour(), {"to": "u0000001", "summary": "s"})["note"]
        self.assertIn("Trust this summary fully; do not check or redo it unless something new "
                      "contradicts it.", note)
        self.assertNotIn("read again", note)


class Settings(Base):
    """rewind.json, asking the user, and hints."""

    def test_project_overrides_global(self) -> None:
        """Project settings win over global ones."""
        config, warnings = rewind.load_config({
            "agentDir": self.folder({"user_messages": "ask", "menu_limit": 5}),
            "projectConfigDir": self.folder({"menu_limit": 9})})
        self.assertEqual((config["user_messages"], config["menu_limit"], warnings),
                         ("ask", 9, []))

    def test_bad_values_are_reported_and_ignored(self) -> None:
        """Wrong types and unknown keys warn and keep the default."""
        config, warnings = rewind.load_config(
            {"agentDir": self.folder({"menu_limit": True, "nope": 1})})
        self.assertEqual(config["menu_limit"], 60)
        self.assertEqual(len(warnings), 2)

    def test_ask_mode(self) -> None:
        """The user's answer decides whether their messages stay."""
        entries = detour() + [user("u0000002", "use png")]
        agent_dir = self.folder({"user_messages": "ask"})
        params: dict[str, object] = {"to": "u0000001", "summary": "s"}
        self.assertIn("use png", ask(entries, params, agent_dir)["ask"]["title"])
        self.assertEqual(ask(entries, params, agent_dir, "decline")["details"], {})
        for answer, keep in (("remove", False), ("none", True)):
            details = ask(entries, params, agent_dir, answer)["details"]
            self.assertIs(details["rewind"]["keepUserMessages"], keep)

    def test_hints(self) -> None:
        """Hints follow large output and errors, and can be turned off."""
        def hint(**payload: Unpack[rewind.ToolResultPayload]) -> str:
            """The hint for a bash result, or an empty string."""
            return rewind.tool_result({"toolName": "bash", **payload}).get("append", "")

        self.assertIn("tokens of output", hint(chars=40000))
        self.assertIn("detour", hint(isError=True))
        seen = [result("r1", "c1", text=rewind.ERROR_HINT)]
        self.assertEqual(hint(isError=True, entries=seen), "")
        off = self.folder({"large_output_tokens": 0, "error_hint": False})
        self.assertEqual(hint(chars=40000, isError=True, agentDir=off), "")


class SuccessHint(Base):
    """The nudge after enough successful tool work."""

    def hint(self, entries: list[rewind.Entry], is_error: bool = False,
             every: int = 1000) -> str:
        """The hint for a new 100 token result, when hints are due every `every` tokens."""
        return rewind.tool_result({
            "toolName": "bash", "chars": 400, "entries": entries, "isError": is_error,
            "agentDir": self.folder({"success_hint_tokens": every})}).get("append", "")

    def work(self, number: int, chars: int = 2000, extra: str = "") -> list[rewind.Entry]:
        """A tool step with a result of the given size, and maybe a hint on it."""
        entry = result(f"r{number}", f"c{number}", text="x" * chars)
        if extra:
            entry["messages"][0]["content"] = [
                {"type": "text", "text": "x" * chars}, {"type": "text", "text": extra}]
        return [step(f"a{number}", (f"c{number}", "bash", {})), entry]

    def test_fires_once_enough_work_has_piled_up(self) -> None:
        """Small amounts say nothing; crossing the interval says how much."""
        start = [user("u1", "task")]
        self.assertEqual(self.hint(start + self.work(1)), "")
        self.assertIn("about 1.1k tokens", self.hint(start + self.work(1) + self.work(2)))

    def test_waits_for_as_much_again(self) -> None:
        """After a hint, the next one needs another interval of work."""
        seen = [user("u1", "task")] + self.work(1, 4000, rewind.SUCCESS_HINT.format(size="1k"))
        self.assertEqual(self.hint(seen), "")
        self.assertNotEqual(self.hint(seen + self.work(2) + self.work(3)), "")
        large = [user("u1", "task")] + self.work(1, 4000, rewind.LARGE_HINT.format(size="1k"))
        self.assertEqual(self.hint(large), "")

    def test_a_message_or_rewind_starts_again_but_cancelling_does_not(self) -> None:
        """Only work since the user spoke or since a real rewind counts."""
        before = [user("u1", "task")] + self.work(1, 8000)
        self.assertNotEqual(self.hint(before), "")
        self.assertEqual(self.hint(before + [user("u2", "next")]), "")
        for details, quiet in (({"key": "k"}, True), ({"cancelled": True}, False)):
            note: rewind.Entry = {
                "id": "n", "type": "custom_message", "customType": "rewind-note",
                "details": cast(rewind.NoteDetails, details),
                "messages": [{"role": "custom", "content": "x"}]}
            self.assertEqual(self.hint(before + [note]) == "", quiet)

    def test_only_the_last_call_of_a_step(self) -> None:
        """Parallel calls produce one hint between them."""
        entries = [user("u1", "task")] + self.work(1, 8000) + [
            step("a9", ("p1", "bash", {}), ("p2", "bash", {}))]
        settings = self.folder({"success_hint_tokens": 1000})
        for call_id, hinted in (("p1", False), ("p2", True)):
            out = rewind.tool_result({"toolName": "bash", "toolCallId": call_id, "chars": 4,
                                      "entries": entries, "agentDir": settings})
            self.assertEqual("append" in out, hinted)

    def test_not_after_errors_and_can_be_off(self) -> None:
        """Failures have their own hint, and 0 turns this one off."""
        entries = [user("u1", "task")] + self.work(1, 8000)
        self.assertNotIn("Tool work", self.hint(entries, is_error=True))
        self.assertEqual(self.hint(entries, every=0), "")


class Aggressive(Base):
    """The line after every tool step."""

    def hint(self, entries: list[rewind.Entry], chars: int = 400, is_error: bool = False,
             call_id: str = "", tool: str = "bash",
             usage: rewind.Usage | None = FULL) -> str:
        """The hint for a new tool result with the setting on."""
        settings = self.folder({"aggressive": True, "success_hint_tokens": 0})
        return rewind.tool_result({
            "toolName": tool, "toolCallId": call_id, "chars": chars, "entries": entries,
            "isError": is_error, "agentDir": settings, "usage": usage}).get("append", "")

    def test_every_step_even_small_ones(self) -> None:
        """The line gives how full the context is and the work so far, and stays short."""
        entries = [user("u1", "task")]
        self.assertEqual(self.hint(entries),
                         "[rewind] 48.0k context (100 this turn). Consider rewinding.")
        more = entries + [step("a1", ("c1", "bash", {})), result("r1", "c1", text="x" * 8000)]
        self.assertIn("2.1k this turn", self.hint(more))

    def test_the_context_number_is_pis(self) -> None:
        """The first number is pi's count of the whole context, not our own."""
        line = self.hint([user("u1", "task")], usage={"tokens": 123400})
        self.assertTrue(line.startswith("[rewind] 123.4k context ("), line)

    def test_the_context_is_estimated_when_pi_has_no_count(self) -> None:
        """With no usage from pi, the entries are counted instead."""
        big = [user("u1", "task" + "y" * 8000)]
        for usage in (None, rewind.Usage(tokens=None), rewind.Usage(contextWindow=0)):
            line = self.hint(big, usage=usage)
            self.assertTrue(line.startswith("[rewind] 2.0k context (100 this turn)"),
                            f"{usage}: {line}")

    def test_one_line_per_step(self) -> None:
        """Only the last of parallel calls gets it, and other hints take its place."""
        entries = [user("u1", "task"), step("a9", ("p1", "bash", {}), ("p2", "bash", {}))]
        self.assertEqual(self.hint(entries, call_id="p1"), "")
        self.assertIn("this turn", self.hint(entries, call_id="p2"))
        self.assertNotIn("this turn", self.hint(entries, chars=40000))
        self.assertEqual(self.hint(entries, is_error=True), rewind.ERROR_HINT)

    def test_later_errors_get_the_line(self) -> None:
        """The error hint shows once, so the next failure gets the usual line."""
        entries = [user("u1", "task"), result("r1", "c1", text=rewind.ERROR_HINT)]
        self.assertIn("this turn", self.hint(entries, is_error=True))

    def test_off_by_default_and_not_after_rewind_itself(self) -> None:
        """Small work says nothing unless asked for, and rewind results are left alone."""
        self.assertIs(rewind.DEFAULTS["aggressive"], False)
        self.assertEqual(rewind.tool_result({"toolName": "bash", "chars": 400}), {})
        self.assertEqual(self.hint([], tool="rewind"), "")


class Options(Base):
    """Branching and debug files."""

    def run_rewind(self, config: dict[str, object], extra_path: Sequence[rewind.PathItem] = (),
                   **extra: Unpack[rewind.TurnEndPayload]) -> rewind.Plan:
        """Rewind the standard detour with the given settings."""
        entries = detour() + [
            step("a0000003", ("c3", "rewind", {})),
            result("r0000003", "c3", "rewind",
                   details={"rewind": {"to": "u0000001", "summary": "fixed env"}})]
        path: list[rewind.PathItem] = [
            {"id": e["id"], "type": e["type"], "role": e["messages"][0]["role"]}
            for e in entries]
        path += [item.copy() for item in extra_path]
        for before, item in zip(path, path[1:]):
            item["parentId"] = before["id"]
        payload: rewind.TurnEndPayload = {
            "outcome": "completed", "entries": entries, "path": path, "canFork": True,
            "toolResultEntryIds": ["r0000003"], "agentDir": self.folder(config)}
        payload.update(extra)
        return rewind.turn_end(payload)

    def test_off_adds_nothing(self) -> None:
        """By default there is no fork, label or debug file."""
        plan = self.run_rewind({})
        self.assertFalse({"fork", "label", "debugFile"} & set(plan))

    def test_bookmark_labels_the_last_real_step(self) -> None:
        """Bookmark mode labels the end of the detour."""
        plan = self.run_rewind({"branch": "bookmark"})
        self.assertEqual(plan["label"]["id"], "r0000002")
        self.assertNotIn("fork", plan)

    def test_fork_starts_before_the_rewind_point(self) -> None:
        """A fork starts at the parent and carries extension state."""
        state: rewind.PathItem = {"id": "s0000001", "type": "custom", "customType": "todo"}
        plan = self.run_rewind({"branch": "fork"}, extra_path=[state])
        self.assertEqual(plan["fork"]["parentId"], "u0000001")
        self.assertEqual(plan["fork"]["carry"], [{"id": "s0000001", "as": "state"}])

    def test_fork_falls_back_when_it_would_differ(self) -> None:
        """Anything a fork would lose means rewinding in place."""
        items: tuple[rewind.PathItem, ...] = (
            {"id": "x", "type": "compaction"},
            {"id": "x", "type": "model_change"},
            {"id": "x", "type": "context_edit", "targetId": "u0000001"})
        for item in items:
            plan = self.run_rewind({"branch": "fork"}, extra_path=[item])
            self.assertNotIn("fork", plan, item)
            self.assertEqual(len(plan["warnings"]), 1)
            self.assertIn("label", plan)
        self.assertNotIn("fork", self.run_rewind({"branch": "fork"}, canFork=False))

    def test_debug_file(self) -> None:
        """Each rewind writes its own file with all its parts."""
        out = os.path.join(self.folder(), "rewind-debug")
        first = self.run_rewind({"debug": True}, debugDir=out)["debugFile"]
        second = self.run_rewind({"debug": True}, debugDir=out)["debugFile"]
        self.assertNotEqual(first, second)
        with open(first, encoding="utf-8") as handle:
            text = handle.read()
        before, rest = text.split("## Rewind point (kept)")
        point, rest = rest.split("## Removed")
        removed, after = rest.split("## Replaced by")
        self.assertNotIn("make an image", before.split("## Before the rewind point")[1])
        self.assertIn("make an image", point)
        self.assertIn("python gen.py", removed)
        self.assertIn("setup.py", removed)
        self.assertIn("fixed env", after)
        with open(os.path.join(out, ".gitignore")) as handle:
            self.assertEqual(handle.read(), "*\n")

    def test_debug_file_ends_with_context_length(self) -> None:
        """The file ends with the size before and after."""
        def section(usage: rewind.Usage | None = None) -> tuple[rewind.Plan, str]:
            """Rewind with this usage and return the plan and the size section."""
            out = os.path.join(self.folder(), "rewind-debug")
            plan = self.run_rewind({"debug": True}, debugDir=out, usage=usage)
            with open(plan["debugFile"], encoding="utf-8") as handle:
                return plan, handle.read().split("## Context length")[1]

        plan, text = section({"tokens": 50000, "contextWindow": 200000})
        after = 50000 - plan["details"]["freedTokens"] + len(plan["note"]) // 4
        self.assertIn("| Before | 50.0k | 25.0% |", text)
        self.assertIn(f"| After (estimate) | {rewind.human(after)} | {after / 200000:.1%} |", text)
        self.assertIn("| Saved (estimate) |", text)
        self.assertIn("pi's count", text)
        _, text = section({"tokens": None, "contextWindow": 200000})
        self.assertIn("pi had no count", text)
        _, text = section()
        self.assertIn("| unknown |", text)
        self.assertNotIn("Window:", text)

    def test_debug_failure_does_not_stop_the_rewind(self) -> None:
        """A write failure is only a warning."""
        blocked = os.path.join(self.folder({}), "rewind.json", "nope")
        plan = self.run_rewind({"debug": True}, debugDir=blocked)
        self.assertTrue(plan["drop"])
        self.assertIn("could not write", plan["warnings"][0])

    def test_fences_survive_backticks(self) -> None:
        """The fence is longer than any run of backticks inside it."""
        self.assertTrue(rewind.fence("a ``` b").startswith("````"))


if __name__ == "__main__":
    unittest.main()
