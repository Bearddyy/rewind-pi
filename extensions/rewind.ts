/**
 * Bridge between pi and rewind.py. You should not need to edit this file: all behaviour and
 * every word the model sees lives in rewind.py. This only forwards pi events there and applies
 * the answer.
 *
 * The reply types below mirror the TypedDicts in rewind.py.
 */
import { spawn } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import {
	CONFIG_DIR_NAME,
	type ExtensionAPI,
	type ExtensionContext,
	getAgentDir,
	type ProjectedSessionEntry,
	type SessionBoundaryDraft,
	type SessionEntry,
	type ToolDefinition,
} from "@earendil-works/pi-coding-agent";

const SCRIPT = join(dirname(fileURLToPath(import.meta.url)), "rewind.py");
const PYTHON = process.env.PI_REWIND_PYTHON || (process.platform === "win32" ? "python" : "python3");

/** Reply to `spec`: the tool definition. */
type Spec = Pick<
	ToolDefinition,
	"name" | "label" | "description" | "promptSnippet" | "promptGuidelines" | "parameters"
>;

/** A question rewind.py wants put to the user. */
interface Ask {
	title: string;
	options: string[];
	timeoutSeconds: number;
}

/** The user's answer to an Ask. "none" means nobody answered. */
type Answer = "remove" | "decline" | "none";

/** Reply to `call`: a question, or the tool result. */
type CallReply =
	| { ask: Ask }
	| { ask?: undefined; text: string; details: Record<string, unknown>; isError: boolean };

/** An entry to copy onto a forked branch. */
interface Carry {
	id: string;
	as: "user" | "message" | "state";
}

/** Reply to `turn_end`: empty, or a rewind to apply. */
type Plan =
	| { note?: undefined }
	| {
			note: string;
			drop: string[];
			details: Record<string, unknown>;
			fork?: { parentId: string; carry: Carry[] };
			label?: { id: string; text: string };
			debugFile?: string;
			warnings?: string[];
	  };

/** Run one rewind.py command: JSON in, JSON out. T is the reply type for that command. */
function python<T>(command: "spec" | "check" | "call" | "turn_end" | "tool_result", input: object): Promise<T> {
	return new Promise((resolve, reject) => {
		const child = spawn(PYTHON, ["-I", SCRIPT, command], { timeout: 15_000 });
		let out = "";
		let err = "";
		child.stdout.setEncoding("utf8").on("data", (data: string) => (out += data));
		child.stderr.setEncoding("utf8").on("data", (data: string) => (err += data));
		child.on("error", (error) => reject(new Error(`rewind could not run ${PYTHON}: ${error.message}`)));
		child.on("close", (code) => {
			if (code !== 0) return reject(new Error(`rewind.py ${command} failed: ${err.trim() || `exit ${code}`}`));
			try {
				resolve(JSON.parse(out) as T);
			} catch {
				reject(new Error(`rewind.py ${command} returned invalid JSON`));
			}
		});
		child.stdin.on("error", () => {}); // an early exit is reported by "close"
		child.stdin.end(JSON.stringify(input, withoutImageData));
	});
}

/** JSON.stringify replacer: image bytes are not needed to decide anything. */
function withoutImageData(_key: string, value: unknown): unknown {
	const isImage = typeof value === "object" && value !== null && "type" in value && value.type === "image";
	return isImage ? { type: "image" } : value;
}

/** Where rewind.py should look for rewind.json. Untrusted projects are skipped. */
function settings(ctx: ExtensionContext): { agentDir: string; projectConfigDir: string | null } {
	return {
		agentDir: getAgentDir(),
		projectConfigDir: ctx.isProjectTrusted() ? join(ctx.cwd, CONFIG_DIR_NAME) : null,
	};
}

/** The model's current context as rewind.py's "entry" objects. */
function plain(entries: ProjectedSessionEntry[]): object[] {
	return entries.map(({ sourceEntry, messages }) => ({
		id: sourceEntry.id,
		type: sourceEntry.type,
		customType: "customType" in sourceEntry ? sourceEntry.customType : undefined,
		details: "details" in sourceEntry ? sourceEntry.details : undefined,
		messages,
	}));
}

/** The raw session branch without message content. */
function outline(entries: SessionEntry[]): object[] {
	return entries.map((entry) => ({
		id: entry.id,
		type: entry.type,
		parentId: entry.parentId,
		targetId: "targetId" in entry ? entry.targetId : undefined,
		customType: "customType" in entry ? entry.customType : undefined,
		role: entry.type === "message" ? entry.message.role : undefined,
	}));
}

// Only used by "branch": "fork". NOT part of pi's extension API: extensions are handed the
// session manager typed as read-only. If a pi update removes or changes branch(), rewind falls
// back to hiding entries in place.
interface Branchable {
	branch?: (id: string) => void;
	getLeafId(): string | null;
}

/** Move the session to a new branch under parentId. False if pi would not. */
function fork(session: Branchable, parentId: string): boolean {
	const before = session.getLeafId();
	try {
		session.branch!(parentId);
		if (session.getLeafId() === parentId) return true;
		if (before) session.branch!(before);
	} catch {
		// reported by the caller
	}
	return false;
}

/** Copies of the entries a fork leaves behind that an in-place rewind would have kept. */
function copies(carry: Carry[], shown: ProjectedSessionEntry[], ctx: ExtensionContext): SessionBoundaryDraft[] {
	return carry.map(({ id, as }): SessionBoundaryDraft => {
		const entry = ctx.sessionManager.getEntry(id);
		/** The error for an entry that is missing or not what rewind.py expected. */
		const lost = () => new Error(`rewind could not copy entry ${id}, so nothing was rewound`);
		if (as === "state") {
			if (entry?.type !== "custom") throw lost();
			return { type: "custom", customType: entry.customType, data: entry.data };
		}
		const message = shown.find((item) => item.sourceEntry.id === id)?.messages[0];
		if (message?.role !== "user" && message?.role !== "custom") throw lost();
		const { content } = message;
		if (as === "user") return { type: "custom_message", customType: "rewind-kept-user", content, display: true };
		if (entry?.type !== "custom_message") throw lost();
		const { customType, display, details } = entry;
		return { type: "custom_message", customType, content, display, details };
	});
}

/** Put rewind.py's question to the user, giving up after its timeout. */
async function askUser(ctx: ExtensionContext, ask: Ask, signal?: AbortSignal): Promise<Answer> {
	if (!ctx.hasUI) return "none";
	const timedOut = new AbortController();
	const timer = ask.timeoutSeconds ? setTimeout(() => timedOut.abort(), ask.timeoutSeconds * 1000) : undefined;
	try {
		const choice = await ctx.ui.select(ask.title, ask.options, {
			signal: signal ? AbortSignal.any([signal, timedOut.signal]) : timedOut.signal,
		});
		if (choice === ask.options[0]) return "remove";
		return choice === undefined && timedOut.signal.aborted ? "none" : "decline";
	} finally {
		clearTimeout(timer);
	}
}

/** Show a problem to the user without stopping the agent. */
function warn(ctx: ExtensionContext, error: unknown): void {
	ctx.ui.notify(error instanceof Error ? error.message : String(error), "warning");
}

/** Extension entry point: register the rewind tool and the three event handlers. */
export default async function (pi: ExtensionAPI): Promise<void> {
	const spec = await python<Spec>("spec", {});

	pi.registerTool({
		...spec,
		exposure: "model-only",
		/** The model called rewind. This only answers; the rewind happens at turn_end. */
		async execute(toolCallId, params, signal, _onUpdate, ctx) {
			const request = {
				...settings(ctx),
				toolCallId,
				params,
				entries: plain(ctx.sessionManager.buildSessionProjection().entries),
			};
			let result = await python<CallReply>("call", request);
			if (result.ask) {
				const answer = await askUser(ctx, result.ask, signal);
				result = await python<CallReply>("call", { ...request, answer });
			}
			if (result.ask) throw new Error("rewind.py asked again after being answered");
			return { content: [{ type: "text", text: result.text }], details: result.details, isError: result.isError };
		},
	});

	/** Report problems in rewind.json when a session starts. */
	pi.on("session_start", async (_event, ctx) => {
		try {
			const { warnings } = await python<{ warnings: string[] }>("check", settings(ctx));
			for (const warning of warnings) warn(ctx, warning);
		} catch (error) {
			warn(ctx, error);
		}
	});

	/** Append a hint to another tool's output when rewind.py has one. */
	pi.on("tool_result", async (event, ctx) => {
		// Nested results are read by a script, not by the model, so leave them alone.
		if (event.parentToolCallId || !pi.getActiveTools().includes(spec.name)) return;
		try {
			const { append } = await python<{ append?: string }>("tool_result", {
				...settings(ctx),
				toolCallId: event.toolCallId,
				toolName: event.toolName,
				isError: event.isError,
				chars: event.content.reduce((n, c) => n + (c.type === "text" ? c.text.length : 0), 0),
				entries: plain(ctx.sessionManager.buildSessionProjection().entries),
				usage: ctx.getContextUsage(),
			});
			if (!append) return;
			return {
				content: [...event.content, { type: "text" as const, text: append }],
				structuredContent: event.structuredContent,
			};
		} catch (error) {
			warn(ctx, error);
		}
	});

	/**
	 * The rewind itself: once the turn is saved, hide entries from the model with context edits,
	 * or fork the session. Either way the session file keeps everything.
	 */
	pi.on("turn_end", async (event, ctx) => {
		if (!event.toolResults.some((result) => result.toolName === spec.name)) return;
		try {
			const session = ctx.sessionManager as unknown as Branchable;
			const plan = await python<Plan>("turn_end", {
				...settings(ctx),
				outcome: event.outcome,
				toolResultEntryIds: event.toolResultEntryIds,
				entries: plain(event.context.contextEntries),
				path: outline(ctx.sessionManager.getBranch()),
				canFork: typeof session.branch === "function",
				otherDrafts: event.entries.length,
				debugDir: join(ctx.cwd, CONFIG_DIR_NAME, "rewind-debug"),
				sessionFile: ctx.sessionManager.getSessionFile(),
				usage: ctx.getContextUsage(),
			});
			if (!plan.note) return;
			for (const warning of plan.warnings ?? []) warn(ctx, warning);
			if (plan.debugFile) ctx.ui.notify(`rewind debug: ${plan.debugFile}`, "info");
			// Read what a fork needs before moving, and label the detour before leaving it.
			const kept = plan.fork ? copies(plan.fork.carry, event.context.contextEntries, ctx) : [];
			if (plan.label) pi.setLabel(plan.label.id, plan.label.text);
			const forked = plan.fork && fork(session, plan.fork.parentId);
			if (plan.fork && !forked) warn(ctx, "rewind: pi would not fork, so it rewound in place.");
			const changes: SessionBoundaryDraft[] = forked
				? kept
				: plan.drop.map((targetId) => ({ type: "context_edit" as const, targetId, replacement: null }));
			return {
				entries: [
					...event.entries,
					...changes,
					{
						type: "custom_message" as const,
						customType: "rewind-note",
						content: plan.note,
						display: true,
						details: plan.details,
					},
				],
				continue: true,
			};
		} catch (error) {
			warn(ctx, error);
		}
	});
}
