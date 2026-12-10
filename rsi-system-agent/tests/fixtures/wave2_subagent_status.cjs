const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");

const output = "已完成的实验记录与复验路径。".repeat(450);
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

if (process.argv.includes("--mode")) {
    const release = path.join(process.env.GEN2_SUBAGENTS_DIR, "release");
    (async () => {
        const end = Date.now() + 6000;
        while (!fs.existsSync(release) && Date.now() < end) await pause(20);
        console.log(JSON.stringify({
            type: "message_end", message: { role: "assistant", content: [{ type: "text", text: output }] },
        }));
    })();
} else {
    (async () => {
        const [, , extension, scratch, pi, mode] = process.argv;
        const agent = path.join(scratch, "agent");
        const state = path.join(scratch, "subagents");
        fs.mkdirSync(path.join(agent, "agents"), { recursive: true });
        fs.mkdirSync(state, { recursive: true });
        process.env.PI_CODING_AGENT_DIR = agent;
        process.env.GEN2_SUBAGENTS_DIR = state;
        fs.writeFileSync(path.join(agent, "agents/sol-worker.md"),
            "---\nname: sol-worker\ndescription: fixture\nmodel: sol-model\n---\nFixture.\n");
        fs.writeFileSync(path.join(agent, "models.json"), JSON.stringify({ providers: { gen2: {
            baseUrl: "http://127.0.0.1:1/v1", apiKey: "fixture", models: [{ id: "sol-model", api: "openai-responses" }],
        } } }));
        for (let index = 0; index < 74; index++) {
            const id = "sub-fixture-" + String(index).padStart(3, "0");
            const job = path.join(state, id);
            fs.mkdirSync(job);
            const files = Object.fromEntries(["session", "log", "stderr", "inbox"].map(
                (name) => [name + "_path", path.join(job, name + ".jsonl")],
            ));
            fs.writeFileSync(path.join(job, "meta.json"), JSON.stringify({
                job_id: id, agent: "sol-worker", status: index % 12 ? "completed" : "failed",
                started_at: 1780000000 + index, finished_at: 1780000020 + index,
                round: 1, elapsed_sec: 20, retryable: false, exit_code: 0, ...files,
                final_output_preview: output.slice(0, 4000),
            }));
        }
        const { createJiti } = require(path.join(pi, "node_modules/jiti"));
        const jiti = createJiti(path.join(pi, "package.json"), { interopDefault: true, alias: {
            "@earendil-works/pi-coding-agent": path.join(pi, "node_modules/@earendil-works/pi-coding-agent/dist/index.js"),
            "@earendil-works/pi-ai": path.join(pi, "node_modules/@earendil-works/pi-ai/dist/index.js"),
            typebox: path.join(pi, "node_modules/typebox/build/index.mjs"),
        } });
        const mod = await jiti.import(extension);
        const tools = {};
        const completions = [];
        (mod.default || mod)({
            registerTool: (tool) => { tools[tool.name] = tool; },
            on: () => {},
            events: { on: () => {}, emit: () => {} },
            sendMessage: (message) => { completions.push(message); },
        });
        const call = (name, args) => tools[name].execute("fixture", args, null, null, { cwd: scratch });
        const ids = [];
        const bytes = (result) => Buffer.byteLength(result.content[0].text);
        let defaultList, fullList;
        try {
            for (let i = 0; i < 3; i++) {
                const result = await call("subagent_start", { agent: "sol-worker", task: "fixture", timeout_sec: 10 });
                assert.equal(result.details.ok, true);
                ids.push(result.details.job_id);
            }
            const blocked = await call("subagent_start", { agent: "sol-worker", task: "fixture" });
            assert.equal(blocked.details.error_code, "max_concurrent_subagents_reached");
            defaultList = await call("subagent_status", {});
            fullList = await call("subagent_status", { full: true });
            assert.equal(fullList.details.subagents.length, 77);
            if (mode === "check") {
                assert.equal(defaultList.details.count, 77);
                assert.equal(defaultList.details.active_count, 3);
                assert.equal(defaultList.details.max_concurrent_subagents, 3);
                assert.equal(defaultList.details.subagents.length, 9);
                assert.ok(defaultList.details.subagents.every((entry) => !("session_path" in entry)));
            }
        } finally {
            fs.writeFileSync(path.join(state, "release"), "");
        }
        const end = Date.now() + 8000;
        while (completions.length < 3 && Date.now() < end) await pause(20);
        assert.equal(completions.length, 3);
        const defaultJob = await call("subagent_status", { job_id: ids[0] });
        const fullJob = await call("subagent_status", { job_id: ids[0], full: true });
        assert.equal(fullJob.details.session_path.endsWith("session.jsonl"), true);
        assert.ok(fullJob.details.final_output.length > 400);
        if (mode === "check") {
            assert.equal(defaultJob.details.status, "completed");
            assert.ok(!("recent_log_lines" in defaultJob.details));
            assert.ok(!("final_output_preview" in completions[0].details));
            assert.ok(!completions[0].content.includes("/session.jsonl"));
        }
        console.log(JSON.stringify({
            default_list_bytes: bytes(defaultList), full_list_bytes: bytes(fullList),
            default_job_bytes: bytes(defaultJob), full_job_bytes: bytes(fullJob),
            completion_bytes: Buffer.byteLength(JSON.stringify(completions[0])),
            completion_text_bytes: Buffer.byteLength(completions[0].content),
        }));
    })().catch((error) => {
        console.error(error);
        process.exit(1);
    });
}
