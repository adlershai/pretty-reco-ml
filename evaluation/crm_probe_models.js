#!/usr/bin/env node
/** Probe which OpenAI model IDs the configured CRM key can actually retrieve. */
const fs = require("fs");
const path = require("path");

const CRM_ROOT = process.env.CRM_ROOT
    || "C:\\Users\\LENOVO\\node-projects\\pretty-ballerinas\\pretty-crm-api";

function loadCrmEnv() {
    const envPath = path.join(CRM_ROOT, ".env");
    if (!fs.existsSync(envPath)) return;
    for (const line of fs.readFileSync(envPath, "utf8").split(/\r?\n/)) {
        const trimmed = line.trim();
        if (!trimmed || trimmed.startsWith("#") || !trimmed.includes("=")) continue;
        const eq = trimmed.indexOf("=");
        const key = trimmed.slice(0, eq).trim();
        let value = trimmed.slice(eq + 1).trim();
        if ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'"))) {
            value = value.slice(1, -1);
        }
        if (key && process.env[key] == null) process.env[key] = value;
    }
}

loadCrmEnv();
process.chdir(CRM_ROOT);

const { getModel, getApiKey, getReasoningEffort, DEFAULT_MODEL, PRETTY_MODEL, modelsByRequestType } = require(
    path.join(CRM_ROOT, "lib", "openai")
);
const OpenAI = require(path.join(CRM_ROOT, "node_modules", "openai")).default;

const CANDIDATES = ["gpt-4.1", "gpt-5.6", "gpt-5.6-luna", "gpt-5.6-pro", "gpt-5"];

async function main() {
    const apiKey = getApiKey();
    const configured = {
        DEFAULT_MODEL,
        PRETTY_MODEL,
        watiImageIdentity: getModel("watiImageIdentity"),
        watiPrettyUnderstanding: getModel("watiPrettyUnderstanding"),
        watiPrettyDecision: getModel("watiPrettyDecision"),
        watiImageIdentityReasoning: getReasoningEffort("watiImageIdentity") || null,
        watiPrettyUnderstandingReasoning: getReasoningEffort("watiPrettyUnderstanding") || null,
        modelsByRequestType,
    };
    const result = { configured, apiKeyPresent: Boolean(apiKey), listed: [], probes: [] };
    if (!apiKey) {
        result.error = "OpenAI API key not configured";
        console.log(JSON.stringify(result, null, 2));
        process.exit(1);
    }
    const openai = new OpenAI({ apiKey });
    try {
        const listed = await openai.models.list();
        const ids = (listed.data || []).map((item) => item.id).sort();
        result.listed = ids.filter((id) => /gpt-4\.1|gpt-5/i.test(id));
        result.listedCount = ids.length;
    } catch (error) {
        result.listError = error.message;
    }
    for (const model of CANDIDATES) {
        const probe = { model, ok: false, error: null, withReasoningNone: false };
        try {
            await openai.responses.create({
                model,
                input: [{ type: "message", role: "user", content: "Reply with the single word pong." }],
                max_output_tokens: 16,
            });
            probe.ok = true;
        } catch (error) {
            probe.error = error.message;
            try {
                await openai.responses.create({
                    model,
                    input: [{ type: "message", role: "user", content: "Reply with the single word pong." }],
                    max_output_tokens: 16,
                    reasoning: { effort: "none" },
                });
                probe.ok = true;
                probe.withReasoningNone = true;
                probe.error = null;
            } catch (inner) {
                probe.reasoningError = inner.message;
            }
        }
        result.probes.push(probe);
        console.error(`${model} ok=${probe.ok} reasoningNone=${probe.withReasoningNone} ${probe.error || ""}`);
    }
    const outPath = process.argv[2];
    const text = JSON.stringify(result, null, 2);
    if (outPath) fs.writeFileSync(outPath, text);
    console.log(text);
}

main().catch((err) => {
    console.error(err);
    process.exit(1);
});
