#!/usr/bin/env node
/**
 * Explicit-model OpenAI Responses caller for experiment v4.
 * Does not change pretty-crm-api production model maps.
 */
const fs = require("fs");
const path = require("path");
const readline = require("readline");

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

const { getApiKey } = require(path.join(CRM_ROOT, "lib", "openai"));
const { extractText } = require(path.join(CRM_ROOT, "lib", "mcp-search", "productSearch", "utils", "openaiUtils"));
const OpenAI = require(path.join(CRM_ROOT, "node_modules", "openai")).default;

function normalizePrompt(prompt) {
    if (!Array.isArray(prompt)) {
        return [{ type: "message", role: "user", content: String(prompt) }];
    }
    return prompt.map((m) => ({
        type: "message",
        role: m.role || "user",
        content: typeof m.content === "string" ? m.content : m.content,
    }));
}

async function runJob(openai, job) {
    const started = Date.now();
    const request = {
        model: job.model,
        input: normalizePrompt(job.prompt),
        max_output_tokens: job.maxOutputTokens || 8096,
    };
    if (job.reasoningEffort) {
        request.reasoning = { effort: job.reasoningEffort };
    }
    if (job.jsonSchema && Object.keys(job.jsonSchema).length) {
        request.text = {
            format: {
                type: "json_schema",
                name: "response",
                schema: job.jsonSchema,
            },
        };
    }
    function isRetryable(message) {
        return /(?:\b500\b|\b429\b|server had an error|rate limit|timeout|temporarily)/i.test(message || "");
    }
    async function once(payload) {
        return openai.responses.create(payload);
    }
    async function withRetry(payload) {
        let lastError;
        for (let attempt = 0; attempt < 4; attempt += 1) {
            try {
                return await once(payload);
            } catch (error) {
                lastError = error;
                const message = error && error.message ? String(error.message) : "";
                if (!job.reasoningEffort && /reasoning/i.test(message) && attempt === 0) {
                    payload.reasoning = { effort: "none" };
                    continue;
                }
                if (!isRetryable(message) || attempt === 3) throw error;
                const waitMs = 2000 * (attempt + 1);
                console.error(`  retry ${attempt + 1} in ${waitMs}ms: ${message.slice(0, 180)}`);
                await new Promise((resolve) => setTimeout(resolve, waitMs));
            }
        }
        throw lastError;
    }
    try {
        const response = await withRetry(request);
        const text = extractText(response.output);
        let parsed = null;
        try {
            parsed = text ? JSON.parse(text) : null;
        } catch {
            parsed = null;
        }
        return {
            id: job.id,
            model: job.model,
            responseModel: response.model || job.model,
            elapsedMs: Date.now() - started,
            error: null,
            parsed,
            text: text || "",
            usage: response.usage || null,
        };
    } catch (error) {
        return {
            id: job.id,
            model: job.model,
            responseModel: null,
            elapsedMs: Date.now() - started,
            error: error.message,
            parsed: null,
            text: "",
            usage: null,
        };
    }
}

async function main() {
    const jobsPath = process.argv[2];
    const outPath = process.argv[3];
    if (!jobsPath || !outPath) {
        console.error("usage: node crm_vision_ab.js jobs.jsonl out.jsonl");
        process.exit(2);
    }
    const apiKey = getApiKey();
    if (!apiKey) {
        console.error("OpenAI API key not configured");
        process.exit(1);
    }
    const openai = new OpenAI({ apiKey });
    const out = fs.createWriteStream(outPath, { encoding: "utf8" });
    const rl = readline.createInterface({
        input: fs.createReadStream(jobsPath, { encoding: "utf8" }),
        crlfDelay: Infinity,
    });
    for await (const line of rl) {
        if (!line.trim()) continue;
        const job = JSON.parse(line);
        console.error(`job ${job.id} model=${job.model}`);
        const result = await runJob(openai, job);
        out.write(`${JSON.stringify(result)}\n`);
        if (result.error) console.error(`  error ${result.error}`);
        else console.error(`  ${result.elapsedMs}ms`);
    }
    out.end();
}

main().catch((err) => {
    console.error(err);
    process.exit(1);
});
