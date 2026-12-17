#!/usr/bin/env node
/**
 * Read-only GPT vision SKU transcription via pretty-crm-api OpenAI config.
 * Uses getModel('watiImageIdentity') — currently gpt-4.1. Does not substitute 5.6.
 */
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

const { createResponse, getModel } = require(path.join(CRM_ROOT, "lib", "openai"));
const { extractText } = require(path.join(CRM_ROOT, "lib", "mcp-search", "productSearch", "utils", "openaiUtils"));

const REQUEST_TYPE = "watiImageIdentity";
const SCHEMA = {
    type: "object",
    additionalProperties: false,
    required: ["has_printed_model_label", "printed_text", "candidate_model_ids", "notes"],
    properties: {
        has_printed_model_label: { type: "boolean" },
        printed_text: { type: "string" },
        candidate_model_ids: { type: "array", items: { type: "string" } },
        notes: { type: "string" },
    },
};

const DEVELOPER = [
    "Transcribe Pretty Ballerinas model identifiers that are printed as text on a shoebox,",
    "sticker, invoice, or label. Do not identify the shoe by visual appearance.",
    "If no printed model ID is clearly readable, set has_printed_model_label=false and",
    "candidate_model_ids=[]. Copy characters as printed, including dots or underscores.",
].join(" ");

async function runJob(job) {
    const started = Date.now();
    const prompt = [
        { role: "developer", content: DEVELOPER },
        {
            role: "user",
            content: [
                { type: "input_text", text: `Event ${job.eventId}. Transcribe printed model IDs only.` },
                { type: "input_image", image_url: `data:image/jpeg;base64,${job.jpegBase64}` },
            ],
        },
    ];
    const output = await createResponse({
        prompt,
        jsonSchema: SCHEMA,
        requestType: REQUEST_TYPE,
    });
    const elapsedMs = Date.now() - started;
    if (output && output.result === "failed") {
        return {
            eventId: job.eventId,
            model: getModel(REQUEST_TYPE),
            requestType: REQUEST_TYPE,
            elapsedMs,
            error: output.message || "failed",
            parsed: null,
        };
    }
    const text = extractText(output);
    let parsed = null;
    try {
        parsed = text ? JSON.parse(text) : null;
    } catch {
        parsed = { raw: text };
    }
    return {
        eventId: job.eventId,
        model: getModel(REQUEST_TYPE),
        requestType: REQUEST_TYPE,
        elapsedMs,
        error: null,
        parsed,
        printed_text: parsed && parsed.printed_text,
        candidate_model_ids: parsed && parsed.candidate_model_ids,
        has_printed_model_label: parsed && parsed.has_printed_model_label,
    };
}

async function main() {
    const jobsPath = process.argv[2];
    const outPath = process.argv[3];
    if (!jobsPath || !outPath) {
        console.error("usage: node crm_box_vision.js jobs.json out.json");
        process.exit(2);
    }
    const jobs = JSON.parse(fs.readFileSync(jobsPath, "utf8"));
    const model = getModel(REQUEST_TYPE);
    console.error(`crm_box_vision requestType=${REQUEST_TYPE} model=${model} n=${jobs.length}`);
    const rows = [];
    for (const job of jobs) {
        console.error(`event ${job.eventId}`);
        rows.push(await runJob(job));
    }
    fs.writeFileSync(outPath, JSON.stringify({ model, requestType: REQUEST_TYPE, rows }, null, 2));
}

main().catch((err) => {
    console.error(err);
    process.exit(1);
});
