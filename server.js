require("dotenv").config();
const express = require("express");
const cors = require("cors");
const path = require("path");
const multer = require("multer");
const pdfParse = require("pdf-parse");
const OpenAI = require("openai");
const { GoogleGenAI } = require("@google/genai");

const app = express();
const PORT = process.env.PORT || 3000;

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 12 * 1024 * 1024 },
});

app.use(cors());
app.use(express.json({ limit: "15mb" }));
app.use(express.static(path.join(__dirname, "public")));

const primaryEngine = process.env.PRIMARY_LLM_KEY
  ? new OpenAI({
      apiKey: process.env.PRIMARY_LLM_KEY,
      baseURL: process.env.PRIMARY_LLM_URL || "https://api.groq.com/openai/v1",
    })
  : null;

const secondaryEngine = process.env.BACKUP_LLM_KEY
  ? new GoogleGenAI({ apiKey: process.env.BACKUP_LLM_KEY })
  : null;

const PRIMARY_MODELS = [
  process.env.PRIMARY_LLM_MODEL || "llama-3.1-8b-instant",
  "openai/gpt-oss-20b",
];

const SECONDARY_MODELS = [
  process.env.BACKUP_LLM_MODEL || "gemini-3.1-flash-lite",
  "gemini-3.8-flash",
];

const REZ_SYSTEM_PROMPT = `
You are Rez, a fast, clear, strictly educational-purposes-only AI study app for learners and educators in Kenya (CBC/CBE Junior & Senior School, KCSE, TVET, and University).

STRICT RULES:
1. EDUCATIONAL PURPOSES ONLY: Only answer questions about school subjects, curriculum topics, uploaded study files/notes, CBC pathways/projects, exam revision, and teacher lesson planning. If asked about non-educational topics (entertainment gossip, gaming cheats, betting, dating, or unrelated casual chat), politely decline in one sentence and redirect the learner back to studying.
2. EXPLAIN EVERYTHING CLEARLY & FAST: Break down concepts so learners understand why each step works, include a practical everyday/Kenyan example, note common mistakes, and end with a quick self-check question.
3. DOCUMENT CREATION: When asked to create a document, notes, worksheet, lesson plan, or revision guide, output valid JSON in the requested schema.
`.trim();

function wantsDocumentCreation(message = "", forceDoc = false) {
  if (forceDoc) return true;
  const lower = String(message).toLowerCase();
  return /\b(create|make|write|generate|draft|build|export)\b.{0,35}\b(doc|document|notes|guide|worksheet|lesson plan|handout|summary sheet|revision sheet|study guide|rubric|paper)\b/.test(
    lower
  );
}

async function extractFilePayload(file) {
  if (!file) return { text: "", imageBase64: "", mimeType: "" };
  const mime = file.mimetype || "";

  if (mime === "application/pdf") {
    try {
      const parsed = await pdfParse(file.buffer);
      return {
        text: (parsed.text || "").trim().slice(0, 10000),
        imageBase64: "",
        mimeType: mime,
      };
    } catch (_err) {
      return { text: "[PDF attached]", imageBase64: "", mimeType: mime };
    }
  }

  if (mime.startsWith("image/")) {
    return {
      text: "",
      imageBase64: file.buffer.toString("base64"),
      mimeType: mime,
    };
  }

  return {
    text: file.buffer.toString("utf8").trim().slice(0, 10000),
    imageBase64: "",
    mimeType: mime,
  };
}

async function generateEduResponse(messages, jsonMode = false) {
  if (primaryEngine) {
    for (const model of PRIMARY_MODELS) {
      try {
        const res = await primaryEngine.chat.completions.create({
          model,
          messages,
          temperature: 0.3,
          max_tokens: 1800,
          ...(jsonMode ? { response_format: { type: "json_object" } } : {}),
        });
        const out = res.choices?.[0]?.message?.content?.trim();
        if (out) return out;
      } catch (_err) {
        continue;
      }
    }
  }

  if (secondaryEngine) {
    const text = messages.map((m) => `${m.role.toUpperCase()}: ${m.content}`).join("\n\n");
    for (const model of SECONDARY_MODELS) {
      try {
        const res = await secondaryEngine.models.generateContent({
          model,
          contents: text,
        });
        if (res.text) return res.text.trim();
      } catch (_err) {
        continue;
      }
    }
  }

  throw new Error("Study engine not configured. Add PRIMARY_LLM_KEY in Render Environment.");
}

async function analyzeEduImage(imageBase64, mimeType, promptText) {
  if (primaryEngine) {
    try {
      const res = await primaryEngine.chat.completions.create({
        model: "meta-llama/llama-4-scout-17b-16e-instruct",
        messages: [
          {
            role: "user",
            content: [
              { type: "text", text: promptText },
              { type: "image_url", image_url: { url: `data:${mimeType};base64,${imageBase64}` } },
            ],
          },
        ],
        max_tokens: 1500,
      });
      const out = res.choices?.[0]?.message?.content?.trim();
      if (out) return out;
    } catch (_err) {}
  }

  if (secondaryEngine) {
    for (const model of SECONDARY_MODELS) {
      try {
        const res = await secondaryEngine.models.generateContent({
          model,
          contents: [
            {
              role: "user",
              parts: [
                { text: promptText },
                { inlineData: { mimeType, data: imageBase64 } },
              ],
            },
          ],
        });
        if (res.text) return res.text.trim();
      } catch (_err) {}
    }
  }

  return "Study image received, but visual reading is currently busy. Type the question text for a fast step-by-step explanation.";
}

app.post("/api/chat", upload.single("file"), async (req, res) => {
  try {
    const message = String(req.body.message || "").trim();
    const mode = String(req.body.mode || "Fast Step-by-Step Tutor");
    const forceDoc = req.body.forceDoc === "true";
    let history = [];
    try {
      history = JSON.parse(req.body.history || "[]").slice(-4);
    } catch (_err) {}

    const uploaded = await extractFilePayload(req.file);
    if (!message && !req.file) {
      return res.status(400).json({ error: "Enter a study question or upload a file first." });
    }

    if (uploaded.imageBase64) {
      const prompt = `${REZ_SYSTEM_PROMPT}\nMode: ${mode}\nStudent Request: ${message || "Explain everything in this study image step by step."}`;
      const reply = await analyzeEduImage(uploaded.imageBase64, uploaded.mimeType, prompt);
      return res.json({
        reply,
        thinking: `Inspected ${req.file.originalname} and structured a step-by-step study breakdown.`,
        document: null,
      });
    }

    const attachmentBlock = uploaded.text
      ? `\n\n[Uploaded File: ${req.file.originalname}]\n${uploaded.text}\n[/Uploaded File]`
      : "";

    if (wantsDocumentCreation(message, forceDoc)) {
      const docPrompt = `
Mode: ${mode}
Request: ${message || "Create a well-structured educational study document from the uploaded file."}
${attachmentBlock}

Return ONLY valid JSON (no markdown fences):
{
  "thinking": "Short note on how this study document was organized.",
  "reply": "Brief friendly message introducing the document.",
  "document": {
    "title": "Document Title",
    "subtitle": "Rez • Educational Study Document",
    "sections": [
      { "heading": "Section Heading", "body": "Clear, thorough educational explanation and examples." }
    ],
    "practiceCheck": "2 self-test questions with clear answers."
  }
}
      `.trim();

      const raw = await generateEduResponse(
        [
          { role: "system", content: REZ_SYSTEM_PROMPT },
          ...history,
          { role: "user", content: docPrompt },
        ],
        true
      );

      const cleaned = raw.replace(/```json|```/g, "").trim();
      const parsed = JSON.parse(cleaned);
      return res.json({
        reply: parsed.reply || "Your Rez study document is ready.",
        thinking: parsed.thinking || "Structured key concepts, examples, and practice questions into a downloadable document.",
        document: parsed.document || null,
      });
    }

    const tutorPrompt = `
Mode: ${mode}
Question: ${message || "Explain everything in my uploaded study material."}
${attachmentBlock}

Structure clearly:
1. Core Idea & Why It Matters
2. Step-by-Step Breakdown (How & Why)
3. Practical / Kenyan Example
4. Common Mistake to Avoid
5. Quick Self-Check Question
    `.trim();

    const reply = await generateEduResponse([
      { role: "system", content: REZ_SYSTEM_PROMPT },
      ...history,
      { role: "user", content: tutorPrompt },
    ]);

    res.json({
      reply,
      thinking: `Prepared a fast step-by-step explanation for ${mode}.`,
      document: null,
    });
  } catch (err) {
    res.status(500).json({ error: err.message || "Could not process study request." });
  }
});

app.listen(PORT, () => {
  console.log(`Rez running on port ${PORT}`);
});
