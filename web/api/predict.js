import { Client, handle_file } from "@gradio/client";

const SPACE_URL = "https://abdalrahmanghanam-brain-tumor-mri.hf.space";

const CLASS_KEYS = {
    glioma: "glioma",
    meningioma: "meningioma",
    "no tumor": "notumor",
    notumor: "notumor",
    pituitary: "pituitary",
};

function normalize(name) {
    return CLASS_KEYS[String(name).trim().toLowerCase()];
}

export default async function handler(req, res) {
    if (req.method !== "POST") {
        return res.status(405).json({ detail: "Method not allowed." });
    }

    const token = process.env.HF_TOKEN;
    if (!token) {
        return res.status(500).json({ detail: "Server is not configured." });
    }

    try {
        const { image, type } = req.body || {};
        if (!image || !image.startsWith("data:image/")) {
            return res.status(400).json({ detail: "Invalid image." });
        }

        const buffer = Buffer.from(image.split(",")[1], "base64");
        const blob = new Blob([buffer], { type: type || "image/png" });

        const client = await Client.connect(SPACE_URL, { hf_token: token });
        const result = await client.predict("/predict", [handle_file(blob)]);

        const [, label, gradcam] = result.data;

        const probabilities = { glioma: 0, meningioma: 0, notumor: 0, pituitary: 0 };
        (label?.confidences || []).forEach(({ label: name, confidence }) => {
            const key = normalize(name);
            if (key) probabilities[key] = Number(confidence) || 0;
        });

        const predicted = Object.keys(probabilities).reduce((a, b) =>
            probabilities[a] >= probabilities[b] ? a : b
        );

        const gradcamUrl = gradcam?.url || gradcam;
        const imgResponse = await fetch(gradcamUrl, {
            headers: { Authorization: `Bearer ${token}` },
        });
        const imgType = imgResponse.headers.get("content-type") || "image/png";
        const imgBase64 = Buffer.from(await imgResponse.arrayBuffer()).toString("base64");

        return res.status(200).json({
            prediction: predicted,
            confidence: probabilities[predicted],
            probabilities,
            gradcam_url: `data:${imgType};base64,${imgBase64}`,
        });
    } catch (err) {
        return res.status(503).json({
            detail: err?.message
                ? `The analysis service is unavailable: ${err.message}`
                : "The analysis service is unavailable right now.",
        });
    }
}