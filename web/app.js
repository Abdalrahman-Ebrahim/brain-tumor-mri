(() => {
    const COMPARISON_URL =
        "https://raw.githubusercontent.com/Abdalrahman-Ebrahim/brain-tumor-mri/main/reports/model_comparison.json";

    const LABELS = { glioma: "Glioma", meningioma: "Meningioma", notumor: "No tumor", pituitary: "Pituitary" };
    const CLASSES = Object.keys(LABELS);
    const MAX_BYTES = 3 * 1024 * 1024;
    const ALLOWED = ["image/png", "image/jpeg"];
    const LOW_CONFIDENCE = 0.7;

    const $ = (id) => document.getElementById(id);
    const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

    const el = {
        input: $("file-input"),
        dropzone: $("dropzone"),
        browse: $("browse-btn"),
        previewWrap: $("preview-wrap"),
        preview: $("preview"),
        fileMeta: $("file-meta"),
        states: {
            empty: $("state-empty"),
            loading: $("state-loading"),
            error: $("state-error"),
            result: $("state-result"),
        },
        errorText: $("error-text"),
        retry: $("retry-btn"),
        label: $("pred-label"),
        confidence: $("pred-confidence"),
        confidenceBar: $("pred-confidence-bar"),
        confNote: $("low-confidence-note"),
        probs: $("prob-list"),
        gradOriginal: $("grad-original"),
        gradOverlay: $("grad-overlay"),
        dlCsv: $("dl-csv"),
        dlPng: $("dl-png"),
    };

    let current = null;
    let comparisonData = null;
    let f1Chart = null;

    function showState(name) {
        Object.entries(el.states).forEach(([key, node]) => node.classList.toggle("hidden", key !== name));
    }

    function showError(message) {
        el.errorText.textContent = message;
        showState("error");
    }

    function validate(file) {
        if (!ALLOWED.includes(file.type)) return "Only PNG and JPEG images are supported.";
        if (file.size > MAX_BYTES) return "The file is larger than 3 MB.";
        return null;
    }

    function readAsDataURL(file) {
        return new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => resolve(reader.result);
            reader.onerror = () => reject(new Error("Could not read the file."));
            reader.readAsDataURL(file);
        });
    }

    async function callSpace(file) {
        const image = await readAsDataURL(file);
        const response = await fetch("/api/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ image, type: file.type }),
        });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) {
            throw new Error(data.detail || "The analysis failed. Please try again.");
        }
        return data;
    }

    async function handleFile(file) {
        const problem = validate(file);
        if (problem) {
            showError(problem);
            return;
        }

        if (current) URL.revokeObjectURL(current.url);
        const url = URL.createObjectURL(file);
        current = { file, url, result: null };

        el.preview.src = url;
        el.previewWrap.classList.remove("hidden");
        el.fileMeta.textContent = `${file.name} · ${(file.size / 1024).toFixed(0)} KB`;
        showState("loading");

        try {
            const data = await callSpace(file);
            current.result = data;
            renderResult(data);
        } catch (err) {
            showError(err.message || "The analysis service is unavailable right now. Please try again.");
        }
    }

    function renderResult(data) {
        const pct = data.confidence * 100;
        el.label.textContent = LABELS[data.prediction] || data.prediction;
        el.confidence.textContent = `${pct.toFixed(1)}%`;
        el.confidenceBar.style.width = `${pct.toFixed(1)}%`;
        el.confNote.classList.toggle("hidden", data.confidence >= LOW_CONFIDENCE);

        el.probs.innerHTML = "";
        CLASSES.map((key) => ({ key, p: data.probabilities[key] || 0 }))
            .sort((a, b) => b.p - a.p)
            .forEach(({ key, p }) => {
                const row = document.createElement("div");
                row.className = "grid grid-cols-[7rem_1fr_3.5rem] items-center gap-4 text-sm";
                row.innerHTML = `
          <span class="text-slate-700">${LABELS[key]}</span>
          <div class="h-2 overflow-hidden rounded-full bg-slate-100">
            <div class="h-full rounded-full bg-brand-700" style="width:${(p * 100).toFixed(1)}%"></div>
          </div>
          <span class="text-right tabular-nums text-slate-600">${(p * 100).toFixed(1)}%</span>`;
                el.probs.appendChild(row);
            });

        el.gradOriginal.src = current.url;
        el.gradOverlay.src = data.gradcam_url;
        el.dlPng.href = data.gradcam_url;
        el.dlPng.download = "gradcam.png";

        const header = ["file", "prediction", "confidence", ...CLASSES.map((k) => `p_${k}`)].join(",");
        const row = [
            current.file.name,
            data.prediction,
            data.confidence.toFixed(4),
            ...CLASSES.map((k) => (data.probabilities[k] || 0).toFixed(4)),
        ].join(",");
        if (el.dlCsv.dataset.url) URL.revokeObjectURL(el.dlCsv.dataset.url);
        const csvUrl = URL.createObjectURL(new Blob([`${header}\n${row}\n`], { type: "text/csv" }));
        el.dlCsv.href = csvUrl;
        el.dlCsv.dataset.url = csvUrl;
        el.dlCsv.download = "prediction.csv";

        showState("result");
    }

    function bindUpload() {
        el.browse.addEventListener("click", (e) => {
            e.stopPropagation();
            el.input.click();
        });
        el.dropzone.addEventListener("click", () => el.input.click());
        el.input.addEventListener("change", () => {
            if (el.input.files[0]) handleFile(el.input.files[0]);
            el.input.value = "";
        });

        ["dragenter", "dragover"].forEach((evt) =>
            el.dropzone.addEventListener(evt, (e) => {
                e.preventDefault();
                el.dropzone.classList.add("dropzone-active");
            })
        );
        ["dragleave", "drop"].forEach((evt) =>
            el.dropzone.addEventListener(evt, (e) => {
                e.preventDefault();
                el.dropzone.classList.remove("dropzone-active");
            })
        );
        el.dropzone.addEventListener("drop", (e) => {
            const file = e.dataTransfer.files[0];
            if (file) handleFile(file);
        });

        el.retry.addEventListener("click", () => el.input.click());
    }

    const pct = (value) => `${(value * 100).toFixed(2)}%`;

    function renderMatrix(container, matrix) {
        const rgb = cssVar("--matrix-rgb");
        const strongText = cssVar("--matrix-strong-text");
        const textColor = cssVar("--text-strong");
        const max = Math.max(...matrix.flat());

        const table = document.createElement("table");
        table.className = "w-full border-separate border-spacing-1 text-center text-sm";

        const head = document.createElement("tr");
        head.innerHTML =
            `<th class="p-2 text-left font-medium text-slate-500">True / Pred</th>` +
            CLASSES.map((c) => `<th class="p-2 font-medium text-slate-500">${LABELS[c]}</th>`).join("");
        table.appendChild(head);

        matrix.forEach((row, i) => {
            const tr = document.createElement("tr");
            tr.innerHTML =
                `<th class="p-2 text-left font-medium text-slate-700">${LABELS[CLASSES[i]]}</th>` +
                row
                    .map((v) => {
                        const alpha = max ? v / max : 0;
                        const color = alpha > 0.55 ? strongText : textColor;
                        return `<td class="rounded-md p-3 tabular-nums"
                        style="background:rgba(${rgb},${alpha.toFixed(2)});color:${color}">${v}</td>`;
                    })
                    .join("");
            table.appendChild(tr);
        });

        container.innerHTML = "";
        container.appendChild(table);
    }

    function buildF1Chart(cnn, resnet) {
        if (f1Chart) f1Chart.destroy();

        const text = cssVar("--chart-text");
        const grid = cssVar("--chart-grid");
        Chart.defaults.color = text;
        Chart.defaults.font.family = "Inter, system-ui, sans-serif";

        f1Chart = new Chart($("f1-chart"), {
            type: "bar",
            data: {
                labels: CLASSES.map((c) => LABELS[c]),
                datasets: [
                    {
                        label: "Baseline CNN",
                        data: CLASSES.map((c) => cnn.per_class[c]["f1-score"]),
                        backgroundColor: cssVar("--chart-cnn"),
                        borderRadius: 4,
                    },
                    {
                        label: "ResNet18",
                        data: CLASSES.map((c) => resnet.per_class[c]["f1-score"]),
                        backgroundColor: cssVar("--chart-resnet"),
                        borderRadius: 4,
                    },
                ],
            },
            options: {
                maintainAspectRatio: false,
                scales: {
                    y: { min: 0, max: 1, grid: { color: grid }, ticks: { color: text } },
                    x: { grid: { display: false }, ticks: { color: text } },
                },
                plugins: { legend: { position: "bottom", labels: { color: text, usePointStyle: true } } },
            },
        });
    }

    function renderComparison(data) {
        const cnn = data.CNN;
        const resnet = data.ResNet18;

        $("cnn-acc").textContent = pct(cnn.accuracy);
        $("resnet-acc").textContent = pct(resnet.accuracy);
        $("acc-gap").textContent = `+${((resnet.accuracy - cnn.accuracy) * 100).toFixed(2)} pts`;

        buildF1Chart(cnn, resnet);
        renderMatrix($("matrix-cnn"), cnn.confusion_matrix);
        renderMatrix($("matrix-resnet"), resnet.confusion_matrix);
    }

    async function loadComparison() {
        const status = $("comparison-status");
        const body = $("comparison-body");
        try {
            const response = await fetch(COMPARISON_URL);
            if (!response.ok) throw new Error("Comparison data is not available yet.");
            comparisonData = await response.json();
            renderComparison(comparisonData);
            status.classList.add("hidden");
            body.classList.remove("hidden");
        } catch (err) {
            status.textContent = err.message;
        }
    }

    window.addEventListener("themechange", () => {
        if (comparisonData) renderComparison(comparisonData);
    });

    document.addEventListener("DOMContentLoaded", () => {
        lucide.createIcons();
        bindUpload();
        loadComparison();
    });
})();