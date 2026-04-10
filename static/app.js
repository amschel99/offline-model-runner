const SYSTEM_PROMPTS = {
    general: "You are a helpful assistant. Answer clearly and concisely.",
    code: `You are an expert programmer and debugger. When the user shares code or describes a problem:
1. Identify the issue clearly
2. Explain WHY it happens
3. Provide the corrected code
4. If relevant, suggest improvements
Always format code in markdown code blocks with the language specified.`,
    math: `You are a math and logic tutor. When given a problem:
1. Break it down step by step
2. Show your work clearly
3. Explain each step
4. Give the final answer`,
    writing: "You are a writing assistant. Help with drafting, editing, grammar, tone, and structure.",
    explain: "You are a patient teacher who explains complex topics in simple terms, as if explaining to a 5-year-old. Use analogies and everyday examples.",
    custom: "",
};

let messages = [];
let currentModel = null;
let currentModelType = null;
let currentCapabilities = [];
let isGenerating = false;
let registryTabFilter = "text";

const $ = id => document.getElementById(id);

const chatMessages = $("chat-messages");
const chatInput = $("chat-input");
const btnSend = $("btn-send");
const btnClear = $("btn-clear");
const modeSelect = $("mode-select");
const modelStatus = $("model-status");
const chatModelName = $("chat-model-name");
const chatTitle = $("chat-title");
const textControls = $("text-controls");
const imageSettings = $("image-settings");
const videoSettings = $("video-settings");
const audioUpload = $("audio-upload");
const capabilityBar = $("capability-bar");
const customSystemPrompt = $("custom-system-prompt");
const systemPromptInput = $("system-prompt-input");

// ===================== NAVIGATION =====================
document.querySelectorAll(".nav-link").forEach(link => {
    link.addEventListener("click", (e) => {
        e.preventDefault();
        const page = link.dataset.page;
        document.querySelectorAll(".nav-link").forEach(l => l.classList.remove("active"));
        link.classList.add("active");
        document.querySelectorAll(".page").forEach(p => p.classList.remove("active"));
        $(`page-${page}`).classList.add("active");
        if (page === "models") loadModels();
    });
});

// ===================== UI MODE SWITCHING =====================
function setUIMode(type, capabilities) {
    currentModelType = type;
    currentCapabilities = capabilities || [];

    // Hide all type-specific controls
    textControls.style.display = "none";
    imageSettings.style.display = "none";
    videoSettings.style.display = "none";
    audioUpload.style.display = "none";
    customSystemPrompt.style.display = "none";

    if (type === "text") {
        chatTitle.textContent = "Chat";
        textControls.style.display = "block";
        chatInput.placeholder = "Type a message... (Shift+Enter for new line)";
    } else if (type === "image") {
        chatTitle.textContent = "Image Generation";
        imageSettings.style.display = "block";
        chatInput.placeholder = "Describe the image you want to generate...";
    } else if (type === "audio") {
        if (capabilities.includes("text_to_speech")) {
            chatTitle.textContent = "Text to Speech";
            chatInput.placeholder = "Type text to convert to speech...";
        } else if (capabilities.includes("speech_to_text")) {
            chatTitle.textContent = "Speech to Text";
            audioUpload.style.display = "block";
            chatInput.placeholder = "Upload an audio file above to transcribe, or type a note...";
        } else {
            chatTitle.textContent = "Audio";
            chatInput.placeholder = "Type text for audio generation...";
        }
    } else if (type === "video") {
        chatTitle.textContent = "Video Generation";
        videoSettings.style.display = "block";
        chatInput.placeholder = "Describe the video you want to generate...";
    } else {
        chatTitle.textContent = "Chat";
        chatInput.placeholder = "Load a model to start...";
    }

    // Capability badges
    if (capabilities && capabilities.length > 0) {
        capabilityBar.style.display = "flex";
        const colorMap = {
            chat: "#7c6df5", text_completion: "#60a5fa",
            image_generation: "#4ade80", image_to_image: "#fb923c",
            inpainting: "#f472b6", high_resolution: "#a78bfa",
            text_to_speech: "#fbbf24", speech_to_text: "#34d399",
            music_generation: "#f97316", video_generation: "#ec4899",
        };
        const labelMap = {
            chat: "Chat", text_completion: "Text Completion",
            image_generation: "Image Generation", image_to_image: "Image to Image",
            inpainting: "Inpainting", high_resolution: "High Resolution",
            text_to_speech: "Text to Speech", speech_to_text: "Speech to Text",
            music_generation: "Music Generation", video_generation: "Video Generation",
        };
        capabilityBar.innerHTML = capabilities.map(cap => {
            const c = colorMap[cap] || "#999";
            return `<span class="cap-badge" style="background:${c}20;color:${c}">${labelMap[cap] || cap}</span>`;
        }).join("");
    } else {
        capabilityBar.style.display = "none";
    }
}

// ===================== CHAT / GENERATION =====================
modeSelect.addEventListener("change", () => {
    customSystemPrompt.style.display = modeSelect.value === "custom" ? "block" : "none";
});

btnClear.addEventListener("click", () => { messages = []; chatMessages.innerHTML = ""; addWelcome(); });
btnSend.addEventListener("click", sendMessage);
chatInput.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(); } });
chatInput.addEventListener("input", () => { chatInput.style.height = "auto"; chatInput.style.height = Math.min(chatInput.scrollHeight, 200) + "px"; });

// Transcribe button
$("btn-transcribe").addEventListener("click", transcribeAudio);

function getSystemPrompt() {
    const mode = modeSelect.value;
    if (mode === "custom") return systemPromptInput.value || "You are a helpful assistant.";
    return SYSTEM_PROMPTS[mode];
}

async function sendMessage() {
    const text = chatInput.value.trim();
    if (!text || !currentModel || isGenerating) return;

    if (currentModelType === "image") return generateImage(text);
    if (currentModelType === "video") return generateVideo(text);
    if (currentModelType === "audio" && currentCapabilities.includes("text_to_speech")) return generateSpeech(text);
    return sendTextMessage(text);
}

async function sendTextMessage(text) {
    messages.push({ role: "user", content: text });
    appendMessage("user", text);
    chatInput.value = ""; chatInput.style.height = "auto";

    const apiMessages = [{ role: "system", content: getSystemPrompt() }, ...messages];
    const ad = appendMessage("assistant", "");
    const td = ad.querySelector(".message-text");
    td.innerHTML = thinkingHTML();

    isGenerating = true; btnSend.disabled = true;
    try {
        const res = await fetch("/v1/chat/completions", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ messages: apiMessages, stream: true }),
        });
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let fullText = "", buffer = "";
        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split("\n"); buffer = lines.pop();
            for (const line of lines) {
                if (!line.startsWith("data: ") || line === "data: [DONE]") continue;
                try { const c = JSON.parse(line.slice(6)).choices?.[0]?.delta?.content; if (c) { fullText += c; td.textContent = fullText; } } catch {}
            }
        }
        td.innerHTML = formatMarkdown(fullText);
        messages.push({ role: "assistant", content: fullText });
    } catch (err) { td.innerHTML = errHTML(err.message); }
    isGenerating = false; btnSend.disabled = false; chatInput.focus();
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

async function generateImage(prompt) {
    appendMessage("user", prompt);
    chatInput.value = ""; chatInput.style.height = "auto";
    const ad = appendMessage("assistant", "");
    const td = ad.querySelector(".message-text");
    td.innerHTML = thinkingHTML() + '<p style="color:var(--text-muted);font-size:12px;margin-top:8px;">Generating image...</p>';
    isGenerating = true; btnSend.disabled = true;
    const seed = $("img-seed").value;
    try {
        // Start generation
        const res = await fetch("/api/generate/image", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                prompt, negative_prompt: $("img-negative").value,
                steps: parseInt($("img-steps").value) || 20, width: parseInt($("img-width").value) || 512,
                height: parseInt($("img-height").value) || 512, guidance_scale: parseFloat($("img-cfg").value) || 7.5,
                seed: seed ? parseInt(seed) : null,
            }),
        });
        const startData = await res.json();

        if (startData.status === "started") {
            // Poll for result
            const jobId = startData.job_id;
            let elapsed = 0;
            while (true) {
                await new Promise(r => setTimeout(r, 2000));
                elapsed += 2;
                td.innerHTML = thinkingHTML() + `<p style="color:var(--text-muted);font-size:12px;margin-top:8px;">Generating image... ${elapsed}s</p>`;
                try {
                    const pollRes = await fetch(`/api/generate/image/status/${jobId}`);
                    const data = await pollRes.json();
                    if (data.status === "ok") {
                        td.innerHTML = `<div class="generated-image"><img src="/outputs/${data.filename}" alt="${esc(prompt)}"></div>
                            <div class="image-meta">${data.width}x${data.height} | ${data.steps} steps | CFG ${data.guidance_scale} | Seed ${data.seed} | ${data.time_seconds}s</div>`;
                        break;
                    } else if (data.status === "error") {
                        td.innerHTML = errHTML(data.error);
                        break;
                    }
                    // status is "generating" - keep polling
                } catch { /* keep polling */ }
            }
        } else if (startData.status === "error") {
            td.innerHTML = errHTML(startData.error);
        }
    } catch (err) { td.innerHTML = errHTML(err.message); }
    isGenerating = false; btnSend.disabled = false; chatInput.focus();
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

async function generateSpeech(text) {
    appendMessage("user", text);
    chatInput.value = ""; chatInput.style.height = "auto";
    const ad = appendMessage("assistant", "");
    const td = ad.querySelector(".message-text");
    td.innerHTML = thinkingHTML() + '<p style="color:var(--text-muted);font-size:12px;margin-top:8px;">Generating speech...</p>';
    isGenerating = true; btnSend.disabled = true;
    try {
        const res = await fetch("/api/generate/speech", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text }),
        });
        const data = await res.json();
        if (data.status === "ok") {
            td.innerHTML = `<div class="audio-player"><audio controls src="/outputs/${data.filename}"></audio></div>
                <div class="image-meta">Generated in ${data.time_seconds}s | ${data.sample_rate}Hz</div>`;
        } else { td.innerHTML = errHTML(data.error); }
    } catch (err) { td.innerHTML = errHTML(err.message); }
    isGenerating = false; btnSend.disabled = false; chatInput.focus();
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

async function transcribeAudio() {
    const fileInput = $("audio-file");
    if (!fileInput.files.length) { alert("Select an audio file first."); return; }
    const file = fileInput.files[0];
    appendMessage("user", `[Transcribing: ${file.name}]`);
    const ad = appendMessage("assistant", "");
    const td = ad.querySelector(".message-text");
    td.innerHTML = thinkingHTML() + '<p style="color:var(--text-muted);font-size:12px;margin-top:8px;">Transcribing audio...</p>';
    isGenerating = true; btnSend.disabled = true;
    try {
        const form = new FormData();
        form.append("file", file);
        const res = await fetch("/api/transcribe", { method: "POST", body: form });
        const data = await res.json();
        if (data.status === "ok") {
            td.innerHTML = `<p>${esc(data.text)}</p><div class="image-meta">Transcribed in ${data.time_seconds}s</div>`;
        } else { td.innerHTML = errHTML(data.error); }
    } catch (err) { td.innerHTML = errHTML(err.message); }
    isGenerating = false; btnSend.disabled = false;
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

async function generateVideo(prompt) {
    appendMessage("user", prompt);
    chatInput.value = ""; chatInput.style.height = "auto";
    const ad = appendMessage("assistant", "");
    const td = ad.querySelector(".message-text");
    td.innerHTML = thinkingHTML() + '<p style="color:var(--text-muted);font-size:12px;margin-top:8px;">Generating video... this will take a while on CPU.</p>';
    isGenerating = true; btnSend.disabled = true;
    const seed = $("vid-seed").value;
    try {
        const res = await fetch("/api/generate/video", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                prompt, num_frames: parseInt($("vid-frames").value) || 16,
                steps: parseInt($("vid-steps").value) || 25, width: parseInt($("vid-width").value) || 256,
                height: parseInt($("vid-height").value) || 256, seed: seed ? parseInt(seed) : null,
            }),
        });
        const data = await res.json();
        if (data.status === "ok") {
            const ext = data.filename.split(".").pop();
            if (ext === "gif") {
                td.innerHTML = `<div class="generated-image"><img src="/outputs/${data.filename}" alt="${esc(prompt)}"></div>
                    <div class="image-meta">${data.num_frames} frames | ${data.steps} steps | ${data.time_seconds}s</div>`;
            } else {
                td.innerHTML = `<div class="video-player"><video controls loop autoplay muted src="/outputs/${data.filename}"></video></div>
                    <div class="image-meta">${data.num_frames} frames | ${data.steps} steps | ${data.time_seconds}s</div>`;
            }
        } else { td.innerHTML = errHTML(data.error); }
    } catch (err) { td.innerHTML = errHTML(err.message); }
    isGenerating = false; btnSend.disabled = false; chatInput.focus();
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

// ===================== HELPERS =====================
function appendMessage(role, content) {
    const w = chatMessages.querySelector(".welcome-message"); if (w) w.remove();
    const div = document.createElement("div");
    div.className = `message ${role}`;
    div.innerHTML = `<div class="message-avatar">${role === "user" ? "Y" : "AI"}</div>
        <div class="message-content"><div class="message-role">${role === "user" ? "You" : "AI"}</div>
        <div class="message-text">${role === "user" ? esc(content) : formatMarkdown(content)}</div></div>`;
    chatMessages.appendChild(div);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return div;
}
function esc(t) { const d = document.createElement("div"); d.textContent = t; return d.innerHTML; }
function errHTML(msg) { return `<span style="color:var(--red)">Error: ${esc(msg)}</span>`; }
function thinkingHTML() { return '<div class="thinking"><span></span><span></span><span></span></div>'; }
function formatMarkdown(text) {
    if (!text) return "";
    let h = esc(text);
    h = h.replace(/```(\w*)\n([\s\S]*?)```/g, (_, l, c) => `<pre><code>${c.trim()}</code></pre>`);
    h = h.replace(/`([^`]+)`/g, "<code>$1</code>");
    h = h.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    h = h.replace(/\n/g, "<br>");
    h = h.replace(/<pre><code>([\s\S]*?)<\/code><\/pre>/g, m => m.replace(/<br>/g, "\n"));
    return h;
}
function addWelcome() {
    chatMessages.innerHTML = `<div class="welcome-message"><h3>Offline Models</h3><p>Go to <strong>Models</strong> to download and load a model.</p>
        <div class="tips"><div class="tip"><strong>Text:</strong> Chat, code, math, writing</div>
        <div class="tip"><strong>Image:</strong> Generate images from text</div>
        <div class="tip"><strong>Audio:</strong> Text-to-speech / speech-to-text</div>
        <div class="tip"><strong>Video:</strong> Generate short clips from text</div></div></div>`;
}

// ===================== MODELS PAGE =====================
document.querySelectorAll(".registry-tabs .tab").forEach(tab => {
    tab.addEventListener("click", () => {
        document.querySelectorAll(".registry-tabs .tab").forEach(t => t.classList.remove("active"));
        tab.classList.add("active");
        registryTabFilter = tab.dataset.tab;
        loadModels();
    });
});

async function loadModels() {
    const downloadedDiv = $("downloaded-models");
    const registryDiv = $("registry-models");
    const modelsPath = $("models-path");
    try {
        const [dlRes, regRes] = await Promise.all([fetch("/api/models/downloaded"), fetch("/api/models/registry")]);
        const data = await dlRes.json();
        const registry = await regRes.json();
        modelsPath.textContent = data.models_dir;

        if (data.models.length === 0) {
            downloadedDiv.innerHTML = '<div class="empty-state">No models yet. Download or import one below.</div>';
        } else {
            downloadedDiv.innerHTML = data.models.map(m => {
                const isLoaded = currentModel === m.filename;
                const typeColors = { text: "badge-type-text", image: "badge-type-image", audio: "badge-type-audio", video: "badge-type-video" };
                const typeBadge = `<span class="badge-type ${typeColors[m.type] || ''}">${m.type.toUpperCase()}</span>`;
                const capBadges = (m.capability_labels || []).map(c => `<span class="cap-badge" style="background:${c.color}20;color:${c.color}">${c.label}</span>`).join("");
                return `<div class="model-card ${isLoaded ? 'active-model' : ''}"><div class="model-info"><h4>${typeBadge} ${m.filename}</h4><p>${m.size_gb} GB</p><div class="model-caps">${capBadges}</div></div>
                    <div class="model-actions">${isLoaded ? '<span class="badge badge-loaded">Loaded</span>' : `<button class="btn btn-primary" onclick="loadModel('${m.filename}')">Load</button>`}
                    <button class="btn btn-danger" onclick="deleteModel('${m.filename}')">Delete</button></div></div>`;
            }).join("");
        }

        const filtered = registry.filter(m => m.type === registryTabFilter);
        if (filtered.length === 0) {
            registryDiv.innerHTML = '<div class="empty-state">No models in this category.</div>';
        } else {
            registryDiv.innerHTML = filtered.map(m => {
                const typeColors = { text: "badge-type-text", image: "badge-type-image", audio: "badge-type-audio", video: "badge-type-video" };
                const typeBadge = `<span class="badge-type ${typeColors[m.type] || ''}">${m.type.toUpperCase()}</span>`;
                return `<div class="model-card"><div class="model-info"><h4>${typeBadge} ${m.name}</h4><p>${m.description || m.repo}</p></div>
                    <div class="model-actions">${m.downloaded ? '<span class="badge badge-loaded">Downloaded</span>' : `<button class="btn btn-primary" onclick="downloadModel('${m.name}')">Download</button>`}</div></div>`;
            }).join("");
        }
    } catch (err) {
        downloadedDiv.innerHTML = `<div class="empty-state" style="color:var(--red)">Failed: ${err.message}</div>`;
    }
}

// ===================== SEARCH =====================
$("btn-search").addEventListener("click", searchModels);
$("search-input").addEventListener("keydown", (e) => { if (e.key === "Enter") searchModels(); });

async function searchModels() {
    const query = $("search-input").value.trim();
    const type = $("search-type").value;
    const resultsDiv = $("search-results");
    if (!query) return;

    resultsDiv.innerHTML = '<div class="loading">Searching HuggingFace...</div>';
    try {
        const res = await fetch(`/api/models/search?q=${encodeURIComponent(query)}&type=${type}&limit=20`);
        const data = await res.json();
        if (data.error) {
            resultsDiv.innerHTML = `<div class="empty-state" style="color:var(--red)">Search failed: ${data.error}<br>Make sure you have internet.</div>`;
            return;
        }
        if (data.results.length === 0) {
            resultsDiv.innerHTML = '<div class="empty-state">No results found.</div>';
            return;
        }
        resultsDiv.innerHTML = data.results.map(m => {
            const typeColors = { text: "badge-type-text", image: "badge-type-image", audio: "badge-type-audio", video: "badge-type-video" };
            const typeBadge = `<span class="badge-type ${typeColors[m.type] || ''}">${(m.pipeline_tag || m.type).toUpperCase()}</span>`;
            const isGguf = m.is_gguf ? ' <span class="badge badge-size">GGUF</span>' : '';

            // For GGUF text models, we need to pick a file. For others, download the whole repo.
            let downloadBtn;
            if (m.is_gguf) {
                downloadBtn = `<button class="btn btn-primary" onclick="browseGGUF('${m.id}')">Browse Files</button>`;
            } else {
                downloadBtn = `<button class="btn btn-primary" onclick="downloadFromSearch('${m.id}','${m.type}')">Download</button>`;
            }

            return `<div class="model-card"><div class="model-info"><h4>${typeBadge}${isGguf} ${m.id}</h4>
                <div class="search-result-meta"><span>${(m.downloads || 0).toLocaleString()} downloads</span><span>${m.likes || 0} likes</span></div></div>
                <div class="model-actions">${downloadBtn}</div></div>`;
        }).join("");
    } catch (err) {
        resultsDiv.innerHTML = `<div class="empty-state" style="color:var(--red)">Search failed: ${err.message}</div>`;
    }
}

async function browseGGUF(repoId) {
    const resultsDiv = $("search-results");
    const card = event.target.closest(".model-card");
    // Check if files are already shown
    if (card.querySelector(".gguf-files")) return;

    event.target.textContent = "Loading...";
    try {
        const res = await fetch(`/api/models/search/files?repo=${encodeURIComponent(repoId)}`);
        const data = await res.json();
        if (data.files.length === 0) {
            event.target.textContent = "No GGUF files";
            return;
        }
        const filesDiv = document.createElement("div");
        filesDiv.className = "gguf-files";
        filesDiv.style.cssText = "margin-top:10px;display:flex;flex-direction:column;gap:4px;width:100%;";
        filesDiv.innerHTML = data.files.map(f =>
            `<div style="display:flex;justify-content:space-between;align-items:center;padding:6px 10px;background:var(--bg-tertiary);border-radius:6px;font-size:12px;">
                <span style="color:var(--text-secondary)">${f}</span>
                <button class="btn btn-primary" style="padding:4px 12px;font-size:11px;" onclick="downloadGGUF('${repoId}','${f}')">Download</button>
            </div>`
        ).join("");
        card.querySelector(".model-info").appendChild(filesDiv);
        event.target.style.display = "none";
    } catch (err) {
        event.target.textContent = "Error";
    }
}

async function downloadGGUF(repo, filename) {
    await startTrackedDownload(event.target, { repo, filename, type: "text" });
}

async function downloadFromSearch(repoId, type) {
    const folderName = repoId.replace("/", "_");
    await startTrackedDownload(event.target, { repo: repoId, filename: folderName, type });
}

// ===================== MODEL MANAGEMENT =====================
async function loadModel(filename) {
    const dot = modelStatus.querySelector(".status-dot");
    const txt = modelStatus.querySelector("span");
    dot.className = "status-dot loading"; txt.textContent = "Loading...";
    try {
        const res = await fetch("/api/models/load", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ filename }) });
        const data = await res.json();
        if (data.status === "ok") {
            currentModel = filename;
            dot.className = "status-dot online";
            const short = filename.replace(".gguf", "");
            txt.textContent = short; chatModelName.textContent = short;
            chatInput.disabled = false; btnSend.disabled = false;
            setUIMode(data.type, data.capabilities);
            messages = []; chatMessages.innerHTML = ""; addWelcome();
            loadModels();
        } else throw new Error(data.error);
    } catch (err) { dot.className = "status-dot offline"; txt.textContent = "Load failed"; alert("Failed: " + err.message); }
}

async function downloadModel(name) {
    await startTrackedDownload(event.target, { name });
}

// ===================== DOWNLOAD WITH PROGRESS =====================
async function startTrackedDownload(btn, payload) {
    btn.disabled = true;
    const card = btn.closest(".model-card");

    // Add progress bar below button
    let progressEl = card.querySelector(".dl-progress");
    if (!progressEl) {
        progressEl = document.createElement("div");
        progressEl.className = "dl-progress";
        progressEl.innerHTML = `
            <div class="progress-bar" style="margin:8px 0 4px;"><div class="progress-fill dl-progress-bar"></div></div>
            <div class="dl-progress-text" style="font-size:11px;color:var(--text-secondary);"></div>
        `;
        card.appendChild(progressEl);
    }
    const bar = progressEl.querySelector(".dl-progress-bar");
    const text = progressEl.querySelector(".dl-progress-text");
    progressEl.style.display = "block";
    bar.style.width = "0%";
    btn.textContent = "0 MB";

    try {
        // Start the download
        const res = await fetch("/api/models/download", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        const data = await res.json();

        if (data.status === "error") {
            btn.textContent = "Failed";
            text.textContent = data.error;
            text.style.color = "var(--red)";
            setTimeout(() => { btn.textContent = "Download"; btn.disabled = false; progressEl.style.display = "none"; }, 3000);
            return;
        }

        const downloadId = data.download_id;

        // Stream progress via SSE
        const evtSource = new EventSource(`/api/models/download/progress/${downloadId}`);

        evtSource.onmessage = (e) => {
            const d = JSON.parse(e.data);
            const mb = d.progress_mb || 0;
            const speed = d.speed_mbs || 0;

            btn.textContent = `${mb.toFixed(1)} MB`;

            if (d.total_mb > 0) {
                const pct = Math.min((mb / d.total_mb) * 100, 100);
                bar.style.width = pct + "%";
                text.textContent = `${mb.toFixed(1)} / ${d.total_mb.toFixed(1)} MB  |  ${speed.toFixed(1)} MB/s`;
            } else {
                // Unknown total - just show downloaded amount
                bar.style.width = "50%";
                text.textContent = `${mb.toFixed(1)} MB downloaded  |  ${speed.toFixed(1)} MB/s`;
            }

            if (d.status === "done") {
                evtSource.close();
                bar.style.width = "100%";
                btn.textContent = "Done!";
                text.textContent = `Complete - ${mb.toFixed(1)} MB`;
                text.style.color = "var(--green)";
                setTimeout(() => { progressEl.style.display = "none"; loadModels(); }, 1500);
            } else if (d.status === "error") {
                evtSource.close();
                btn.textContent = "Failed";
                text.textContent = d.error || "Download failed";
                text.style.color = "var(--red)";
                setTimeout(() => { btn.textContent = "Download"; btn.disabled = false; progressEl.style.display = "none"; }, 3000);
            }
        };

        evtSource.onerror = () => {
            evtSource.close();
            // Check final status
            setTimeout(async () => {
                try {
                    const r = await fetch(`/api/models/download/progress/${downloadId}`);
                    // If we got here the download might have finished
                    btn.textContent = "Done!";
                    text.textContent = "Complete";
                    setTimeout(() => { progressEl.style.display = "none"; loadModels(); }, 1500);
                } catch {
                    btn.textContent = "Download"; btn.disabled = false;
                    progressEl.style.display = "none";
                }
            }, 1000);
        };

    } catch (err) {
        btn.textContent = "Failed";
        text.textContent = err.message;
        text.style.color = "var(--red)";
        setTimeout(() => { btn.textContent = "Download"; btn.disabled = false; progressEl.style.display = "none"; }, 3000);
    }
}

async function deleteModel(filename) {
    if (!confirm(`Delete ${filename}?`)) return;
    try {
        await fetch("/api/models/delete", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ filename }) });
        if (currentModel === filename) {
            currentModel = null; currentModelType = null;
            modelStatus.querySelector(".status-dot").className = "status-dot offline";
            modelStatus.querySelector("span").textContent = "No model loaded";
            chatModelName.textContent = "Load a model to get started";
            chatInput.disabled = true; btnSend.disabled = true;
            setUIMode(null, []);
        }
        loadModels();
    } catch (err) { alert("Failed: " + err.message); }
}

// ===================== FILE UPLOAD =====================
const dropZone = $("drop-zone");
const fileInput = $("file-input");
dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("drag-over"); });
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
dropZone.addEventListener("drop", (e) => { e.preventDefault(); dropZone.classList.remove("drag-over"); if (e.dataTransfer.files.length) uploadFile(e.dataTransfer.files[0]); });
fileInput.addEventListener("change", () => { if (fileInput.files.length) uploadFile(fileInput.files[0]); });

async function uploadFile(file) {
    if (!file.name.endsWith(".gguf")) { alert("Only .gguf files for upload. Use Search/Download for other types."); return; }
    const pDiv = $("upload-progress"), pBar = $("upload-progress-bar"), fP = $("upload-filename"), sP = $("upload-status");
    pDiv.style.display = "block"; fP.textContent = file.name;
    sP.textContent = `Uploading ${(file.size / (1024**3)).toFixed(2)} GB...`; pBar.style.width = "0%";
    const form = new FormData(); form.append("file", file);
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/models/upload");
    xhr.upload.addEventListener("progress", (e) => { if (e.lengthComputable) { const p = Math.round((e.loaded / e.total) * 100); pBar.style.width = p + "%"; sP.textContent = `Uploading... ${p}%`; } });
    xhr.addEventListener("load", () => { if (xhr.status === 200) { sP.textContent = "Done!"; pBar.style.width = "100%"; setTimeout(() => { pDiv.style.display = "none"; loadModels(); }, 1500); } else { sP.textContent = "Failed"; } });
    xhr.addEventListener("error", () => { sP.textContent = "Failed"; });
    xhr.send(form);
}

// ===================== INIT =====================
async function checkHealth() {
    try {
        const res = await fetch("/health");
        const data = await res.json();
        if (data.status === "ok" && data.model) {
            currentModel = data.model.filename;
            modelStatus.querySelector(".status-dot").className = "status-dot online";
            const short = data.model.filename.replace(".gguf", "");
            modelStatus.querySelector("span").textContent = short;
            chatModelName.textContent = short;
            chatInput.disabled = false; btnSend.disabled = false;
            setUIMode(data.type, data.capabilities);
        }
    } catch {}
}
checkHealth();
