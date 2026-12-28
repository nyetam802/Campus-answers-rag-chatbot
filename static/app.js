const statusElement = document.querySelector("#status");
const uploadForm = document.querySelector("#upload-form");
const uploadButton = document.querySelector("#upload-button");
const uploadMessage = document.querySelector("#upload-message");
const chatForm = document.querySelector("#chat-form");
const questionInput = document.querySelector("#question");
const sendButton = document.querySelector("#send-button");
const messages = document.querySelector("#messages");

async function requestJson(url, options) {
  const response = await fetch(url, options);
  const result = await response.json();
  if (!response.ok) {
    throw new Error(result.detail || "The request could not be completed.");
  }
  return result;
}

function showStatus(status) {
  document.querySelector("#document-count").textContent = status.knowledge_base.documents;
  document.querySelector("#chunk-count").textContent = status.knowledge_base.chunks;

  if (!status.ollama_available) {
    statusElement.textContent = status.error || "Ollama is unavailable";
    statusElement.className = "status error";
  } else if (!status.chat_model_installed) {
    statusElement.textContent = `Install chat model: ${status.chat_model}`;
    statusElement.className = "status warning";
  } else if (!status.embedding_model_installed && !status.shared_knowledge_base_enabled) {
    statusElement.textContent = `Install embedding model: ${status.embedding_model}`;
    statusElement.className = "status warning";
  } else {
    const sourceMode = status.shared_knowledge_base_enabled
      ? status.embedding_model_installed
        ? "shared university KB enabled"
        : "shared KB enabled · local uploads need embeddings"
      : "local uploads only";
    statusElement.textContent = `Local AI ready · ${status.chat_model} · ${sourceMode}`;
    statusElement.className = "status ready";
  }
}

async function refreshStatus() {
  try {
    showStatus(await requestJson("/api/status"));
  } catch (error) {
    statusElement.textContent = error.message;
    statusElement.className = "status error";
  }
}

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = document.querySelector("#file-input").files[0];
  if (!file) return;

  uploadButton.disabled = true;
  uploadMessage.textContent = "Reading and indexing your document…";
  uploadMessage.className = "feedback";
  try {
    const body = new FormData();
    body.append("file", file);
    const result = await requestJson("/api/upload", { method: "POST", body });
    uploadMessage.textContent = result.duplicate
      ? `${result.filename} is already in the knowledge base.`
      : `Added ${result.filename} (${result.chunks} searchable sections).`;
    uploadMessage.className = "feedback success";
    uploadForm.reset();
    await refreshStatus();
  } catch (error) {
    uploadMessage.textContent = error.message;
    uploadMessage.className = "feedback error-text";
  } finally {
    uploadButton.disabled = false;
  }
});

function addMessage(role, text, sources = []) {
  const article = document.createElement("article");
  article.className = `message ${role}`;
  const paragraph = document.createElement("p");
  paragraph.textContent = text;
  article.append(paragraph);
  if (sources.length) {
    const sourceList = document.createElement("div");
    sourceList.className = "sources";
    const label = document.createElement("strong");
    label.textContent = "Sources";
    sourceList.append(label);
    sources.forEach((source, index) => {
      const sourceItem = document.createElement(source.source_url ? "a" : "span");
      sourceItem.textContent = `[${index + 1}] ${source.title || source.filename}`;
      if (source.source_url) {
        sourceItem.href = source.source_url;
        sourceItem.target = "_blank";
        sourceItem.rel = "noopener noreferrer";
      }
      if (source.last_verified) {
        sourceItem.textContent += ` · verified ${source.last_verified}`;
      }
      if (source.stale) {
        sourceItem.textContent += " · may be out of date";
      }
      sourceList.append(sourceItem);
    });
    article.append(sourceList);
  }
  messages.append(article);
  messages.scrollTop = messages.scrollHeight;
}

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question) return;

  addMessage("user", question);
  questionInput.value = "";
  sendButton.disabled = true;
  try {
    const result = await requestJson("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    addMessage("assistant", result.answer, result.sources);
  } catch (error) {
    addMessage("assistant", `I couldn't answer that: ${error.message}`);
  } finally {
    sendButton.disabled = false;
    questionInput.focus();
  }
});

refreshStatus();
