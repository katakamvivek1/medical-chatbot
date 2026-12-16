// Frontend logic: send messages to /api/chat, upload reports to /api/report.
// Build the report upload box and put it under the page header.
function buildReportForm() {
  const reportForm = document.createElement("form");
  reportForm.id = "report-form";
  reportForm.className = "report";

  const label = document.createElement("label");
  label.htmlFor = "report-file";
  label.textContent = "Upload a medical report (PDF, max 5 MB):";

  const fileInput = document.createElement("input");
  fileInput.id = "report-file";
  fileInput.type = "file";
  fileInput.accept = ".pdf,application/pdf";
  fileInput.required = true;

  const uploadBtn = document.createElement("button");
  uploadBtn.id = "upload-btn";
  uploadBtn.type = "submit";
  uploadBtn.textContent = "Upload";

  const status = document.createElement("span");
  status.id = "report-status";
  status.className = "report__status";

  reportForm.append(label, fileInput, uploadBtn, status);
  document.querySelector(".chat__header").after(reportForm);
}
buildReportForm();




const form = document.getElementById("chat-form");
const input = document.getElementById("chat-input");
const button = document.getElementById("send-btn");
const messages = document.getElementById("messages");

const reportForm = document.getElementById("report-form");
const reportFile = document.getElementById("report-file");
const uploadButton = document.getElementById("upload-btn");
const reportStatus = document.getElementById("report-status");

// Text of the uploaded report. It stays in this browser tab only and is
// sent with each question, so the server never has to store it.
let reportText = "";

// Add one message bubble to the chat window.
function addMessage(text, type) {
  const div = document.createElement("div");
  div.className = `msg msg--${type}`;
  div.textContent = text; // textContent (not innerHTML) prevents XSS
  messages.appendChild(div);
  messages.scrollTop = messages.scrollHeight;
}

reportForm.addEventListener("submit", async (event) => {
  event.preventDefault();

  const file = reportFile.files[0];
  if (!file) return;

  const formData = new FormData();
  formData.append("report", file);

  uploadButton.disabled = true;
  reportStatus.textContent = "Reading your report...";

  try {
    const response = await fetch("/api/report", { method: "POST", body: formData });
    const data = await response.json();

    if (!response.ok) {
      reportStatus.textContent = "";
      addMessage(data.error || "Could not read the report.", "error");
    } else {
      reportText = data.report_text;
      reportStatus.textContent = `Using report: ${file.name}`;
      addMessage(`Uploaded report: ${file.name}`, "user");
      addMessage(data.summary, "bot");
      addMessage("You can now ask questions about your report.", "bot");
    }
  } catch (err) {
    reportStatus.textContent = "";
    addMessage("Could not upload the report. Please try again.", "error");
  } finally {
    uploadButton.disabled = false;
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault(); // stop the page from reloading

  const message = input.value.trim();
  if (!message) return;

  addMessage(message, "user");
  input.value = "";
  button.disabled = true;

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, report_text: reportText }),
    });
    const data = await response.json();

    if (!response.ok) {
      addMessage(data.error || "Something went wrong.", "error");
    } else {
      addMessage(data.answer, "bot");
    }
  } catch (err) {
    addMessage("Could not reach the server. Is it running?", "error");
  } finally {
    button.disabled = false;
    input.focus();
  }
});

addMessage(
  "Hi! Ask me a health question (try: What is a fever?), or upload a PDF medical report above.",
  "bot"
);