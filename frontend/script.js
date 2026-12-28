const API_URL = "http://127.0.0.1:8000/predict";

const fileInput = document.getElementById("fileInput");
const inspectBtn = document.getElementById("inspectBtn");
const message = document.getElementById("message");
const badge = document.getElementById("statusBadge");
const total = document.getElementById("total");
const ms = document.getElementById("ms");
const original = document.getElementById("original");
const annotated = document.getElementById("annotated");
const breakdown = document.getElementById("breakdown");
const results = document.getElementById("results");
const spinner = document.getElementById("spinner");

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  if (!file) return;
  original.src = URL.createObjectURL(file);
  inspectBtn.disabled = false;
});

inspectBtn.addEventListener("click", async () => {
  const formData = new FormData();
  formData.append("file", fileInput.files[0]);

  inspectBtn.disabled = true;
  message.textContent = "Inspecting...";
  spinner.classList.remove("hidden");

  try {
    const response = await fetch(API_URL, { method: "POST", body: formData });
    if (!response.ok) {
      const err = await response.json();
      throw new Error(err.detail || "Request failed");
    }
    const data = await response.json();
    console.log(data);

    annotated.src = data.annotated_image;
    badge.textContent = data.status;
    badge.className = "badge " + data.status.toLowerCase();
    total.textContent = data.total_defects;
    ms.textContent = data.inference_ms;
    message.textContent = "";
    results.classList.remove("hidden");
    results.scrollIntoView({ behavior: "smooth" });
    breakdown.innerHTML = "";
    const entries = Object.entries(data.defect_breakdown);
    if (entries.length === 0) {
      const li = document.createElement("li");
      li.textContent = "No defects found";
      breakdown.appendChild(li);
    } else {
      for (const [name, count] of entries) {
        const li = document.createElement("li");
        li.textContent = name + ": " + count;
        breakdown.appendChild(li);
      }
    }
  } catch (error) {
    message.textContent = "Error: " + error.message;
  } finally {
    inspectBtn.disabled = false;
    spinner.classList.add("hidden");
  }
});