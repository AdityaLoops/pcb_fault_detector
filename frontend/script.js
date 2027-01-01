const API_URL = "/predict";
const MAX_SIDE = 1600;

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

function shrinkImage(file) {
  return new Promise((resolve) => {
    const img = new Image();
    const url = URL.createObjectURL(file);
    img.onload = () => {
      URL.revokeObjectURL(url);
      const longSide = Math.max(img.naturalWidth, img.naturalHeight);
      if (longSide <= MAX_SIDE && file.size <= 3 * 1024 * 1024) {
        resolve(file);
        return;
      }
      const scale = Math.min(1, MAX_SIDE / longSide);
      const canvas = document.createElement("canvas");
      canvas.width = Math.round(img.naturalWidth * scale);
      canvas.height = Math.round(img.naturalHeight * scale);
      canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
      canvas.toBlob((blob) => resolve(blob || file), "image/jpeg", 0.9);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      resolve(file);
    };
    img.src = url;
  });
}

inspectBtn.addEventListener("click", async () => {
  inspectBtn.disabled = true;
  inspectBtn.textContent = "Inspecting...";
  message.textContent = "";
  spinner.classList.remove("hidden");

  try {
    const body = await shrinkImage(fileInput.files[0]);
    const formData = new FormData();
    formData.append("file", body, "upload.jpg");

    const response = await fetch(API_URL, { method: "POST", body: formData });
    if (!response.ok) {
      let detail = "Request failed (" + response.status + ")";
      try {
        const err = await response.json();
        if (err.detail) {
          detail = typeof err.detail === "string" ? err.detail : JSON.stringify(err.detail);
        }
      } catch (e) {}
      throw new Error(detail);
    }
    const data = await response.json();

    annotated.src = data.annotated_image;
    badge.textContent = data.status;
    badge.className = "badge " + data.status.toLowerCase();
    total.textContent = data.total_defects;
    ms.textContent = data.inference_ms;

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

    results.classList.remove("hidden");
    results.scrollIntoView({ behavior: "smooth" });
  } catch (error) {
    message.textContent = "Error: " + error.message;
  } finally {
    inspectBtn.disabled = false;
    inspectBtn.textContent = "Run inspection";
    spinner.classList.add("hidden");
  }
});