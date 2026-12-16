const input = document.getElementById("image");
const drop = document.getElementById("drop");
const preview = document.getElementById("preview");
const placeholder = document.getElementById("placeholder");
const fileName = document.getElementById("file-name");
const message = document.getElementById("client-message");
const form = document.getElementById("scan-form");
const submit = document.getElementById("submit");
let url = null;
function updatePreview() {
  const file = input.files[0];
  if (!file) return;
  message.textContent = "";
  if (!/\.(png|jpe?g)$/i.test(file.name) || file.size > 8*1024*1024 || file.size === 0) {
    message.textContent = "Choose a non-empty JPG or PNG image, up to 8 MB.";
    input.value = "";
    fileName.textContent = "No file selected";
    if (url) URL.revokeObjectURL(url);
    preview.hidden = true;
    placeholder.hidden = false;
    return;
  }
  if (url) URL.revokeObjectURL(url);
  url = URL.createObjectURL(file);
  preview.src = url;
  preview.hidden = false;
  placeholder.hidden = true;
  fileName.textContent = file.name;
}
input.addEventListener("change", updatePreview);
for (const event of ["dragenter", "dragover"]) drop.addEventListener(event, e => {e.preventDefault();drop.classList.add("drag");});
for (const event of ["dragleave", "drop"]) drop.addEventListener(event, e => {e.preventDefault();drop.classList.remove("drag");});
drop.addEventListener("drop", e => {
  if (e.dataTransfer.files.length) {
    const transfer = new DataTransfer();
    transfer.items.add(e.dataTransfer.files[0]);
    input.files = transfer.files;
    updatePreview();
  }
});
form.addEventListener("submit", () => {
  submit.disabled = true;
  submit.textContent = "Screening specimen…";
});

const crop = document.getElementById("crop");
const cropHint = document.getElementById("crop-hint");
function updateCropHint() {
  const option = crop.selectedOptions[0];
  if (!crop.value) {
    cropHint.textContent = "Auto Detect compares all 38 classes. Select a crop only if known.";
  } else if (option.dataset.count === "1") {
    cropHint.textContent = "Only one label is supported for this crop. The model cannot distinguish diseases for this crop.";
  } else {
    cropHint.textContent = "Results limited to " + option.dataset.count + " supported classes for this crop. Select only if known.";
  }
}
crop.addEventListener("change", updateCropHint);
updateCropHint();
