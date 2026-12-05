for (const element of document.querySelectorAll("time[datetime]")) {
  element.textContent = new Date(element.dateTime).toLocaleString("ru-RU", {
    dateStyle: "short", timeStyle: "short"
  });
}
const form = document.querySelector("#upload-form");
if (form) {
  const file = form.querySelector("#file");
  const preview = form.querySelector("#local-preview");
  const progress = form.querySelector("#progress");
  const pasteButton = form.querySelector("#paste-photo");
  const submit = form.querySelector('button[type="submit"]');
  const imageTypes = ["image/jpeg", "image/png"];
  let url;
  file.addEventListener("change", () => {
    progress.textContent = "";
    if (url) URL.revokeObjectURL(url);
    const selected = file.files[0];
    form.querySelector("#file-name").textContent = selected?.name || "Выберите фото";
    preview.hidden = !selected;
    if (selected) {
      url = URL.createObjectURL(selected);
      preview.src = url;
    }
    form.querySelector(".upload-mark").hidden = !!selected;
  });

  function useClipboardImage(blob) {
    const name = blob.name || (blob.type === "image/png" ? "Снимок.png" : "Фото.jpg");
    const selection = new DataTransfer();
    selection.items.add(new File([blob], name, {type: blob.type}));
    file.files = selection.files;
    file.dispatchEvent(new Event("change"));
  }
  document.addEventListener("paste", (event) => {
    if (!event.clipboardData || submit.disabled) return;
    const files = Array.from(event.clipboardData.files);
    const image = files.find(item => imageTypes.includes(item.type))
      || Array.from(event.clipboardData.items).find(item => imageTypes.includes(item.type))?.getAsFile();
    if (image) {
      event.preventDefault();
      useClipboardImage(image);
    } else if (files.some(item => item.type.startsWith("image/"))) {
      progress.textContent = "Для распознавания нужен JPEG или PNG.";
    }
  });
  if (navigator.clipboard?.read) {
    pasteButton.hidden = false;
    pasteButton.addEventListener("click", async () => {
      try {
        const items = await navigator.clipboard.read();
        for (const item of items) {
          const type = item.types.find(value => imageTypes.includes(value));
          if (type) {
            useClipboardImage(await item.getType(type));
            return;
          }
        }
        progress.textContent = "В буфере обмена нет фотографии JPEG или PNG.";
      } catch {
        progress.textContent = "Попробуйте вставить фото сочетанием Ctrl+V или ⌘V.";
      }
    });
  }
  form.addEventListener("submit", () => {
    submit.disabled = true;
    pasteButton.disabled = true;
    progress.textContent = "Модель обрабатывает фотографию…";
  });
  window.addEventListener("pageshow", () => {
    submit.disabled = false;
    pasteButton.disabled = false;
    progress.textContent = "";
  });
}
