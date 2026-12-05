for (const element of document.querySelectorAll("time[datetime]")) {
  element.textContent = new Date(element.dateTime).toLocaleString("ru-RU", {
    dateStyle: "short", timeStyle: "short"
  });
}
const form = document.querySelector("#upload-form");
if (form) {
  const file = form.querySelector("#file");
  const preview = form.querySelector("#local-preview");
  let url;
  file.addEventListener("change", () => {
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
  form.addEventListener("submit", () => {
    form.querySelector("button").disabled = true;
    form.querySelector("output").textContent = "Модель обрабатывает фотографию…";
  });
  window.addEventListener("pageshow", () => {
    form.querySelector("button").disabled = false;
    form.querySelector("output").textContent = "";
  });
}
