for (const element of document.querySelectorAll("time[datetime]")) {
  element.textContent = new Date(element.dateTime).toLocaleString("ru-RU", {
    dateStyle: "short", timeStyle: "short"
  });
}
const food = document.querySelector("#food");
if (food) {
  const grams = document.querySelector("#grams");
  const number = new Intl.NumberFormat("ru-RU", {maximumFractionDigits: 1});
  const describe = ([energy, protein, fat, carbs]) =>
    `${number.format(energy)} ккал · Б ${number.format(protein)} г · Ж ${number.format(fat)} г · У ${number.format(carbs)} г`;
  function updatePortion() {
    const values = food.selectedOptions[0].dataset.values.split(",").map(Number);
    document.querySelector("#basis").textContent = "На 100 г — " + describe(values);
    document.querySelector("#food-source").href = "https://fdc.nal.usda.gov/food-details/" + food.value + "/nutrients";
    const mass = grams.valueAsNumber;
    document.querySelector("#portion-result").textContent = Number.isFinite(mass) && mass >= 0
      ? describe(values.map(value => value * mass / 100)) : "";
  }
  grams.addEventListener("input", updatePortion);
  food.addEventListener("change", updatePortion);
  updatePortion();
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
