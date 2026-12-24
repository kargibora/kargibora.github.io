(() => {
  const form = document.querySelector(".brew-filters");
  const status = document.querySelector(".brew-status");
  const reset = form.querySelector("button");
  const fields = Array.from(form.querySelectorAll("select"));
  const coffees = Array.from(document.querySelectorAll(".brew-link"), (link) => ({
    link,
    note: Array.from(link.querySelectorAll(".brew-tag"), (tag) => tag.dataset.note),
    family: Array.from(link.querySelectorAll(".brew-tag"), (tag) => tag.dataset.family),
    roast: [link.dataset.roast],
    process: [link.dataset.process],
  }));

  function addOptions(field, key, label) {
    const values = new Set(coffees.flatMap((coffee) => coffee[key]).filter(Boolean));
    if (!values.size) return;
    const group = label ? document.createElement("optgroup") : field;
    if (label) {
      group.label = label;
      field.append(group);
    }
    for (const value of [...values].sort()) {
      const option = new Option(value, key === "family" ? "family:" + value : value);
      group.append(option);
    }
  }

  for (const field of fields) {
    if (field.name === "note") addOptions(field, "family", "Flavour groups");
    addOptions(field, field.name, field.name === "note" ? "Individual notes" : null);
    field.parentElement.hidden = field.options.length === 1;
  }

  function filter() {
    const selected = fields.filter((field) => field.value);
    let matches = 0;
    for (const coffee of coffees) {
      coffee.link.hidden = !selected.every(({ name, value }) =>
        value.startsWith("family:") ? coffee.family.includes(value.slice(7)) : coffee[name].includes(value)
      );
      if (!coffee.link.hidden) matches++;
    }
    reset.hidden = !selected.length;
    status.textContent = !selected.length ? "" : matches ? `${matches} ${matches === 1 ? "coffee" : "coffees"}` : "No coffees match these filters.";
  }

  form.hidden = !coffees.length;
  form.addEventListener("change", filter);
  form.addEventListener("reset", () => requestAnimationFrame(filter));
  window.addEventListener("pageshow", filter);
  filter();
})();
