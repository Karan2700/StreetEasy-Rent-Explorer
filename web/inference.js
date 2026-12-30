/* Exact portable inference for fitted sklearn pipelines. No network requests. */
(function (root) {
  "use strict";
  const amenities = ["has_roofdeck", "has_washer_dryer", "has_doorman", "has_elevator", "has_dishwasher", "has_patio", "has_gym"];
  function vector(model, apartment) {
    const row = Object.assign({}, apartment);
    if (model.engineered) {
      row.log_size_sqft = row.size_sqft == null ? null : Math.log1p(row.size_sqft);
      row.amenity_count = amenities.every(k => row[k] != null) ? amenities.reduce((sum, k) => sum + row[k], 0) : null;
      row.floor_elevator = row.floor == null || row.has_elevator == null ? null : row.floor * row.has_elevator;
    }
    const result = model.numeric.map((key, index) => {
      let value = row[key];
      if (value == null || !Number.isFinite(value)) value = model.imputer[index];
      return model.mean ? (value - model.mean[index]) / model.scale[index] : value;
    });
    model.categorical.forEach((key, i) => model.categories[i].forEach(category => result.push(row[key] === category ? 1 : 0)));
    return result;
  }
  function treeValue(tree, values) {
    let node = 0;
    // sklearn decision-tree inference casts its design matrix to float32.
    while (tree.left[node] !== -1) {
      node = Math.fround(values[tree.feature[node]]) <= tree.threshold[node] ? tree.left[node] : tree.right[node];
    }
    return tree.value[node];
  }
  function predict(model, apartment) {
    if (!model) throw new Error("Train and export the real dataset before estimating rent.");
    if (model.kind === "median") {
      let value = model.global;
      if (model.level !== "global") value = model.borough[apartment.borough] ?? value;
      if (model.level === "neighborhood") {
        const item = model.neighborhood.find(r => r.borough === apartment.borough && r.neighborhood === apartment.neighborhood);
        if (item) value = item.value;
      }
      return Math.max(0, value);
    }
    const values = vector(model, apartment);
    let value;
    if (model.kind === "linear") value = model.intercept + model.coefficients.reduce((sum, coefficient, i) => sum + coefficient * values[i], 0);
    else if (model.kind === "forest") value = model.trees.reduce((sum, tree) => sum + treeValue(tree, values), 0) / model.trees.length;
    else if (model.kind === "boosting") value = model.intercept + model.learning_rate * model.trees.reduce((sum, tree) => sum + treeValue(tree, values), 0);
    else throw new Error("Unsupported model format");
    return Math.max(0, model.log_target ? Math.expm1(value) : value);
  }
  function comparables(reference, apartment, k = 6) {
    const borough = reference.filter(r => r.borough === apartment.borough);
    const neighborhood = borough.filter(r => r.neighborhood === apartment.neighborhood);
    const stages = [
      ["Same neighborhood · same bedrooms · size within 25%", neighborhood, .25],
      ["Same neighborhood · same bedrooms · size within 50%", neighborhood, .50],
      ["Same borough · same bedrooms · size within 25%", borough, .25],
      ["Same borough · same bedrooms · size within 50%", borough, .50]
    ];
    let selected = [], label = "No supported comparable sample listings";
    for (const [description, rows, tolerance] of stages) {
      label = description;
      selected = rows.filter(r => r.bedrooms === apartment.bedrooms && Math.abs(r.size_sqft / apartment.size_sqft - 1) <= tolerance);
      if (selected.length >= Math.min(3, k)) break;
    }
    selected.sort((a, b) => Math.abs(a.size_sqft / apartment.size_sqft - 1) - Math.abs(b.size_sqft / apartment.size_sqft - 1) || a.rental_id - b.rental_id);
    return {label, available: selected.length, rows: selected.slice(0, k)};
  }
  function validate(apartment, data) {
    const errors = [], warnings = [];
    for (const key of data.continuous.concat(data.binary)) {
      const value = apartment[key];
      if (!Number.isFinite(value)) { errors.push(`${key.replaceAll("_", " ")} needs a number.`); continue; }
      if (data.binary.includes(key) && value !== 0 && value !== 1) errors.push(`${key} must be 0 or 1.`);
      if ((key === "size_sqft" && value <= 0) || (["bedrooms", "bathrooms", "min_to_subway", "building_age_yrs"].includes(key) && value < 0)) errors.push(`${key.replaceAll("_", " ")} is outside its valid range.`);
      if (data.ranges[key] && (value < data.ranges[key][0] || value > data.ranges[key][1])) warnings.push(`${key.replaceAll("_", " ")} is outside the development sample's range.`);
    }
    const location = data.locations.find(r => r.borough === apartment.borough && r.neighborhood === apartment.neighborhood && r.submarket === apartment.submarket);
    if (!location) errors.push("Choose a supported location.");
    else if (location.n < 30) warnings.push(`This location has only ${location.n} development listings. Treat its estimate cautiously.`);
    return {errors, warnings, location};
  }
  const api = {vector, treeValue, predict, comparables, validate};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.RentExplorer = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
