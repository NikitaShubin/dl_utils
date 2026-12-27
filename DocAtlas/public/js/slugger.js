export function slugify(value) {
  return String(value)
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\p{M}\s_-]/gu, '')
    .replace(/\uFE0F/g, '')
    .replace(/\s/g, '-');
}

export function createSlugger() {
  const used = new Set();
  const occurrences = new Map();
  return (value) => {
    const base = slugify(value) || 'раздел';
    let slug = base;
    if (used.has(slug)) {
      let index = occurrences.get(base) || 1;
      while (used.has(`${base}-${index}`)) {
        index += 1;
      }
      slug = `${base}-${index}`;
      occurrences.set(base, index + 1);
    } else {
      occurrences.set(base, 1);
    }
    used.add(slug);
    return slug;
  };
}
