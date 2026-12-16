// MuJoCo's view of one named element (m.body("head"), m.actuator(i)…) holds its model until the view is deleted:
// a body built and freed in a loop kept ~9 MB each, and the fall survey ran out of memory after 150 jogos.

/** One field of a model element's view (its id or name), the view freed. */
export function look<T extends { delete(): void }, K extends keyof T>(view: T, key: K): T[K] {
  const value = view[key];
  view.delete();
  return value;
}
