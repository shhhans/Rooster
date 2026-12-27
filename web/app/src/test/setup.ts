import '@testing-library/jest-dom/vitest'

// jsdom does not implement layout; keep scrollTo deterministic for timeline mounts.
if (!Element.prototype.scrollTo) {
  Element.prototype.scrollTo = function scrollTo() {}
}
