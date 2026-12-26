/* Progressive "On this page" table of contents.
 *
 * The entries of level N+1 are only displayed while the reader is in their parent section of
 * level N. The scroll-spy of Calepin marks the current entry with the class `active`; this script
 * follows it and hides (class `se-toc-hidden`, see theme/css/sourceestimation.css) the entries
 * whose parent is neither the current entry nor one of its ancestors. Without JavaScript, all the
 * entries stay visible. Depth of the table: [toc] in calepin.toml.
 */
(() => {
  "use strict";

  const PADDING = 12;                                // margin around the current entry [px]

  // Entries of the flat list, each with its parent: the closest previous entry of lower level
  function readEntries(toc) {
    const path = [];
    return Array.from(toc.querySelectorAll("li[class*='level-']"), (li) => {
      const level = Number(li.className.match(/level-(\d)/)[1]);
      while (path.length && path[path.length - 1].level >= level) path.pop();
      const entry = { li, level, link: li.querySelector("a"), parent: path[path.length - 1] || null };
      path.push(entry);
      return entry;
    });
  }

  function run() {
    const toc = document.querySelector(".calepin-website-toc");
    if (!toc) return;
    const entries = readEntries(toc);
    if (!entries.some((entry) => entry.parent)) return;

    let current;

    function update() {
      const active = entries.find((entry) => entry.link.classList.contains("active")) || null;
      if (active === current) return;
      current = active;

      const open = new Set();                        // current entry and its ancestors
      for (let entry = active; entry; entry = entry.parent) open.add(entry);
      for (const { li, parent } of entries) {
        li.classList.toggle("se-toc-hidden", parent !== null && !open.has(parent));
      }
      if (active) reveal(active.link);
    }

    // Calepin scrolls the table before the entries are shown or hidden: redo it on the new layout
    function reveal(link) {
      const box = toc.getBoundingClientRect();
      const { top, bottom } = link.getBoundingClientRect();
      let shift = 0;
      if (top < box.top + PADDING) shift = top - box.top - PADDING;
      else if (bottom > box.bottom - PADDING) shift = bottom - box.bottom + PADDING;
      toc.scrollTo({ top: toc.scrollTop + shift, behavior: "instant" });
    }

    new MutationObserver(update).observe(toc, { subtree: true, attributeFilter: ["class"] });
    update();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", run);
  } else {
    run();
  }
})();
