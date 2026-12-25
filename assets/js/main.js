document.addEventListener("DOMContentLoaded", () => {
  // Copy buttons for code blocks
  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const pre = btn.closest(".code-wrap")?.querySelector("pre");
      if (!pre) return;
      try {
        await navigator.clipboard.writeText(pre.innerText);
        const orig = btn.textContent;
        btn.textContent = "Copied";
        setTimeout(() => {
          btn.textContent = orig;
        }, 1400);
      } catch {
        btn.textContent = "Failed";
      }
    });
  });

  // Interactive pipeline inspector on /splp/
  const pipeNodes = document.querySelectorAll(".pipe-node[data-stage]");
  const detailBox = document.getElementById("pipe-detail");
  if (pipeNodes.length && detailBox) {
    const titleEl = document.getElementById("pipe-detail-title");
    const badgeEl = document.getElementById("pipe-detail-badge");
    const descEl = document.getElementById("pipe-detail-desc");

    pipeNodes.forEach((node) => {
      node.addEventListener("click", () => {
        pipeNodes.forEach((n) => n.classList.remove("active"));
        node.classList.add("active");
        if (titleEl) titleEl.textContent = node.dataset.title || "";
        if (descEl) descEl.textContent = node.dataset.desc || "";
        if (badgeEl) {
          badgeEl.textContent = node.dataset.kind || "";
          badgeEl.className = "badge " + (node.dataset.badge || "badge-blue");
        }
      });
    });
  }

  // Render KaTeX math if loaded
  if (typeof renderMathInElement === "function") {
    renderMathInElement(document.body, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "\\(", right: "\\)", display: false },
        { left: "$", right: "$", display: false }
      ],
      throwOnError: false
    });
  }
});
