// Mintlify can mount the parameter fields after the browser handles a fragment.
(() => {
  const observer = new MutationObserver(revealParameter);

  function revealParameter() {
    observer.disconnect();
    if (!location.hash.startsWith("#param-")) return;
    const field = document.getElementById(location.hash.slice(1));
    if (!field) {
      observer.observe(document.body, { childList: true, subtree: true });
      return;
    }
    const panel = field.closest(".operation-card details");
    if (panel) {
      panel.open = true;
      field.scrollIntoView();
    }
  }

  window.addEventListener("hashchange", revealParameter);
  revealParameter();
})();
