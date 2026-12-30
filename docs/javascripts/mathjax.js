// Công thức nằm trong dòng không tự xuống dòng được. Cái nào dài hơn cả dòng thì cho cuộn riêng,
// để trang không bị kéo rộng trên điện thoại.
function markWideMath() {
  document.querySelectorAll("span.arithmatex").forEach((math) => {
    math.classList.remove("wide");
    const block = math.closest("p, li, td, div");
    if (block && math.getBoundingClientRect().width > block.clientWidth) { math.classList.add("wide"); }
  });
}
window.MathJax = {
  tex: { inlineMath: [["\\(", "\\)"]], displayMath: [["\\[", "\\]"]], processEscapes: true, processEnvironments: true },
  chtml: { mtextInheritFont: true }, // chữ tiếng Việt trong \text{} dùng font của trang, không lẫn hai font
  options: { ignoreHtmlClass: ".*|", processHtmlClass: "arithmatex" },
  startup: { pageReady: () => MathJax.startup.defaultPageReady().then(markWideMath) }
};
window.addEventListener("resize", markWideMath);
document.addEventListener("toggle", markWideMath, true); // khi mở một phần gập lại
