// The page around the demo: the phone menu and the section entrances (motion in page.css).

const menu = document.querySelector(".menu-word");
menu.onclick = () => {
  const open = menu.getAttribute("aria-expanded") !== "true";
  menu.setAttribute("aria-expanded", String(open));
  document.getElementById("nav-links").classList.toggle("open", open);
};

// Each part rises once as it enters; parts of one section follow each other by 80 ms.
const seen = new IntersectionObserver((entries) => {
  for (const { target, isIntersecting } of entries) {
    if (!isIntersecting) continue;
    target.classList.add("is-in");
    seen.unobserve(target);
  }
}, { rootMargin: "0px 0px -10% 0px" });
for (const section of document.querySelectorAll("main > section")) {
  section.querySelectorAll("[data-reveal], .stages > li").forEach((part, i) => {
    part.style.setProperty("--i", i);
    seen.observe(part);
  });
}
