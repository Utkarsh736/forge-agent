(function () {
  var reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  // Mobile navigation
  var menuButton = document.querySelector("[data-menu-button]");
  var nav = document.querySelector("[data-nav]");
  if (menuButton && nav) {
    menuButton.addEventListener("click", function () {
      var open = nav.getAttribute("data-open") === "true";
      nav.setAttribute("data-open", String(!open));
      menuButton.setAttribute("aria-expanded", String(!open));
      menuButton.firstElementChild.textContent = open ? "Menu" : "Close";
    });
    nav.addEventListener("click", function (event) {
      if (event.target.closest("a")) {
        nav.setAttribute("data-open", "false");
        menuButton.setAttribute("aria-expanded", "false");
        menuButton.firstElementChild.textContent = "Menu";
      }
    });
  }

  // Demo video: autoplay only when motion is allowed. The poster and the
  // native controls stay available either way.
  var video = document.getElementById("demo-video");
  var toggle = document.querySelector("[data-video-toggle]");
  if (video && toggle) {
    function syncToggle() {
      var playing = !video.paused;
      toggle.textContent = playing ? "Pause demo" : "Play demo";
      toggle.setAttribute("aria-pressed", String(!playing));
    }
    if (!reducedMotion.matches) {
      video.autoplay = true;
      var attempt = video.play();
      if (attempt && attempt.catch) {
        attempt.catch(function () {
          syncToggle();
        });
      }
    }
    video.addEventListener("play", syncToggle);
    video.addEventListener("pause", syncToggle);
    toggle.addEventListener("click", function () {
      if (video.paused) {
        video.play();
      } else {
        video.pause();
      }
    });
    syncToggle();
    reducedMotion.addEventListener("change", function (event) {
      if (event.matches) {
        video.pause();
      }
    });
  }

  // Architecture diagram: highlight the matching group as each step scrolls
  // into view. With reduced motion, or without IntersectionObserver, all
  // groups stay highlighted and the diagram reads as one picture.
  var diagram = document.querySelector(".diagram");
  var steps = document.querySelectorAll("[data-step]");
  if (diagram && steps.length) {
    var applyStep = function (name) {
      diagram.classList.remove(
        "is-entry",
        "is-runtime",
        "is-external",
        "is-persistence"
      );
      diagram.classList.add("is-" + name);
    };
    if (reducedMotion.matches || !("IntersectionObserver" in window)) {
      ["entry", "runtime", "external", "persistence"].forEach(function (name) {
        diagram.classList.add("is-" + name);
      });
    } else {
      var observer = new IntersectionObserver(
        function (entries) {
          entries.forEach(function (entry) {
            if (entry.isIntersecting) {
              applyStep(entry.target.getAttribute("data-step"));
            }
          });
        },
        { rootMargin: "-40% 0px -50% 0px" }
      );
      steps.forEach(function (step) {
        observer.observe(step);
      });
    }
  }

  // Copy buttons
  document.querySelectorAll("[data-copy]").forEach(function (button) {
    button.addEventListener("click", function () {
      var source = document.getElementById(button.getAttribute("data-copy"));
      var status = document.querySelector("[data-copy-status]");
      if (!source) return;
      var text = source.innerText.trim() + "\n";
      function done() {
        if (status) status.textContent = "Copied to the clipboard.";
      }
      function failed() {
        if (status) {
          status.textContent = "Copy failed. Select the commands and copy them by hand.";
        }
      }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(done, failed);
      } else {
        var range = document.createRange();
        range.selectNodeContents(source);
        var selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        try {
          document.execCommand("copy") ? done() : failed();
        } catch (error) {
          failed();
        }
        selection.removeAllRanges();
      }
    });
  });
})();
