/* ============================================================
   Ritish Khandelwal — Portfolio interactions
   Motion with intent: everything transform/opacity, all cheap.
   ============================================================ */

(function () {
  'use strict';

  var prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ---------- footer year ----------
  var yearEl = document.getElementById('year');
  if (yearEl) yearEl.textContent = new Date().getFullYear();

  // ---------- scroll progress ----------
  var progress = document.getElementById('scrollProgress');
  function updateProgress() {
    var h = document.documentElement;
    var max = h.scrollHeight - h.clientHeight;
    progress.style.width = (max > 0 ? (h.scrollTop / max) * 100 : 0) + '%';
  }

  // ---------- nav scroll state ----------
  var nav = document.getElementById('nav');
  function onScroll() {
    nav.classList.toggle('scrolled', window.scrollY > 24);
    updateProgress();
  }
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();

  // ---------- mobile nav ----------
  var toggle = document.getElementById('navToggle');
  var links = document.getElementById('navLinks');
  toggle.addEventListener('click', function () {
    links.classList.toggle('open');
    toggle.classList.toggle('open');
  });
  links.addEventListener('click', function (e) {
    if (e.target.tagName === 'A') {
      links.classList.remove('open');
      toggle.classList.remove('open');
    }
  });

  // ---------- cursor glow (desktop only) ----------
  var glow = document.getElementById('cursorGlow');
  if (!prefersReducedMotion && window.matchMedia('(hover: hover)').matches) {
    var glowX = -999, glowY = -999, targetX = -999, targetY = -999;
    document.addEventListener('mousemove', function (e) {
      targetX = e.clientX;
      targetY = e.clientY;
    }, { passive: true });
    (function animateGlow() {
      // lerp for buttery trailing
      glowX += (targetX - glowX) * 0.08;
      glowY += (targetY - glowY) * 0.08;
      glow.style.left = glowX + 'px';
      glow.style.top = glowY + 'px';
      requestAnimationFrame(animateGlow);
    })();
  }

  // ---------- spotlight cards ----------
  if (window.matchMedia('(hover: hover)').matches) {
    document.querySelectorAll('.spotlight-card').forEach(function (card) {
      card.addEventListener('mousemove', function (e) {
        var rect = card.getBoundingClientRect();
        card.style.setProperty('--mx', ((e.clientX - rect.left) / rect.width * 100) + '%');
        card.style.setProperty('--my', ((e.clientY - rect.top) / rect.height * 100) + '%');
      }, { passive: true });
    });
  }

  // ---------- typewriter ----------
  var phrases = [
    'agentic systems that ship.',
    'production RAG pipelines.',
    'LLM infrastructure.',
    'eval-driven AI.',
    'memory-augmented agents.',
    'inference that scales.',
  ];
  var tw = document.getElementById('typewriter');
  if (tw && !prefersReducedMotion) {
    var pi = 0, ci = 0, deleting = false;
    (function tick() {
      var phrase = phrases[pi];
      if (!deleting) {
        ci++;
        tw.textContent = phrase.slice(0, ci);
        if (ci === phrase.length) {
          deleting = true;
          return void setTimeout(tick, 2100);
        }
        setTimeout(tick, 42 + Math.random() * 38);
      } else {
        ci--;
        tw.textContent = phrase.slice(0, ci);
        if (ci === 0) {
          deleting = false;
          pi = (pi + 1) % phrases.length;
          return void setTimeout(tick, 420);
        }
        setTimeout(tick, 22);
      }
    })();
  } else if (tw) {
    tw.textContent = phrases[0];
  }

  // ---------- staggered reveal delays ----------
  // siblings in the same grid/section cascade in rather than popping together
  document.querySelectorAll('.metrics-grid, .projects-grid, .skills-grid, .edu-grid, .contact-cards')
    .forEach(function (grid) {
      Array.prototype.forEach.call(grid.children, function (child, i) {
        child.style.setProperty('--reveal-delay', (i * 0.07) + 's');
      });
    });

  // ---------- scroll reveal + count-up ----------
  var revealEls = document.querySelectorAll('.reveal');
  var counted = new WeakSet();

  function countUp(el) {
    if (counted.has(el)) return;
    counted.add(el);
    var target = parseInt(el.getAttribute('data-target'), 10);
    if (prefersReducedMotion) { el.textContent = target; return; }
    var duration = 1500;
    var start = null;
    function step(ts) {
      if (!start) start = ts;
      var p = Math.min((ts - start) / duration, 1);
      var eased = 1 - Math.pow(1 - p, 3);
      el.textContent = Math.round(eased * target);
      if (p < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  }

  if ('IntersectionObserver' in window) {
    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        entry.target.classList.add('visible');
        entry.target.querySelectorAll('.count-up').forEach(countUp);
        observer.unobserve(entry.target);
      });
    }, { threshold: 0.1, rootMargin: '0px 0px -30px 0px' });
    revealEls.forEach(function (el) { observer.observe(el); });
  } else {
    revealEls.forEach(function (el) {
      el.classList.add('visible');
      el.querySelectorAll('.count-up').forEach(function (c) {
        c.textContent = c.getAttribute('data-target');
      });
    });
  }

  // ---------- active nav link ----------
  var sections = document.querySelectorAll('section[id]');
  var navAnchors = document.querySelectorAll('.nav-links a');
  if ('IntersectionObserver' in window && sections.length) {
    var navObserver = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        var id = entry.target.getAttribute('id');
        navAnchors.forEach(function (a) {
          a.style.color = a.getAttribute('href') === '#' + id ? 'var(--text)' : '';
        });
      });
    }, { threshold: 0.35 });
    sections.forEach(function (s) { navObserver.observe(s); });
  }

  // ---------- subtle hero parallax on aurora ----------
  if (!prefersReducedMotion) {
    var auroras = document.querySelectorAll('.aurora');
    var hero = document.querySelector('.hero');
    if (hero) {
      hero.addEventListener('mousemove', function (e) {
        var cx = (e.clientX / window.innerWidth - 0.5);
        var cy = (e.clientY / window.innerHeight - 0.5);
        auroras.forEach(function (a, i) {
          var depth = (i + 1) * 10;
          a.style.translate = (cx * depth) + 'px ' + (cy * depth) + 'px';
        });
      }, { passive: true });
    }
  }
})();
