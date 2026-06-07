document.addEventListener('DOMContentLoaded', () => {
  // --- Navigation & Router ---
  const sections = document.querySelectorAll('.doc-section');
  const navItems = document.querySelectorAll('.nav-item');
  const mobileToggle = document.getElementById('mobile-toggle');
  const sidebar = document.querySelector('aside.sidebar');

  function getActiveHash() {
    const hash = window.location.hash.substring(1);
    return hash || 'overview';
  }

  function switchSection(targetId) {
    let sectionExists = false;
    sections.forEach(section => {
      if (section.id === targetId) {
        section.classList.add('active');
        sectionExists = true;
      } else {
        section.classList.remove('active');
      }
    });

    if (!sectionExists && sections.length > 0) {
      sections[0].classList.add('active');
      targetId = sections[0].id;
    }

    // Update Nav active states
    navItems.forEach(item => {
      const link = item.querySelector('a');
      if (link.getAttribute('href') === `#${targetId}`) {
        item.classList.add('active');
      } else {
        item.classList.remove('active');
      }
    });

    // Close mobile menu if open
    if (sidebar.classList.contains('mobile-open')) {
      sidebar.classList.remove('mobile-open');
    }

    // Scroll to top of content
    window.scrollTo({ top: 0, behavior: 'instant' });

    // Rebuild TOC for the active section
    generateTOC(targetId);

    // Render Mermaid diagrams in the active section if not already rendered
    renderMermaidInActiveSection(targetId);
  }

  // Listen for hash changes
  window.addEventListener('hashchange', () => {
    switchSection(getActiveHash());
  });

  // Init routing
  switchSection(getActiveHash());

  // Mobile nav toggle
  if (mobileToggle) {
    mobileToggle.addEventListener('click', () => {
      sidebar.classList.toggle('mobile-open');
    });
  }

  // --- Dynamic Table of Contents (TOC) ---
  const tocList = document.getElementById('toc-list');

  function generateTOC(sectionId) {
    if (!tocList) return;
    tocList.innerHTML = '';

    const activeSection = document.getElementById(sectionId);
    if (!activeSection) return;

    // Select H2s and H3s in the current section
    const headings = activeSection.querySelectorAll('h2, h3');
    
    if (headings.length === 0) {
      const parent = tocList.parentElement;
      if (parent) parent.style.display = 'none';
      return;
    } else {
      const parent = tocList.parentElement;
      if (parent) parent.style.display = 'block';
    }

    headings.forEach((heading, idx) => {
      // Create ID if it doesn't exist
      if (!heading.id) {
        heading.id = `${sectionId}-heading-${idx}`;
      }

      const li = document.createElement('li');
      li.className = `toc-item ${heading.tagName.toLowerCase()}-item`;
      
      const a = document.createElement('a');
      a.href = `#${heading.id}`;
      a.textContent = heading.innerText.replace(/^#\s*/, ''); // Strip leading MD hash if any
      
      // Handle smooth scroll clicks
      a.addEventListener('click', (e) => {
        e.preventDefault();
        heading.scrollIntoView({ behavior: 'smooth', block: 'start' });
        history.replaceState(null, null, `#${sectionId}`); // Maintain clean hash
        
        // Highlight active clicked element
        document.querySelectorAll('.toc-item').forEach(i => i.classList.remove('active'));
        li.classList.add('active');
      });

      li.appendChild(a);
      tocList.appendChild(li);
    });

    // Add scroll listener to track current heading in TOC
    setupTOCIntersectionObserver(headings);
  }

  function setupTOCIntersectionObserver(headings) {
    const observerOptions = {
      root: null,
      rootMargin: '0px 0px -40% 0px',
      threshold: 0
    };

    const observer = new IntersectionObserver((entries) => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          const id = entry.target.id;
          const activeLink = tocList.querySelector(`a[href="#${id}"]`);
          if (activeLink) {
            document.querySelectorAll('.toc-item').forEach(li => li.classList.remove('active'));
            activeLink.parentElement.classList.add('active');
          }
        }
      });
    }, observerOptions);

    headings.forEach(heading => observer.observe(heading));
  }

  // --- Search Implementation ---
  const searchInput = document.getElementById('search-input');
  
  if (searchInput) {
    searchInput.addEventListener('input', (e) => {
      const query = e.target.value.toLowerCase().trim();
      
      navItems.forEach(item => {
        const link = item.querySelector('a');
        const text = link.textContent.toLowerCase();
        const sectionId = link.getAttribute('href').substring(1);
        const section = document.getElementById(sectionId);
        let sectionTextContent = '';
        if (section) {
          sectionTextContent = section.innerText.toLowerCase();
        }

        // Match either in the menu title or within the content body
        if (text.includes(query) || sectionTextContent.includes(query)) {
          item.style.display = 'block';
        } else {
          item.style.display = 'none';
        }
      });
      
      // If query is empty, restore section visibility
      if (query === '') {
        const navSections = document.querySelectorAll('.nav-section');
        navSections.forEach(ns => {
          ns.style.display = 'block';
        });
      }
    });
  }

  // --- Copy Code Blocks ---
  const codeBlocks = document.querySelectorAll('pre');
  codeBlocks.forEach((pre) => {
    // Check if code block is already wrapped or formatted
    if (pre.parentElement.classList.contains('code-wrapper')) return;
    
    // Create copy button
    const copyBtn = document.createElement('button');
    copyBtn.className = 'copy-btn';
    copyBtn.innerText = 'Copy';
    
    // Add event listener
    copyBtn.addEventListener('click', async () => {
      const codeElement = pre.querySelector('code');
      const textToCopy = codeElement ? codeElement.innerText : pre.innerText;
      
      try {
        await navigator.clipboard.writeText(textToCopy);
        copyBtn.innerText = 'Copied!';
        copyBtn.style.color = 'var(--success)';
        copyBtn.style.borderColor = 'var(--success)';
        setTimeout(() => {
          copyBtn.innerText = 'Copy';
          copyBtn.style.color = '';
          copyBtn.style.borderColor = '';
        }, 2000);
      } catch (err) {
        console.error('Failed to copy code: ', err);
        copyBtn.innerText = 'Failed';
        setTimeout(() => {
          copyBtn.innerText = 'Copy';
        }, 2000);
      }
    });

    // We can construct a wrapper or position absolute inside pre
    pre.style.position = 'relative';
    pre.appendChild(copyBtn);
    
    // Set copy button styles to float top right
    copyBtn.style.position = 'absolute';
    copyBtn.style.top = '10px';
    copyBtn.style.right = '10px';
    copyBtn.style.zIndex = '10';
  });

  // --- Lazy Mermaid Loading ---
  function renderMermaidInActiveSection(sectionId) {
    const activeSection = document.getElementById(sectionId);
    if (!activeSection) return;

    const unrenderedDiagrams = activeSection.querySelectorAll('.mermaid:not([data-processed="true"])');
    if (unrenderedDiagrams.length > 0 && typeof mermaid !== 'undefined') {
      try {
        mermaid.init(undefined, unrenderedDiagrams);
        unrenderedDiagrams.forEach(diag => {
          diag.setAttribute('data-processed', 'true');
        });
      } catch (err) {
        console.error('Mermaid rendering failed: ', err);
      }
    }
  }

  // --- Reading Progress Bar ---
  const progressBar = document.getElementById('reading-progress-bar');
  if (progressBar) {
    window.addEventListener('scroll', () => {
      const scrollHeight = document.documentElement.scrollHeight - window.innerHeight;
      if (scrollHeight > 0) {
        const scrolled = (window.scrollY / scrollHeight) * 100;
        progressBar.style.width = `${scrolled}%`;
      } else {
        progressBar.style.width = '0%';
      }
    });
  }

  // --- Keyboard Shortcuts ---
  window.addEventListener('keydown', (e) => {
    // Focus search on '/'
    if (e.key === '/' && document.activeElement !== searchInput) {
      e.preventDefault();
      if (searchInput) {
        searchInput.focus();
        searchInput.select();
      }
    }
    
    // Unfocus search on Escape
    if (e.key === 'Escape' && document.activeElement === searchInput) {
      searchInput.blur();
    }
  });
});

