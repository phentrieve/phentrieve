try {
  const savedTheme = localStorage.getItem('phentrieve-theme');
  if (savedTheme === 'light' || savedTheme === 'dark') {
    document.documentElement.classList.add(`theme-${savedTheme}`);
  }
} catch {
  // Ignore storage access errors in restricted browsing contexts.
}
