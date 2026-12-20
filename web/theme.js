(() => {
    const STORAGE_KEY = "brain-mri-theme";
    const root = document.documentElement;

    function savedTheme() {
        try {
            const saved = localStorage.getItem(STORAGE_KEY);
            if (saved === "light" || saved === "dark") return saved;
        } catch (e) { }
        return "dark";
    }

    function applyTheme(theme) {
        root.setAttribute("data-theme", theme);
        try {
            localStorage.setItem(STORAGE_KEY, theme);
        } catch (e) { }

        const button = document.getElementById("theme-toggle");
        if (button) {
            const label = theme === "dark" ? "Switch to light theme" : "Switch to dark theme";
            button.setAttribute("aria-label", label);
            button.setAttribute("title", label);
        }
        window.dispatchEvent(new CustomEvent("themechange", { detail: theme }));
    }

    window.toggleTheme = () => {
        applyTheme(root.getAttribute("data-theme") === "dark" ? "light" : "dark");
    };

    applyTheme(savedTheme());
    document.addEventListener("DOMContentLoaded", () => applyTheme(root.getAttribute("data-theme")));
})();