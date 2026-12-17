// Global UDC API configuration
// Uses same-origin when hosted on Render/localhost, or falls back to the configured Render backend URL when served from Netlify/Vercel.
(function () {
    const RENDER_DEFAULT_BACKEND = 'https://unified-digital-companion.onrender.com';
    const override = (localStorage.getItem('udc_api_base') || '').trim().replace(/\/+$/, '');
    const host = window.location.hostname || '';
    const isLocal = host === 'localhost' || host === '127.0.0.1' || host === '';
    const isRender = host.endsWith('onrender.com');

    let apiBase = '';
    if (override) {
        apiBase = override;
    } else if (isLocal || isRender) {
        apiBase = window.location.protocol === 'file:' ? 'http://localhost:8000' : '';
    } else {
        apiBase = RENDER_DEFAULT_BACKEND;
    }

    window.UDC_CONFIG = {
        API_BASE: apiBase,
        DEFAULT_RENDER_BACKEND: RENDER_DEFAULT_BACKEND
    };
})();
