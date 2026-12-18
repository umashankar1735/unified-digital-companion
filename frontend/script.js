// Shared UDC Frontend Helpers & Backend Connectivity

function getApiBase() {
    if (window.UDC_CONFIG && typeof window.UDC_CONFIG.API_BASE === 'string') {
        return window.UDC_CONFIG.API_BASE.replace(/\/+$/, '');
    }
    return '';
}

function apiUrl(path) {
    const clean = path.startsWith('/') ? path : `/${path}`;
    return `${getApiBase()}${clean}`;
}

function escapeHtml(value) {
    return String(value ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

// Fetch wrapper with timeout & clear error surfacing
async function apiFetch(path, options = {}, timeoutMs = 65000) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
        const res = await fetch(apiUrl(path), {
            ...options,
            signal: controller.signal,
            headers: {
                'Content-Type': 'application/json',
                ...(options.headers || {})
            }
        });
        const contentType = res.headers.get('content-type') || '';
        const body = contentType.includes('application/json') ? await res.json() : await res.text();
        if (!res.ok) {
            const msg = typeof body === 'object' && body !== null ? (body.detail || body.error || `HTTP ${res.status}`) : `HTTP ${res.status}`;
            throw new Error(msg);
        }
        return body;
    } finally {
        clearTimeout(timer);
    }
}

// Silent background health ping to wake free-tier cloud backend & show live status
async function checkBackendHealth(retried = false) {
    const badge = document.getElementById('apiStatusPill');
    if (badge) {
        badge.textContent = retried ? 'RAG API: Waking Cloud Engine (~30s)...' : 'RAG API: Connecting...';
        badge.className = 'api-pill api-waking';
    }
    try {
        const data = await apiFetch('/health', { method: 'GET', headers: {} }, 60000);
        if (badge) {
            badge.textContent = `RAG API: Online (${Number(data.legal_records || 0) + Number(data.university_records || 0)} QA)`;
            badge.className = 'api-pill api-online';
        }
        return data;
    } catch (err) {
        if (!retried) {
            return await new Promise(resolve => {
                setTimeout(() => resolve(checkBackendHealth(true)), 2000);
            });
        }
        if (badge) {
            badge.textContent = 'RAG API: Offline / Starting';
            badge.className = 'api-pill api-offline';
        }
        return null;
    }
}

document.addEventListener('DOMContentLoaded', () => {
    // Inject live backend status pill inside header-right if not present
    const headerRight = document.querySelector('.header-right');
    if (headerRight && !document.getElementById('apiStatusPill')) {
        const pill = document.createElement('span');
        pill.id = 'apiStatusPill';
        pill.className = 'api-pill api-waking';
        pill.title = 'Live RAG Backend Status';
        headerRight.insertBefore(pill, headerRight.firstChild);
    }
    checkBackendHealth();
});

// Logout function
function logout() {
    if (confirm('Clear saved local session settings and reset UI state?')) {
        localStorage.removeItem('udc_api_base');
        showAlert('Session reset cleanly.', 'success');
    }
}

// Form validation
function validateForm(formElOrId) {
    const form = typeof formElOrId === 'string' ? document.getElementById(formElOrId) : formElOrId;
    if (!form) return false;
    const inputs = form.querySelectorAll('[required]');
    let isValid = true;
    inputs.forEach(input => {
        if (!String(input.value || '').trim()) {
            input.style.borderColor = '#D32F2F';
            isValid = false;
        } else {
            input.style.borderColor = '#DADCE0';
        }
    });
    return isValid;
}

// Show alert
function showAlert(message, type = 'success') {
    const alertClass = `alert-${type}`;
    const iconMap = {
        success: '✓',
        warning: '⚠',
        error: '✗',
        info: 'ℹ'
    };

    const alertDiv = document.createElement('div');
    alertDiv.className = `alert ${alertClass}`;
    alertDiv.innerHTML = `<span>${iconMap[type] || 'ℹ'}</span><span>${escapeHtml(message)}</span>`;

    const mainContent = document.querySelector('.main-content');
    if (mainContent) {
        mainContent.insertBefore(alertDiv, mainContent.firstChild);
        setTimeout(() => alertDiv.remove(), 5000);
    }
}

// Modal functions
function openModal(modalId) {
    const modal = document.getElementById(modalId);
    if (modal) modal.classList.add('active');
}

function closeModal(modalId) {
    const modal = document.getElementById(modalId);
    if (modal) modal.classList.remove('active');
}

// Export table to CSV
function exportTableToCSV(tableId, filename) {
    const table = document.getElementById(tableId);
    if (!table) {
        showAlert('No results table available to export yet.', 'warning');
        return;
    }
    const rows = table.querySelectorAll('tr');
    const csv = [];

    rows.forEach(row => {
        const cols = row.querySelectorAll('td, th');
        const csvRow = [];
        cols.forEach(col => {
            const safe = String(col.innerText || '').replace(/"/g, '""');
            csvRow.push(`"${safe}"`);
        });
        csv.push(csvRow.join(','));
    });

    const blob = new Blob([csv.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.setAttribute('hidden', '');
    a.setAttribute('href', url);
    a.setAttribute('download', filename);
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.URL.revokeObjectURL(url);
}

// Print page
function printPage() {
    window.print();
}

// Loading indicator
function showLoading(label = 'Querying RAG Index...') {
    if (document.getElementById('loading-indicator')) return;
    const loadingDiv = document.createElement('div');
    loadingDiv.id = 'loading-indicator';
    loadingDiv.style.cssText = `
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: rgba(10, 25, 47, 0.55);
        display: flex;
        align-items: center;
        justify-content: center;
        z-index: 9999;
    `;
    loadingDiv.innerHTML = `<div style="background: white; padding: 26px 34px; border-radius: 4px; font-size: 16px; font-weight: 500; color: #0A3D62; box-shadow: 0 10px 30px rgba(0,0,0,0.2);">${escapeHtml(label)}</div>`;
    document.body.appendChild(loadingDiv);
}

function hideLoading() {
    const loadingDiv = document.getElementById('loading-indicator');
    if (loadingDiv) loadingDiv.remove();
}
