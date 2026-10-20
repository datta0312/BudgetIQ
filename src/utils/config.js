/**
 * BudgetIQ Frontend Environment and API Configuration.
 *
 * In development, defaults to local FastAPI backend http://127.0.0.1:8000.
 * In production builds, uses VITE_API_BASE_URL if configured, or falls back to
 * relative root (same-origin / reverse proxy) so that NO hardcoded localhost
 * URLs are embedded into production deployments.
 */

const getApiBaseUrl = () => {
  const envUrl = import.meta.env.VITE_API_BASE_URL;
  if (envUrl && typeof envUrl === 'string' && envUrl.trim()) {
    // Strip trailing slash if present for consistency
    return envUrl.trim().replace(/\/+$/, '');
  }

  // In production builds without an explicit VITE_API_BASE_URL, use relative path (same-origin)
  // to avoid leaking http://127.0.0.1:8000 into cloud environments
  if (import.meta.env.PROD) {
    return '';
  }

  // Default for local development
  return 'http://127.0.0.1:8000';
};

export const API_BASE_URL = getApiBaseUrl();
